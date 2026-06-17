import io
import logging
from typing import Optional

from fastapi import APIRouter, UploadFile, File, HTTPException, Request, Query, Header
from fastapi.responses import Response, StreamingResponse, JSONResponse

from app.services.dicom_service import dicom_service
from app.services.face_detection import face_detection_service, head_detection_service
from app.services.streaming import (
    temp_manager,
    FrameTempStore,
    get_output_stream
)
from app.services.es_logger import es_logger


logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/deidentify", tags=["de-identification"])


STREAMING_THRESHOLD_FRAMES = 50


def _get_client_ip(request: Request) -> str:
    forwarded = request.headers.get("X-Forwarded-For")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _process_standard_mode(
    ds: object,
    image_id: str,
    output_format: str,
    frame_index: Optional[int],
    num_frames: int,
    metadata_summary: dict
) -> tuple:
    pixel_array = dicom_service.get_pixel_array(ds)
    normalized_frames = []
    total_regions = 0
    detection_info = []

    if pixel_array.ndim == 2:
        frames = [pixel_array]
    else:
        frames = [pixel_array[i] for i in range(pixel_array.shape[0])]

    for idx, frame in enumerate(frames):
        normalized = dicom_service.normalize_image(frame)
        deid_frame, det_result = head_detection_service.deidentify_frame(normalized)
        total_regions += len(det_result.regions)
        detection_info.append(det_result.to_dict())
        normalized_frames.append(deid_frame)

    if output_format == "dicom":
        import numpy as np
        stacked = np.stack(normalized_frames) if len(normalized_frames) > 1 else normalized_frames[0]
        dicom_bytes = dicom_service.save_deidentified_dicom(ds, stacked)
        return dicom_bytes, "application/dicom", f"deidentified_{image_id}.dcm", {
            "total_regions": total_regions,
            "detection_sample": detection_info[:10],
        }
    else:
        if frame_index is not None:
            if frame_index < 0 or frame_index >= len(normalized_frames):
                raise HTTPException(status_code=400, detail=f"Invalid frame index. Must be 0-{len(normalized_frames)-1}")
            png_bytes = dicom_service.frame_to_png(normalized_frames[frame_index])
            return png_bytes, "image/png", f"frame_{frame_index:04d}.png", {
                "total_regions": total_regions,
                "detection_sample": detection_info[:10],
            }
        else:
            import zipfile
            zip_buffer = io.BytesIO()
            with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
                for idx, frame in enumerate(normalized_frames):
                    png_bytes = dicom_service.frame_to_png(frame)
                    zf.writestr(f"frame_{idx:04d}.png", png_bytes)
            zip_buffer.seek(0)
            return zip_buffer.read(), "application/zip", f"deidentified_{image_id}.zip", {
                "total_regions": total_regions,
                "detection_sample": detection_info[:10],
            }


def _process_streaming_mode(
    image_id: str,
    output_format: str,
    frame_index: Optional[int],
    ds: object,
    metadata_summary: dict,
    num_frames: int,
    client_ip: str,
    use_streaming: Optional[bool] = None
) -> tuple:
    session_dir = temp_manager.create_session_dir()
    temp_store = FrameTempStore(session_dir)

    try:
        def progress_callback(current, total):
            if current % 10 == 0 or current == total:
                logger.info(f"Processing frame {current}/{total}")

        summary = dicom_service.process_streaming_deidentify(
            image_id=image_id,
            temp_store=temp_store,
            progress_callback=progress_callback
        )

        frame_files = temp_store.get_all_frame_paths()

        content, media_type, filename = get_output_stream(
            frame_files=frame_files,
            output_format=output_format,
            template_ds=ds,
            frame_index=frame_index
        )

        detection_details = {
            "streaming_used": True,
            "detection_stats": summary.detection_stats,
            "session_dir": session_dir,
            "success_frames": summary.success_frames,
            "failed_frames": summary.failed_frames,
        }

        es_logger.log_operation(
            operation_type="deidentify",
            image_id=image_id,
            success=True,
            details={
                "num_frames": num_frames,
                "metadata_summary": metadata_summary,
                "output_format": output_format,
                "streaming": True,
                "detection_stats": summary.detection_stats,
                "success_frames": summary.success_frames,
                "failed_frames": summary.failed_frames,
            },
            client_ip=client_ip
        )

        return content, media_type, filename, detection_details, session_dir

    except Exception as e:
        temp_manager.cleanup(session_dir)
        raise


@router.post("/upload")
async def deidentify_upload(
    request: Request,
    file: UploadFile = File(...),
    output_format: str = Query("png", description="Output format: png or dicom"),
    frame_index: Optional[int] = Query(None, description="Specific frame index (0-based)"),
    use_streaming: Optional[bool] = Query(None, description="Force streaming mode: true/false"),
):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file uploaded")

    if output_format not in ["png", "dicom"]:
        raise HTTPException(status_code=400, detail="Invalid output format. Use 'png' or 'dicom'")

    client_ip = _get_client_ip(request)
    session_dir = None

    try:
        file_bytes = await file.read()

        ds, image_id = dicom_service.load_dicom(file_bytes)
        num_frames = dicom_service.get_num_frames(ds)
        logger.info(f"Loaded DICOM: {num_frames} frames, image_id={image_id}")

        metadata_summary = dicom_service.deidentify_metadata(ds)

        should_use_streaming = use_streaming if use_streaming is not None else (num_frames > STREAMING_THRESHOLD_FRAMES)

        if should_use_streaming:
            logger.info(f"Using streaming mode for {num_frames} frames")
            content, media_type, filename, detection_details, session_dir = _process_streaming_mode(
                image_id=image_id,
                output_format=output_format,
                frame_index=frame_index,
                ds=ds,
                metadata_summary=metadata_summary,
                num_frames=num_frames,
                client_ip=client_ip,
                use_streaming=use_streaming,
            )

            headers = {
                "Content-Disposition": f'attachment; filename="{filename}"',
                "X-Image-ID": image_id,
                "X-Total-Frames": str(num_frames),
                "X-Streaming-Mode": "true",
                "X-Average-Confidence": f"{detection_details['detection_stats'].get('average_confidence', 0):.4f}",
                "X-Fallback-Count": str(detection_details['detection_stats'].get('fallback_count', 0)),
            }
            if detection_details['detection_stats'].get('fallback_count', 0) > 0:
                headers["X-Warning"] = "Fallback mask used on some frames"

            if frame_index is not None:
                headers["X-Frame-Index"] = str(frame_index)

            return Response(
                content=content,
                media_type=media_type,
                headers=headers
            )

        else:
            logger.info(f"Using standard mode for {num_frames} frames")
            content, media_type, filename, detection_details = _process_standard_mode(
                ds=ds,
                image_id=image_id,
                output_format=output_format,
                frame_index=frame_index,
                num_frames=num_frames,
                metadata_summary=metadata_summary,
            )

            es_logger.log_operation(
                operation_type="deidentify",
                image_id=image_id,
                success=True,
                details={
                    "num_frames": num_frames,
                    "metadata_summary": metadata_summary,
                    "output_format": output_format,
                    "streaming": False,
                    **detection_details,
                },
                client_ip=client_ip
            )

            headers = {
                "Content-Disposition": f'attachment; filename="{filename}"',
                "X-Image-ID": image_id,
                "X-Total-Frames": str(num_frames),
                "X-Streaming-Mode": "false",
            }
            if frame_index is not None:
                headers["X-Frame-Index"] = str(frame_index)

            if media_type == "application/zip":
                return StreamingResponse(
                    iter([content]),
                    media_type=media_type,
                    headers=headers
                )
            else:
                return Response(
                    content=content,
                    media_type=media_type,
                    headers=headers
                )

    except HTTPException:
        if session_dir:
            temp_manager.cleanup(session_dir)
        raise
    except Exception as e:
        if session_dir:
            temp_manager.cleanup(session_dir)
        logger.exception(f"De-identification failed: {e}")
        es_logger.log_operation(
            operation_type="deidentify",
            image_id="unknown",
            success=False,
            details={"error": str(e)},
            client_ip=client_ip
        )
        raise HTTPException(status_code=500, detail=f"De-identification failed: {str(e)}")


@router.get("/status/{image_id}")
async def get_deidentify_status(image_id: str):
    ds = dicom_service.get_image(image_id)
    if not ds:
        return JSONResponse(
            status_code=404,
            content={"found": False, "message": "Image not found"}
        )

    num_frames = dicom_service.get_num_frames(ds)
    return {
        "found": True,
        "image_id": image_id,
        "num_frames": num_frames,
        "streaming_recommended": num_frames > STREAMING_THRESHOLD_FRAMES,
    }


@router.get("/config")
async def get_deidentify_config():
    return {
        "streaming_threshold_frames": STREAMING_THRESHOLD_FRAMES,
        "confidence_threshold": 0.60,
        "supported_formats": ["png", "dicom"],
    }
