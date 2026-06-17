import io
import zipfile
from typing import Optional

from fastapi import APIRouter, UploadFile, File, HTTPException, Request, Query
from fastapi.responses import Response, StreamingResponse, JSONResponse

from app.services.dicom_service import dicom_service
from app.services.face_detection import face_detection_service
from app.services.es_logger import es_logger

router = APIRouter(prefix="/api/deidentify", tags=["de-identification"])


def _get_client_ip(request: Request) -> str:
    forwarded = request.headers.get("X-Forwarded-For")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


@router.post("/upload")
async def deidentify_upload(
    request: Request,
    file: UploadFile = File(...),
    output_format: str = Query("png", description="Output format: png or dicom"),
    frame_index: Optional[int] = Query(None, description="Specific frame index (0-based)")
):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file uploaded")

    if output_format not in ["png", "dicom"]:
        raise HTTPException(status_code=400, detail="Invalid output format. Use 'png' or 'dicom'")

    client_ip = _get_client_ip(request)

    try:
        file_bytes = await file.read()

        ds, image_id = dicom_service.load_dicom(file_bytes)
        num_frames = dicom_service.get_num_frames(ds)

        metadata_summary = dicom_service.deidentify_metadata(ds)

        pixel_array = dicom_service.get_pixel_array(ds)
        normalized_frames = []
        total_faces_detected = 0

        if pixel_array.ndim == 2:
            frames = [pixel_array]
        else:
            frames = [pixel_array[i] for i in range(pixel_array.shape[0])]

        for idx, frame in enumerate(frames):
            normalized = dicom_service.normalize_image(frame)
            deid_frame, faces = face_detection_service.deidentify_frame(normalized)
            total_faces_detected += len(faces)
            normalized_frames.append(deid_frame)

        if output_format == "dicom":
            import numpy as np
            stacked = np.stack(normalized_frames) if len(normalized_frames) > 1 else normalized_frames[0]
            dicom_bytes = dicom_service.save_deidentified_dicom(ds, stacked)

            es_logger.log_deidentify(
                image_id=image_id,
                success=True,
                num_frames=num_frames,
                metadata_summary=metadata_summary,
                face_detected=total_faces_detected,
                output_format=output_format,
                client_ip=client_ip
            )

            return Response(
                content=dicom_bytes,
                media_type="application/dicom",
                headers={
                    "Content-Disposition": f'attachment; filename="deidentified_{image_id}.dcm"',
                    "X-Image-ID": image_id
                }
            )
        else:
            if frame_index is not None:
                if frame_index < 0 or frame_index >= len(normalized_frames):
                    raise HTTPException(status_code=400, detail=f"Invalid frame index. Must be 0-{len(normalized_frames)-1}")
                png_bytes = dicom_service.frame_to_png(normalized_frames[frame_index])
                es_logger.log_deidentify(
                    image_id=image_id,
                    success=True,
                    num_frames=num_frames,
                    metadata_summary=metadata_summary,
                    face_detected=total_faces_detected,
                    output_format=output_format,
                    client_ip=client_ip
                )
                return Response(
                    content=png_bytes,
                    media_type="image/png",
                    headers={
                        "X-Image-ID": image_id,
                        "X-Frame-Index": str(frame_index),
                        "X-Total-Frames": str(num_frames)
                    }
                )
            else:
                zip_buffer = io.BytesIO()
                with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
                    for idx, frame in enumerate(normalized_frames):
                        png_bytes = dicom_service.frame_to_png(frame)
                        zf.writestr(f"frame_{idx:04d}.png", png_bytes)
                zip_buffer.seek(0)

                es_logger.log_deidentify(
                    image_id=image_id,
                    success=True,
                    num_frames=num_frames,
                    metadata_summary=metadata_summary,
                    face_detected=total_faces_detected,
                    output_format=output_format,
                    client_ip=client_ip
                )

                return StreamingResponse(
                    iter([zip_buffer.read()]),
                    media_type="application/zip",
                    headers={
                        "Content-Disposition": f'attachment; filename="deidentified_{image_id}.zip"',
                        "X-Image-ID": image_id,
                        "X-Total-Frames": str(num_frames)
                    }
                )

    except Exception as e:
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
        "num_frames": num_frames
    }
