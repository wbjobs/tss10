from fastapi import APIRouter, HTTPException, Request, File, UploadFile, Form
import json

from app.services.dicom_service import dicom_service
from app.services.annotation_service import annotation_service
from app.services.es_logger import es_logger
from app.models.schemas import AnnotationRequest
from fastapi.responses import Response

router = APIRouter(prefix="/api/annotation", tags=["annotation"])


def _get_client_ip(request: Request) -> str:
    forwarded = request.headers.get("X-Forwarded-For")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


@router.post("/apply")
async def apply_annotation(
    request: Request,
    body: AnnotationRequest,
    frame_index: int = 0
):
    client_ip = _get_client_ip(request)

    try:
        ds = dicom_service.get_image(body.image_id)
        if not ds:
            raise HTTPException(status_code=404, detail="Image not found")

        pixel_array = dicom_service.get_pixel_array(ds)
        num_frames = dicom_service.get_num_frames(ds)

        if frame_index < 0 or frame_index >= num_frames:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid frame index. Must be 0-{num_frames-1}"
            )

        if pixel_array.ndim == 2:
            frame = pixel_array
        else:
            frame = pixel_array[frame_index]

        normalized = dicom_service.normalize_image(frame)
        png_bytes = dicom_service.frame_to_png(normalized)

        annotated_bytes = annotation_service.apply_annotations(
            png_bytes,
            body.annotations
        )

        es_logger.log_annotation(
            image_id=body.image_id,
            success=True,
            num_annotations=len(body.annotations),
            client_ip=client_ip
        )

        return Response(
            content=annotated_bytes,
            media_type="image/png",
            headers={
                "X-Image-ID": body.image_id,
                "X-Frame-Index": str(frame_index),
                "X-Num-Annotations": str(len(body.annotations))
            }
        )

    except HTTPException:
        raise
    except Exception as e:
        es_logger.log_annotation(
            image_id=body.image_id if hasattr(body, 'image_id') else "unknown",
            success=False,
            client_ip=client_ip
        )
        raise HTTPException(status_code=500, detail=f"Annotation failed: {str(e)}")


@router.post("/apply-to-image")
async def apply_annotation_to_image(
    request: Request,
    file: UploadFile = File(...),
    annotations: str = Form(...)
):
    """Alternative endpoint: upload image + annotation JSON directly."""
    client_ip = _get_client_ip(request)
    image_id = "direct_upload"

    try:
        from app.models.schemas import AnnotationItem

        image_bytes = await file.read()
        ann_data = json.loads(annotations)
        annotation_items = [AnnotationItem(**a) for a in ann_data]

        annotated_bytes = annotation_service.apply_annotations(
            image_bytes,
            annotation_items
        )

        es_logger.log_annotation(
            image_id=image_id,
            success=True,
            num_annotations=len(annotation_items),
            client_ip=client_ip
        )

        return Response(
            content=annotated_bytes,
            media_type="image/png",
            headers={
                "X-Num-Annotations": str(len(annotation_items))
            }
        )

    except Exception as e:
        es_logger.log_annotation(
            image_id=image_id,
            success=False,
            client_ip=client_ip
        )
        raise HTTPException(status_code=500, detail=f"Annotation failed: {str(e)}")
