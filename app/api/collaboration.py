import io
import logging
from typing import List, Optional

from fastapi import APIRouter, HTTPException, Query, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from app.models.schemas import (
    AnnotationVersionSubmit,
    AnnotationVersion,
    ConsistencyReport,
    MultiUserConsistency,
    ArbitrationRequest,
    ArbitrationResult,
    DiffHeatmapRequest,
    VersionHistory
)
from app.services.version_manager import version_manager
from app.services.consistency import consistency_calculator
from app.services.heatmap_generator import diff_heatmap_generator
from app.services.arbitration import annotation_arbitrator

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/collaboration", tags=["collaboration"])


@router.post("/versions", response_model=AnnotationVersion)
async def submit_annotation_version(submit: AnnotationVersionSubmit, request: Request):
    try:
        version = version_manager.submit_version(submit)
        try:
            from app.services.es_logger import es_logger
            if es_logger:
                es_logger.log_operation(
                    operation_type="annotation_version_submit",
                    image_id=submit.image_id,
                    success=True,
                    details={
                        "version_id": version.version_id,
                        "version_number": version.version_number,
                        "user_id": submit.user_id,
                        "user_name": submit.user_name,
                        "num_annotations": len(submit.annotations),
                        "frame_index": submit.frame_index,
                        "client_ip": request.client.host if request.client else None
                    }
                )
        except Exception:
            pass
        return version
    except Exception as e:
        logger.error(f"Failed to submit annotation version: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/versions/{version_id}", response_model=AnnotationVersion)
async def get_annotation_version(version_id: str):
    version = version_manager.get_version(version_id)
    if not version:
        raise HTTPException(status_code=404, detail=f"Version {version_id} not found")
    return version


@router.delete("/versions/{version_id}")
async def delete_annotation_version(version_id: str):
    success = version_manager.delete_version(version_id)
    if not success:
        raise HTTPException(status_code=404, detail=f"Version {version_id} not found")
    return {"success": True, "message": f"Version {version_id} deleted"}


@router.get("/history/{image_id}", response_model=VersionHistory)
async def get_version_history(
    image_id: str,
    frame_index: int = Query(0, ge=0)
):
    history = version_manager.get_version_history(image_id, frame_index)
    return history


@router.get("/annotators/{image_id}")
async def get_annotators_list(
    image_id: str,
    frame_index: int = Query(0, ge=0)
):
    annotators = version_manager.get_annotators(image_id, frame_index)
    return {
        "image_id": image_id,
        "frame_index": frame_index,
        "num_annotators": len(annotators),
        "annotators": annotators
    }


@router.get("/consistency/pairwise", response_model=ConsistencyReport)
async def compare_two_versions(
    version_a: str = Query(..., description="First version ID"),
    version_b: str = Query(..., description="Second version ID"),
    iou_threshold: float = Query(0.3, ge=0.0, le=1.0),
    img_w: int = Query(1024, ge=64, le=4096),
    img_h: int = Query(1024, ge=64, le=4096)
):
    result = version_manager.compare_versions(version_a, version_b)
    if not result:
        raise HTTPException(
            status_code=404,
            detail="Versions not found or belong to different images/frames"
        )

    va, vb = result
    report = consistency_calculator.compare_two_versions(
        va, vb, iou_threshold, img_w, img_h
    )
    return report


@router.get("/consistency/multi-user", response_model=MultiUserConsistency)
async def get_multi_user_consistency(
    image_id: str,
    frame_index: int = Query(0, ge=0),
    iou_threshold: float = Query(0.3, ge=0.0, le=1.0),
    img_w: int = Query(1024, ge=64, le=4096),
    img_h: int = Query(1024, ge=64, le=4096)
):
    history = version_manager.get_version_history(image_id, frame_index)
    if history.total_versions < 2:
        raise HTTPException(
            status_code=400,
            detail=f"At least 2 versions needed, got {history.total_versions}"
        )

    latest_per_user = {}
    for v in history.versions:
        uid = v.user.user_id
        if uid not in latest_per_user or v.version_number > latest_per_user[uid].version_number:
            latest_per_user[uid] = v

    versions = list(latest_per_user.values())
    if len(versions) < 2:
        raise HTTPException(
            status_code=400,
            detail="At least 2 different annotators needed"
        )

    consistency = consistency_calculator.compute_multiuser_consistency(
        versions, iou_threshold, img_w, img_h
    )
    return consistency


@router.post("/heatmap/diff")
async def generate_diff_heatmap(request: DiffHeatmapRequest):
    result = version_manager.compare_versions(request.version_a, request.version_b)
    if not result:
        raise HTTPException(
            status_code=404,
            detail="Versions not found or belong to different images/frames"
        )

    va, vb = result
    img_w = 1024
    img_h = 1024

    png_bytes, stats = diff_heatmap_generator.generate_diff_heatmap(
        va, vb,
        colormap=request.colormap,
        normalize=request.normalize,
        img_w=img_w,
        img_h=img_h
    )

    headers = {
        "X-Version-A": request.version_a,
        "X-Version-B": request.version_b,
        "X-Diff-Ratio": str(stats["diff_ratio"]),
        "X-Intersection-Pixels": str(stats["intersection_pixels"]),
        "X-Only-A-Pixels": str(stats["only_a_pixels"]),
        "X-Only-B-Pixels": str(stats["only_b_pixels"])
    }

    return Response(
        content=png_bytes,
        media_type="image/png",
        headers=headers
    )


@router.get("/heatmap/diff")
async def generate_diff_heatmap_get(
    version_a: str = Query(..., description="First version ID"),
    version_b: str = Query(..., description="Second version ID"),
    colormap: str = Query("jet", description="jet, hot, cool, viridis, plasma, inferno, magma, cividis"),
    normalize: bool = Query(True),
    img_w: int = Query(1024, ge=64, le=4096),
    img_h: int = Query(1024, ge=64, le=4096)
):
    result = version_manager.compare_versions(version_a, version_b)
    if not result:
        raise HTTPException(
            status_code=404,
            detail="Versions not found or belong to different images/frames"
        )

    va, vb = result

    png_bytes, stats = diff_heatmap_generator.generate_diff_heatmap(
        va, vb,
        colormap=colormap,
        normalize=normalize,
        img_w=img_w,
        img_h=img_h
    )

    headers = {
        "X-Version-A": version_a,
        "X-Version-B": version_b,
        "X-Diff-Ratio": str(stats["diff_ratio"]),
        "X-Intersection-Pixels": str(stats["intersection_pixels"]),
        "X-Only-A-Pixels": str(stats["only_a_pixels"]),
        "X-Only-B-Pixels": str(stats["only_b_pixels"])
    }

    return Response(
        content=png_bytes,
        media_type="image/png",
        headers=headers
    )


@router.post("/arbitrate", response_model=ArbitrationResult)
async def arbitrate_annotations(request: ArbitrationRequest, http_request: Request):
    if len(request.version_ids) < 2:
        raise HTTPException(
            status_code=400,
            detail="At least 2 version IDs are required for arbitration"
        )

    versions = []
    for vid in request.version_ids:
        v = version_manager.get_version(vid)
        if not v:
            raise HTTPException(status_code=404, detail=f"Version {vid} not found")
        if v.image_id != request.image_id or v.frame_index != request.frame_index:
            raise HTTPException(
                status_code=400,
                detail=f"Version {vid} does not match the specified image/frame"
            )
        versions.append(v)

    result = annotation_arbitrator.arbitrate(
        versions,
        method=request.method,
        iou_threshold=request.iou_threshold
    )

    try:
        from app.services.es_logger import es_logger
        if es_logger:
            es_logger.log_operation(
                operation_type="annotation_arbitration",
                image_id=request.image_id,
                success=True,
                details={
                    "input_versions": request.version_ids,
                    "method": request.method,
                    "num_recommended": len(result.recommended_annotations),
                    "consensus_level": result.consensus_level,
                    "client_ip": http_request.client.host if http_request.client else None
                }
            )
    except Exception:
        pass

    return result


@router.post("/arbitrate/train-sample")
async def add_training_sample(
    user_id: str,
    user_role: str = "annotator",
    historical_consistency: float = Query(0.5, ge=0.0, le=1.0),
    annotation_area: float = Query(1000.0, ge=0.0),
    label: str = "Tumor",
    version_number: int = Query(1, ge=1)
):
    annotation_arbitrator.add_training_sample(
        user_id=user_id,
        user_role=user_role,
        historical_consistency=historical_consistency,
        annotation_area=annotation_area,
        label=label,
        version_number=version_number
    )
    return {
        "success": True,
        "message": "Training sample added",
        "total_samples": len(annotation_arbitrator._training_samples)
    }


@router.get("/stats")
async def get_collaboration_stats():
    return {
        "total_versions_stored": len(version_manager._versions),
        "num_images_with_versions": len(version_manager._image_frame_versions),
        "num_users_with_versions": len(version_manager._user_versions),
        "arbitration_model_trained": annotation_arbitrator._model_trained,
        "arbitration_training_samples": len(annotation_arbitrator._training_samples),
        "available_colormaps": list(diff_heatmap_generator.COLORMAPS.keys())
    }
