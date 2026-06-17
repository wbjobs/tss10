from typing import Optional

from fastapi import APIRouter, Query

from app.services.es_logger import es_logger

router = APIRouter(prefix="/api/logs", tags=["logs"])


@router.get("")
async def get_logs(
    operation_type: Optional[str] = Query(None, description="Filter by operation type"),
    image_id: Optional[str] = Query(None, description="Filter by image ID"),
    limit: int = Query(100, ge=1, le=1000, description="Maximum number of logs to return")
):
    logs = es_logger.query_logs(
        operation_type=operation_type,
        image_id=image_id,
        limit=limit
    )
    return {
        "count": len(logs),
        "logs": logs
    }


@router.get("/summary")
async def get_logs_summary():
    all_logs = es_logger.query_logs(limit=1000)

    summary = {
        "total": len(all_logs),
        "by_operation": {},
        "success_rate": 0.0
    }

    success_count = 0
    for log in all_logs:
        op_type = log.get("operation_type", "unknown")
        summary["by_operation"][op_type] = summary["by_operation"].get(op_type, 0) + 1
        if log.get("success", False):
            success_count += 1

    if all_logs:
        summary["success_rate"] = round(success_count / len(all_logs), 4)

    return summary
