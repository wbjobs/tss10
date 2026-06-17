import logging
from datetime import datetime, timezone
from typing import Optional

from app.config import settings
from app.models.schemas import OperationLog

logger = logging.getLogger(__name__)


class ElasticsearchLogger:
    def __init__(self):
        self._client = None
        self._enabled = settings.elasticsearch_enabled
        if self._enabled:
            self._init_client()

    def _init_client(self):
        try:
            from elasticsearch import Elasticsearch
            self._client = Elasticsearch([settings.elasticsearch_host])
            if not self._client.indices.exists(index=settings.elasticsearch_index):
                self._client.indices.create(
                    index=settings.elasticsearch_index,
                    body={
                        "mappings": {
                            "properties": {
                                "timestamp": {"type": "date"},
                                "operation_type": {"type": "keyword"},
                                "image_id": {"type": "keyword"},
                                "success": {"type": "boolean"},
                                "details": {"type": "object"},
                                "client_ip": {"type": "keyword"}
                            }
                        }
                    }
                )
            logger.info("Elasticsearch client initialized successfully")
        except Exception as e:
            logger.warning(f"Failed to initialize Elasticsearch client: {e}")
            self._client = None
            self._enabled = False

    def is_available(self) -> bool:
        return self._enabled and self._client is not None

    def log_operation(
        self,
        operation_type: str,
        image_id: str,
        success: bool,
        details: dict = None,
        client_ip: Optional[str] = None
    ):
        timestamp = datetime.now(timezone.utc).isoformat()

        log_entry = OperationLog(
            timestamp=timestamp,
            operation_type=operation_type,
            image_id=image_id,
            success=success,
            details=details or {},
            client_ip=client_ip
        )

        logger.info(
            f"Operation: {operation_type}, Image: {image_id}, "
            f"Success: {success}, Details: {details}"
        )

        if self.is_available():
            try:
                self._client.index(
                    index=settings.elasticsearch_index,
                    body=log_entry.model_dump()
                )
            except Exception as e:
                logger.warning(f"Failed to log to Elasticsearch: {e}")

    def log_deidentify(
        self,
        image_id: str,
        success: bool,
        num_frames: int = 0,
        metadata_summary: dict = None,
        face_detected: int = 0,
        output_format: str = "png",
        client_ip: Optional[str] = None
    ):
        self.log_operation(
            operation_type="deidentify",
            image_id=image_id,
            success=success,
            details={
                "num_frames": num_frames,
                "metadata_summary": metadata_summary or {},
                "faces_detected": face_detected,
                "output_format": output_format
            },
            client_ip=client_ip
        )

    def log_annotation(
        self,
        image_id: str,
        success: bool,
        num_annotations: int = 0,
        client_ip: Optional[str] = None
    ):
        self.log_operation(
            operation_type="annotation",
            image_id=image_id,
            success=success,
            details={
                "num_annotations": num_annotations
            },
            client_ip=client_ip
        )

    def query_logs(
        self,
        operation_type: Optional[str] = None,
        image_id: Optional[str] = None,
        limit: int = 100
    ) -> list:
        if not self.is_available():
            return []

        query = {"query": {"bool": {"must": []}}}

        if operation_type:
            query["query"]["bool"]["must"].append(
                {"term": {"operation_type": operation_type}}
            )
        if image_id:
            query["query"]["bool"]["must"].append(
                {"term": {"image_id": image_id}}
            )

        if not query["query"]["bool"]["must"]:
            query["query"] = {"match_all": {}}

        query["sort"] = [{"timestamp": {"order": "desc"}}]
        query["size"] = limit

        try:
            result = self._client.search(
                index=settings.elasticsearch_index,
                body=query
            )
            return [hit["_source"] for hit in result["hits"]["hits"]]
        except Exception as e:
            logger.warning(f"Failed to query logs from Elasticsearch: {e}")
            return []


es_logger = ElasticsearchLogger()
