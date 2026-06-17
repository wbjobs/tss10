from typing import List, Optional, Tuple
from pydantic import BaseModel, Field


class AnnotationPoint(BaseModel):
    x: float
    y: float


class AnnotationItem(BaseModel):
    id: str
    label: str
    points: List[AnnotationPoint]
    color: str = "#FF0000"
    arrow: bool = True


class AnnotationRequest(BaseModel):
    image_id: str
    annotations: List[AnnotationItem]


class DeidentifyResponse(BaseModel):
    success: bool
    message: str
    image_id: str
    num_frames: int
    output_format: str
    metadata_summary: dict


class AnnotationResponse(BaseModel):
    success: bool
    message: str
    image_id: str
    num_annotations: int


class OperationLog(BaseModel):
    timestamp: str
    operation_type: str
    image_id: str
    success: bool
    details: dict = Field(default_factory=dict)
    client_ip: Optional[str] = None
