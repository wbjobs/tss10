from typing import List, Optional, Tuple, Dict, Any
from datetime import datetime
from pydantic import BaseModel, Field, ConfigDict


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


class UserInfo(BaseModel):
    user_id: str
    user_name: str
    role: str = "annotator"


class AnnotationVersion(BaseModel):
    version_id: str
    version_number: int
    image_id: str
    frame_index: int
    user: UserInfo
    annotations: List[AnnotationItem]
    parent_version: Optional[str] = None
    comment: Optional[str] = None
    created_at: str
    metadata: Dict[str, Any] = Field(default_factory=dict)


class AnnotationVersionSubmit(BaseModel):
    image_id: str
    frame_index: int = 0
    user_id: str
    user_name: str
    role: str = "annotator"
    annotations: List[AnnotationItem]
    parent_version: Optional[str] = None
    comment: Optional[str] = None


class IoUResult(BaseModel):
    annotation_id_a: str
    annotation_id_b: str
    label_a: str
    label_b: str
    iou: float
    intersection_area: float
    union_area: float
    area_a: float
    area_b: float


class ConsistencyReport(BaseModel):
    image_id: str
    frame_index: int
    version_a: str
    version_b: str
    user_a: str
    user_b: str
    mean_iou: float
    per_annotation_iou: List[IoUResult]
    matched_pairs: int
    unmatched_in_a: List[str]
    unmatched_in_b: List[str]
    overall_consistency: str


class MultiUserConsistency(BaseModel):
    image_id: str
    frame_index: int
    num_annotators: int
    pairwise_mean_iou: float
    consensus_score: float
    per_user_stats: Dict[str, Dict[str, Any]]
    pairwise_matrix: List[List[float]]
    user_order: List[str]


class ArbitrationRequest(BaseModel):
    image_id: str
    frame_index: int = 0
    version_ids: List[str]
    method: str = "logistic_regression"
    iou_threshold: float = 0.5


class ArbitrationResult(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    image_id: str
    frame_index: int
    input_versions: List[str]
    method: str
    recommended_annotations: List[AnnotationItem]
    confidence_scores: Dict[str, float]
    model_info: Dict[str, Any]
    consensus_level: str


class DiffHeatmapRequest(BaseModel):
    image_id: str
    frame_index: int = 0
    version_a: str
    version_b: str
    colormap: str = "jet"
    normalize: bool = True


class VersionHistory(BaseModel):
    image_id: str
    frame_index: int
    total_versions: int
    versions: List[AnnotationVersion]
