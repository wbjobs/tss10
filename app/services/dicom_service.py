import io
import uuid
import logging
from typing import List, Tuple, Optional, Generator, Callable

import numpy as np
from PIL import Image


try:
    import pydicom
    from pydicom.dataset import Dataset
    from pydicom.uid import generate_uid
    _PYDICOM_AVAILABLE = True
except ImportError:
    pydicom = None
    Dataset = None
    generate_uid = None
    _PYDICOM_AVAILABLE = False


TAGS_TO_REMOVE = [
    (0x0010, 0x0010),
    (0x0010, 0x0020),
    (0x0010, 0x0030),
    (0x0010, 0x0040),
    (0x0010, 0x1010),
    (0x0010, 0x1040),
    (0x0010, 0x1050),
    (0x0010, 0x1080),
    (0x0010, 0x2154),
    (0x0010, 0x2180),
    (0x0010, 0x21B0),
    (0x0010, 0x2297),
    (0x0010, 0x2298),
    (0x0010, 0x2299),
    (0x0010, 0x4000),
    (0x0008, 0x0050),
    (0x0008, 0x0080),
    (0x0008, 0x0081),
    (0x0008, 0x0090),
    (0x0008, 0x1030),
    (0x0008, 0x103E),
    (0x0008, 0x1040),
    (0x0008, 0x1048),
    (0x0008, 0x1050),
    (0x0008, 0x1060),
    (0x0008, 0x1070),
    (0x0008, 0x1080),
    (0x0008, 0x1110),
    (0x0008, 0x1120),
    (0x0008, 0x1140),
    (0x0008, 0x0018),
    (0x0020, 0x000D),
    (0x0020, 0x000E),
    (0x0020, 0x0010),
    (0x0020, 0x0011),
    (0x0032, 0x1032),
    (0x0032, 0x1033),
    (0x0032, 0x1060),
    (0x0040, 0x0275),
    (0x0040, 0x1001),
    (0x0040, 0x2016),
    (0x0040, 0x2017),
]

TAGS_TO_KEEP_AGE = (0x0010, 0x1010)
TAGS_TO_KEEP_SEX = (0x0010, 0x0040)


class DicomService:
    def __init__(self):
        self._image_store: dict = {}

    def is_available(self) -> bool:
        return _PYDICOM_AVAILABLE

    def _check_available(self):
        if not _PYDICOM_AVAILABLE:
            raise RuntimeError("pydicom is not installed. DICOM functionality is unavailable.")

    def load_dicom(self, file_bytes: bytes) -> Tuple[object, str]:
        self._check_available()
        image_id = str(uuid.uuid4())
        ds = pydicom.dcmread(io.BytesIO(file_bytes))
        self._image_store[image_id] = ds
        return ds, image_id

    def get_image(self, image_id: str) -> Optional[object]:
        return self._image_store.get(image_id)

    def deidentify_metadata(self, ds: object) -> dict:
        self._check_available()
        removed_tags = []
        kept_tags = {}

        patient_age = None
        patient_sex = None

        if TAGS_TO_KEEP_AGE in ds:
            patient_age = str(ds[TAGS_TO_KEEP_AGE].value)
            kept_tags["PatientAge"] = patient_age

        if TAGS_TO_KEEP_SEX in ds:
            patient_sex = str(ds[TAGS_TO_KEEP_SEX].value)
            kept_tags["PatientSex"] = patient_sex

        for tag in TAGS_TO_REMOVE:
            if tag in ds:
                try:
                    tag_name = ds[tag].name
                except Exception:
                    tag_name = f"Tag_{tag[0]:04X}_{tag[1]:04X}"
                removed_tags.append(tag_name)
                del ds[tag]

        ds.PatientName = "Anonymous^Patient"
        ds.PatientID = "ANONYMOUS"
        ds.PatientBirthDate = ""
        ds.SOPInstanceUID = generate_uid()
        ds.StudyInstanceUID = generate_uid()
        ds.SeriesInstanceUID = generate_uid()

        return {
            "removed_tags_count": len(removed_tags),
            "removed_tags": removed_tags[:20],
            "kept_tags": kept_tags,
            "patient_age": patient_age,
            "patient_sex": patient_sex,
        }

    def get_pixel_array(self, ds: object) -> np.ndarray:
        self._check_available()
        pixel_array = ds.pixel_array
        if pixel_array.ndim == 2:
            pixel_array = pixel_array[np.newaxis, ...]
        return pixel_array

    def get_num_frames(self, ds: object) -> int:
        self._check_available()
        if hasattr(ds, 'NumberOfFrames') and ds.NumberOfFrames:
            return int(ds.NumberOfFrames)
        pixel_array = ds.pixel_array
        if pixel_array.ndim == 2:
            return 1
        return pixel_array.shape[0]

    def normalize_image(self, pixel_array: np.ndarray) -> np.ndarray:
        arr = pixel_array.astype(np.float32)
        min_val = arr.min()
        max_val = arr.max()
        if max_val == min_val:
            return np.zeros_like(arr, dtype=np.uint8)
        normalized = ((arr - min_val) / (max_val - min_val) * 255).astype(np.uint8)
        return normalized

    def frame_to_png(self, frame: np.ndarray) -> bytes:
        if frame.ndim == 2:
            img = Image.fromarray(frame, mode='L')
        else:
            img = Image.fromarray(frame)
        buf = io.BytesIO()
        img.save(buf, format='PNG')
        return buf.getvalue()

    def save_deidentified_dicom(self, ds: object, pixel_array: np.ndarray) -> bytes:
        self._check_available()
        ds.PixelData = pixel_array.tobytes()
        ds.Rows = pixel_array.shape[-2]
        ds.Columns = pixel_array.shape[-1]
        if pixel_array.ndim == 3:
            ds.NumberOfFrames = pixel_array.shape[0]

        buf = io.BytesIO()
        ds.save_as(buf)
        return buf.getvalue()

    def get_stored_image_ids(self) -> List[str]:
        return list(self._image_store.keys())

    def stream_frames(self, image_id: str) -> Generator[Tuple[int, np.ndarray], None, None]:
        self._check_available()
        ds = self.get_image(image_id)
        if not ds:
            raise ValueError(f"Image {image_id} not found")

        from app.services.streaming import stream_frames_from_dicom
        yield from stream_frames_from_dicom(ds)

    def get_frame(self, image_id: str, frame_index: int) -> np.ndarray:
        self._check_available()
        ds = self.get_image(image_id)
        if not ds:
            raise ValueError(f"Image {image_id} not found")

        from app.services.streaming import stream_single_frame_from_dicom
        return stream_single_frame_from_dicom(ds, frame_index)

    def process_streaming_deidentify(
        self,
        image_id: str,
        temp_store: object,
        progress_callback: Optional[Callable[[int, int], None]] = None
    ) -> "StreamProcessSummary":
        self._check_available()

        from app.services.streaming import (
            StreamProcessSummary,
            FrameProcessResult,
            FrameTempStore
        )
        from app.services.face_detection import head_detection_service

        ds = self.get_image(image_id)
        if not ds:
            raise ValueError(f"Image {image_id} not found")

        num_frames = self.get_num_frames(ds)
        metadata_summary = self.deidentify_metadata(ds)

        detection_stats = {
            "total_regions": 0,
            "by_method": {"haar": 0, "morphological": 0, "hybrid": 0, "fallback": 0},
            "fallback_count": 0,
            "low_confidence_frames": 0,
            "average_confidence": 0.0,
            "confidences": []
        }

        success_count = 0
        failed_count = 0

        for frame_idx, frame in self.stream_frames(image_id):
            try:
                normalized = self.normalize_image(frame)

                deid_frame, detection = head_detection_service.deidentify_frame(normalized)

                detection_stats["total_regions"] += len(detection.regions)
                detection_stats["by_method"][detection.method] = detection_stats["by_method"].get(detection.method, 0) + 1
                if detection.fallback_used:
                    detection_stats["fallback_count"] += 1
                if detection.confidence < 0.60:
                    detection_stats["low_confidence_frames"] += 1
                detection_stats["confidences"].append(detection.confidence)

                temp_store.save_frame(frame_idx, deid_frame)
                success_count += 1

                if progress_callback:
                    progress_callback(frame_idx + 1, num_frames)

            except Exception as e:
                logger = logging.getLogger(__name__)
                logger.error(f"Failed to process frame {frame_idx}: {e}")
                failed_count += 1

        if detection_stats["confidences"]:
            detection_stats["average_confidence"] = sum(detection_stats["confidences"]) / len(detection_stats["confidences"])
        detection_stats["confidences"] = detection_stats["confidences"][:100]

        return StreamProcessSummary(
            image_id=image_id,
            total_frames=num_frames,
            processed_frames=success_count + failed_count,
            success_frames=success_count,
            failed_frames=failed_count,
            temp_dir=temp_store.session_dir,
            output_files=[p for _, p in temp_store.get_all_frame_paths()],
            metadata_summary=metadata_summary,
            detection_stats=detection_stats
        )


dicom_service = DicomService()
