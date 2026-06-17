import io
import os
import uuid
import shutil
import tempfile
import zipfile
import logging
from typing import List, Tuple, Optional, Dict, Any, Generator, Callable
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


@dataclass
class FrameProcessResult:
    frame_index: int
    success: bool
    output_path: Optional[str] = None
    width: int = 0
    height: int = 0
    detection_info: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None


@dataclass
class StreamProcessSummary:
    image_id: str
    total_frames: int
    processed_frames: int
    success_frames: int
    failed_frames: int
    temp_dir: str
    output_files: List[str]
    metadata_summary: Dict[str, Any] = field(default_factory=dict)
    detection_stats: Dict[str, Any] = field(default_factory=dict)


class TempFileManager:
    def __init__(self, base_dir: Optional[str] = None):
        self.base_dir = base_dir or tempfile.gettempdir()
        self._session_dirs: List[str] = []

    def create_session_dir(self, prefix: str = "dicom_deid_") -> str:
        session_id = str(uuid.uuid4())
        session_dir = os.path.join(self.base_dir, f"{prefix}{session_id}")
        os.makedirs(session_dir, exist_ok=True)
        self._session_dirs.append(session_dir)
        logger.debug(f"Created temp session directory: {session_dir}")
        return session_dir

    def cleanup(self, session_dir: Optional[str] = None):
        if session_dir:
            if session_dir in self._session_dirs:
                self._cleanup_dir(session_dir)
                self._session_dirs.remove(session_dir)
        else:
            for d in self._session_dirs:
                self._cleanup_dir(d)
            self._session_dirs.clear()

    def _cleanup_dir(self, directory: str):
        try:
            if os.path.exists(directory):
                shutil.rmtree(directory)
                logger.debug(f"Cleaned up temp directory: {directory}")
        except Exception as e:
            logger.warning(f"Failed to cleanup temp directory {directory}: {e}")

    def __del__(self):
        try:
            self.cleanup()
        except Exception:
            pass


class FrameTempStore:
    def __init__(self, session_dir: str):
        self.session_dir = session_dir
        self._frame_files: Dict[int, str] = {}

    def save_frame(self, frame_index: int, image: np.ndarray) -> str:
        if image.ndim == 2:
            img = Image.fromarray(image, mode='L')
        elif image.ndim == 3 and image.shape[2] == 1:
            img = Image.fromarray(image[:, :, 0], mode='L')
        else:
            img = Image.fromarray(image.astype(np.uint8))

        filename = f"frame_{frame_index:06d}.png"
        filepath = os.path.join(self.session_dir, filename)
        img.save(filepath, format='PNG', optimize=True)
        self._frame_files[frame_index] = filepath
        return filepath

    def load_frame(self, frame_index: int) -> Optional[np.ndarray]:
        filepath = self._frame_files.get(frame_index)
        if not filepath or not os.path.exists(filepath):
            return None
        img = Image.open(filepath)
        return np.array(img)

    def get_frame_path(self, frame_index: int) -> Optional[str]:
        return self._frame_files.get(frame_index)

    def get_all_frame_paths(self) -> List[Tuple[int, str]]:
        return sorted(self._frame_files.items(), key=lambda x: x[0])

    def get_frame_count(self) -> int:
        return len(self._frame_files)


def stream_frames_from_dicom(
    ds: object,
    batch_size: int = 1
) -> Generator[Tuple[int, np.ndarray], None, None]:
    try:
        pixel_array = ds.pixel_array
    except AttributeError:
        raise ValueError("DICOM dataset has no pixel_data")

    if pixel_array.ndim == 2:
        yield 0, pixel_array
    elif pixel_array.ndim == 3:
        num_frames = pixel_array.shape[0]
        for i in range(num_frames):
            yield i, pixel_array[i]
    elif pixel_array.ndim == 4:
        num_frames = pixel_array.shape[0]
        for i in range(num_frames):
            yield i, pixel_array[i, :, :, 0] if pixel_array.shape[3] == 1 else pixel_array[i]
    else:
        raise ValueError(f"Unsupported pixel array dimensions: {pixel_array.ndim}")


def stream_single_frame_from_dicom(
    ds: object,
    frame_index: int
) -> np.ndarray:
    try:
        pixel_array = ds.pixel_array
    except AttributeError:
        raise ValueError("DICOM dataset has no pixel_data")

    if pixel_array.ndim == 2:
        if frame_index != 0:
            raise IndexError(f"Frame index {frame_index} out of range (single frame)")
        return pixel_array
    elif pixel_array.ndim >= 3:
        if frame_index < 0 or frame_index >= pixel_array.shape[0]:
            raise IndexError(f"Frame index {frame_index} out of range (0-{pixel_array.shape[0]-1})")
        frame = pixel_array[frame_index]
        if frame.ndim == 3 and frame.shape[2] == 1:
            return frame[:, :, 0]
        return frame
    else:
        raise ValueError(f"Unsupported pixel array dimensions: {pixel_array.ndim}")


def build_zip_from_frames(
    frame_files: List[Tuple[int, str]],
    output_path: Optional[str] = None
) -> Tuple[str, int]:
    if output_path is None:
        output_path = tempfile.mktemp(suffix=".zip")

    total_size = 0
    with zipfile.ZipFile(output_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for idx, filepath in frame_files:
            if os.path.exists(filepath):
                arcname = f"frame_{idx:04d}.png"
                zf.write(filepath, arcname=arcname)
                total_size += os.path.getsize(filepath)

    return output_path, total_size


def merge_frames_to_dicom(
    frame_files: List[Tuple[int, str]],
    template_ds: object,
    output_path: Optional[str] = None
) -> Tuple[str, np.ndarray]:
    try:
        import pydicom
        from pydicom.uid import generate_uid
    except ImportError:
        raise RuntimeError("pydicom is required for DICOM output")

    frames = []
    for idx, filepath in sorted(frame_files, key=lambda x: x[0]):
        if os.path.exists(filepath):
            img = Image.open(filepath)
            frames.append(np.array(img))

    if not frames:
        raise ValueError("No valid frames to merge")

    stacked = np.stack(frames) if len(frames) > 1 else frames[0]

    template_ds.PixelData = stacked.tobytes()
    template_ds.Rows = stacked.shape[-2]
    template_ds.Columns = stacked.shape[-1]
    if stacked.ndim == 3:
        template_ds.NumberOfFrames = stacked.shape[0]
    template_ds.SOPInstanceUID = generate_uid()
    template_ds.StudyInstanceUID = generate_uid()
    template_ds.SeriesInstanceUID = generate_uid()

    if output_path is None:
        output_path = tempfile.mktemp(suffix=".dcm")

    template_ds.save_as(output_path)

    return output_path, stacked


def get_output_stream(
    frame_files: List[Tuple[int, str]],
    output_format: str = "png",
    template_ds: object = None,
    frame_index: Optional[int] = None
) -> Tuple[bytes, str, str]:
    if frame_index is not None and output_format == "png":
        for idx, filepath in frame_files:
            if idx == frame_index and os.path.exists(filepath):
                with open(filepath, "rb") as f:
                    return f.read(), "image/png", f"frame_{frame_index:04d}.png"
        raise ValueError(f"Frame {frame_index} not found")

    if output_format == "dicom":
        if template_ds is None:
            raise ValueError("Template DICOM dataset is required for DICOM output")
        dicom_path, _ = merge_frames_to_dicom(frame_files, template_ds)
        with open(dicom_path, "rb") as f:
            content = f.read()
        os.unlink(dicom_path)
        return content, "application/dicom", "deidentified.dcm"
    else:
        zip_path, _ = build_zip_from_frames(frame_files)
        with open(zip_path, "rb") as f:
            content = f.read()
        os.unlink(zip_path)
        return content, "application/zip", "deidentified_frames.zip"


temp_manager = TempFileManager()
