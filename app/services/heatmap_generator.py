import io
import logging
import numpy as np
from typing import Tuple, Optional

from app.models.schemas import AnnotationVersion, AnnotationItem

logger = logging.getLogger(__name__)


class DiffHeatmapGenerator:
    COLORMAPS = {
        "jet": "JET",
        "hot": "HOT",
        "cool": "COOL",
        "viridis": "VIRIDIS",
        "plasma": "PLASMA",
        "inferno": "INFERNO",
        "magma": "MAGMA",
        "cividis": "CIVIDIS"
    }

    def _annotations_to_mask(
        self,
        annotations: list,
        img_w: int = 1024,
        img_h: int = 1024
    ) -> np.ndarray:
        mask = np.zeros((img_h, img_w), dtype=np.uint8)
        try:
            import cv2
            for ann in annotations:
                points = np.array([[p.x, p.y] for p in ann.points], dtype=np.int32)
                if len(points) < 3:
                    if len(points) == 2:
                        x1, y1 = points[0]
                        x2, y2 = points[1]
                        mask[min(y1, y2):max(y1, y2) + 1, min(x1, x2):max(x1, x2) + 1] = 1
                    elif len(points) == 1:
                        x, y = points[0]
                        r = 5
                        mask[max(0, y - r):min(img_h, y + r + 1), max(0, x - r):min(img_w, x + r + 1)] = 1
                    continue
                points = points.reshape((-1, 1, 2))
                cv2.fillPoly(mask, [points], 1)
        except ImportError:
            from PIL import Image, ImageDraw
            img = Image.new('L', (img_w, img_h), 0)
            draw = ImageDraw.Draw(img)
            for ann in annotations:
                pts = [(p.x, p.y) for p in ann.points]
                if len(pts) >= 3:
                    draw.polygon(pts, fill=1)
                elif len(pts) == 2:
                    x1, y1 = pts[0]
                    x2, y2 = pts[1]
                    draw.rectangle([min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)], fill=1)
            mask[:] = np.array(img)
        return mask.astype(np.float32)

    def _apply_colormap(self, diff_map: np.ndarray, colormap: str = "jet") -> np.ndarray:
        try:
            import cv2
            cmap_name = self.COLORMAPS.get(colormap, "jet")
            cv2_cmap = getattr(cv2, f"COLORMAP_{cmap_name}", cv2.COLORMAP_JET)
            normalized = (diff_map * 255).astype(np.uint8)
            colored = cv2.applyColorMap(normalized, cv2_cmap)
            return cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
        except ImportError:
            return self._pil_colormap(diff_map, colormap)

    def _pil_colormap(self, diff_map: np.ndarray, colormap: str) -> np.ndarray:
        from PIL import Image
        h, w = diff_map.shape
        result = np.zeros((h, w, 3), dtype=np.uint8)
        vals = (diff_map * 255).astype(np.uint8)

        if colormap in ("hot",):
            r = vals
            g = np.clip(vals.astype(int) - 85, 0, 255).astype(np.uint8)
            b = np.clip(vals.astype(int) - 170, 0, 255).astype(np.uint8)
        else:
            r = vals
            g = np.abs(vals.astype(int) - 128).astype(np.uint8)
            b = 255 - vals

        result[:, :, 0] = r
        result[:, :, 1] = g
        result[:, :, 2] = b
        return result

    def generate_diff_heatmap(
        self,
        version_a: AnnotationVersion,
        version_b: AnnotationVersion,
        colormap: str = "jet",
        normalize: bool = True,
        img_w: int = 1024,
        img_h: int = 1024
    ) -> Tuple[bytes, dict]:
        mask_a = self._annotations_to_mask(version_a.annotations, img_w, img_h)
        mask_b = self._annotations_to_mask(version_b.annotations, img_w, img_h)

        intersection = np.minimum(mask_a, mask_b)
        only_a = np.maximum(0, mask_a - mask_b)
        only_b = np.maximum(0, mask_b - mask_a)

        diff_map = only_a + only_b

        if normalize and diff_map.max() > 0:
            diff_map = diff_map / diff_map.max()

        colored = self._apply_colormap(diff_map, colormap)

        overlay = np.zeros((img_h, img_w, 3), dtype=np.uint8)
        overlay[intersection > 0] = [128, 128, 128]
        overlay[only_a > 0] = colored[only_a > 0]
        overlay[only_b > 0] = colored[only_b > 0]

        stats = {
            "intersection_pixels": int(intersection.sum()),
            "only_a_pixels": int(only_a.sum()),
            "only_b_pixels": int(only_b.sum()),
            "union_pixels": int((intersection + only_a + only_b).sum()),
            "total_pixels": img_h * img_w,
            "diff_ratio": round(float((only_a + only_b).sum()) / float(max((intersection + only_a + only_b).sum(), 1)), 4),
            "version_a": version_a.version_id,
            "version_b": version_b.version_id,
            "colormap": colormap
        }

        try:
            from PIL import Image
            img = Image.fromarray(overlay)
            buf = io.BytesIO()
            img.save(buf, format='PNG', optimize=True)
            png_bytes = buf.getvalue()
        except ImportError:
            png_bytes = self._fallback_png(overlay)

        logger.info(
            f"Heatmap generated: {version_a.version_id} vs {version_b.version_id}, "
            f"intersection={stats['intersection_pixels']}, "
            f"only_a={stats['only_a_pixels']}, only_b={stats['only_b_pixels']}, "
            f"diff_ratio={stats['diff_ratio']}"
        )

        return png_bytes, stats

    def _fallback_png(self, arr: np.ndarray) -> bytes:
        import struct
        import zlib

        h, w, _ = arr.shape

        def chunk(ctype, data):
            c = ctype + data
            return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c) & 0xffffffff)

        sig = b'\x89PNG\r\n\x1a\n'
        ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)

        raw = b""
        for row in arr:
            raw += b'\x00' + row.tobytes()

        idat = zlib.compress(raw, 9)

        return sig + chunk(b'IHDR', ihdr) + chunk(b'IDAT', idat) + chunk(b'IEND', b'')


diff_heatmap_generator = DiffHeatmapGenerator()
