import io
import math
from typing import List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from app.models.schemas import AnnotationItem


def hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
    hex_color = hex_color.lstrip('#')
    return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))


class AnnotationService:
    def _draw_arrow(
        self,
        draw: ImageDraw.ImageDraw,
        start: Tuple[float, float],
        end: Tuple[float, float],
        color: Tuple[int, int, int],
        width: int = 2,
        head_size: int = 10
    ):
        draw.line([start, end], fill=color, width=width)

        dx = end[0] - start[0]
        dy = end[1] - start[1]
        angle = math.atan2(dy, dx)

        head_angle = math.pi / 6
        x1 = end[0] - head_size * math.cos(angle - head_angle)
        y1 = end[1] - head_size * math.sin(angle - head_angle)
        x2 = end[0] - head_size * math.cos(angle + head_angle)
        y2 = end[1] - head_size * math.sin(angle + head_angle)

        draw.polygon([end, (x1, y1), (x2, y2)], fill=color)

    def _draw_label(
        self,
        draw: ImageDraw.ImageDraw,
        text: str,
        position: Tuple[float, float],
        color: Tuple[int, int, int],
        font_size: int = 14
    ):
        try:
            font = ImageFont.truetype("arial.ttf", font_size)
        except Exception:
            font = ImageFont.load_default()

        bbox = draw.textbbox(position, text, font=font)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]

        bg_x = position[0] - 2
        bg_y = position[1] - 2
        bg_w = text_w + 4
        bg_h = text_h + 4

        draw.rectangle(
            [bg_x, bg_y, bg_x + bg_w, bg_y + bg_h],
            fill=(0, 0, 0, 180)
        )
        draw.text(position, text, fill=color, font=font)

    def _get_center(self, points: List[Tuple[float, float]]) -> Tuple[float, float]:
        if not points:
            return (0, 0)
        avg_x = sum(p[0] for p in points) / len(points)
        avg_y = sum(p[1] for p in points) / len(points)
        return (avg_x, avg_y)

    def apply_annotations(
        self,
        image_bytes: bytes,
        annotations: List[AnnotationItem]
    ) -> bytes:
        img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        draw = ImageDraw.Draw(img, 'RGBA')

        for ann in annotations:
            color_rgb = hex_to_rgb(ann.color)
            points = [(p.x, p.y) for p in ann.points]

            if len(points) >= 3:
                draw.polygon(points, outline=color_rgb, width=2)
            elif len(points) == 2:
                if ann.arrow:
                    self._draw_arrow(draw, points[0], points[1], color_rgb, width=2)
                else:
                    draw.line(points, fill=color_rgb, width=2)
            elif len(points) == 1:
                r = 5
                draw.ellipse(
                    [points[0][0] - r, points[0][1] - r,
                     points[0][0] + r, points[0][1] + r],
                    outline=color_rgb, width=2
                )

            if ann.label:
                center = self._get_center(points)
                label_pos = (center[0] + 10, center[1] - 10)
                self._draw_label(draw, ann.label, label_pos, color_rgb)

        buf = io.BytesIO()
        img.save(buf, format='PNG')
        return buf.getvalue()

    def apply_annotations_array(
        self,
        image_array: np.ndarray,
        annotations: List[AnnotationItem]
    ) -> np.ndarray:
        img_bytes = self._array_to_png_bytes(image_array)
        result_bytes = self.apply_annotations(img_bytes, annotations)
        return np.array(Image.open(io.BytesIO(result_bytes)))

    def _array_to_png_bytes(self, array: np.ndarray) -> bytes:
        if array.ndim == 2:
            img = Image.fromarray(array, mode='L')
        elif array.ndim == 3 and array.shape[2] == 1:
            img = Image.fromarray(array[:, :, 0], mode='L')
        else:
            img = Image.fromarray(array.astype(np.uint8))
        buf = io.BytesIO()
        img.save(buf, format='PNG')
        return buf.getvalue()


annotation_service = AnnotationService()
