import os
import random
import math
import logging
from typing import List, Tuple, Optional, Dict, Any

import cv2
import numpy as np

from app.config import settings


logger = logging.getLogger(__name__)

CONFIDENCE_THRESHOLD = 0.60


class DetectionResult:
    def __init__(
        self,
        regions: List[Tuple[int, int, int, int]],
        confidence: float,
        method: str,
        fallback_used: bool = False,
        warnings: List[str] = None
    ):
        self.regions = regions
        self.confidence = confidence
        self.method = method
        self.fallback_used = fallback_used
        self.warnings = warnings or []

    def to_dict(self) -> Dict[str, Any]:
        return {
            "regions": [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in self.regions],
            "confidence": float(self.confidence),
            "method": self.method,
            "fallback_used": self.fallback_used,
            "warnings": self.warnings
        }


class HeadDetectionService:
    def __init__(self):
        self._cascade = None
        self._init_cascade()

    def _init_cascade(self):
        cascade_path = settings.face_cascade_path
        if os.path.exists(cascade_path):
            self._cascade = cv2.CascadeClassifier(cascade_path)
        else:
            try:
                self._cascade = cv2.CascadeClassifier(
                    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
                )
            except Exception:
                self._cascade = None

    def is_available(self) -> bool:
        return True

    def _preprocess_image(self, image: np.ndarray) -> np.ndarray:
        if image.ndim == 3 and image.shape[2] == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        elif image.ndim == 2:
            gray = image
        else:
            gray = image[:, :, 0] if image.ndim == 3 else image

        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        return gray

    def _detect_haar(self, gray: np.ndarray) -> Tuple[List[Tuple[int, int, int, int]], float]:
        if self._cascade is None or self._cascade.empty():
            return [], 0.0

        faces = self._cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )

        if len(faces) == 0:
            return [], 0.0

        h, w = gray.shape[:2]
        total_area = h * w
        max_confidence = 0.0
        regions = []

        for (x, y, fw, fh) in faces:
            area = fw * fh
            area_ratio = area / total_area

            position_score = 1.0
            if y < h * 0.1:
                position_score = 0.8
            elif y > h * 0.4:
                position_score = 0.6

            size_score = 1.0
            if area_ratio < 0.01:
                size_score = 0.5
            elif area_ratio > 0.5:
                size_score = 0.7

            confidence = min(1.0, (area_ratio * 10 + position_score + size_score) / 3)
            max_confidence = max(max_confidence, confidence)
            regions.append((int(x), int(y), int(fw), int(fh)))

        return regions, max_confidence

    def _morphological_edge_detection(
        self,
        gray: np.ndarray
    ) -> Tuple[List[Tuple[int, int, int, int]], float]:
        h, w = gray.shape[:2]

        denoised = cv2.GaussianBlur(gray, (5, 5), 0)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        gradient = cv2.morphologyEx(denoised, cv2.MORPH_GRADIENT, kernel)

        _, binary = cv2.threshold(gradient, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, close_kernel)

        open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        cleaned = cv2.morphologyEx(closed, cv2.MORPH_OPEN, open_kernel)

        contours, _ = cv2.findContours(
            cleaned,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        if len(contours) == 0:
            return [], 0.0

        total_area = h * w
        valid_contours = []

        for contour in contours:
            area = cv2.contourArea(contour)
            if area < total_area * 0.01:
                continue
            if area > total_area * 0.9:
                continue

            valid_contours.append((contour, area))

        if len(valid_contours) == 0:
            return [], 0.0

        valid_contours.sort(key=lambda x: x[1], reverse=True)

        regions = []
        confidences = []

        for contour, area in valid_contours[:3]:
            x, y, cw, ch = cv2.boundingRect(contour)

            perimeter = cv2.arcLength(contour, True)
            circularity = 0
            if perimeter > 0:
                circularity = 4 * math.pi * area / (perimeter * perimeter)

            aspect_ratio = cw / ch if ch > 0 else 0
            aspect_score = 1.0 - abs(aspect_ratio - 0.8) / 0.8

            area_ratio = area / total_area
            area_score = 1.0
            if area_ratio < 0.05:
                area_score = area_ratio / 0.05
            elif area_ratio > 0.4:
                area_score = max(0, 1.0 - (area_ratio - 0.4) / 0.4)

            position_score = 1.0
            center_y = y + ch / 2
            if center_y < h * 0.15:
                position_score = 0.9
            elif center_y > h * 0.55:
                position_score = 0.4
            elif center_y < h * 0.45:
                position_score = 1.0

            hull = cv2.convexHull(contour)
            hull_area = cv2.contourArea(hull)
            convexity = area / hull_area if hull_area > 0 else 0

            confidence = (
                circularity * 0.25 +
                aspect_score * 0.25 +
                area_score * 0.25 +
                position_score * 0.15 +
                convexity * 0.10
            )

            confidence = max(0.0, min(1.0, confidence))

            if confidence >= 0.3:
                expand = 1.15
                new_w = int(cw * expand)
                new_h = int(ch * expand)
                new_x = max(0, x - (new_w - cw) // 2)
                new_y = max(0, y - (new_h - ch) // 2)
                new_w = min(new_w, w - new_x)
                new_h = min(new_h, h - new_y)

                regions.append((new_x, new_y, new_w, new_h))
                confidences.append(confidence)

        if len(regions) == 0:
            return [], 0.0

        max_confidence = max(confidences) if confidences else 0.0
        return regions, max_confidence

    def _get_fallback_mask(self, image_shape: Tuple[int, int]) -> Tuple[int, int, int, int]:
        h, w = image_shape[:2]
        mask_x = int(w * 0.05)
        mask_y = 0
        mask_w = int(w * 0.9)
        mask_h = int(h * 0.5)
        return (mask_x, mask_y, mask_w, mask_h)

    def detect_head_regions(self, image: np.ndarray) -> DetectionResult:
        gray = self._preprocess_image(image)
        h, w = gray.shape[:2]

        haar_regions, haar_conf = self._detect_haar(gray)
        morph_regions, morph_conf = self._morphological_edge_detection(gray)

        combined_regions = []
        seen = set()

        if haar_conf >= CONFIDENCE_THRESHOLD:
            for r in haar_regions:
                key = tuple(r)
                if key not in seen:
                    seen.add(key)
                    combined_regions.append(r)

        if morph_conf >= CONFIDENCE_THRESHOLD:
            for r in morph_regions:
                key = tuple(r)
                if key not in seen:
                    seen.add(key)
                    combined_regions.append(r)

        max_conf = max(haar_conf, morph_conf)
        warnings = []

        if max_conf >= CONFIDENCE_THRESHOLD:
            method = "hybrid" if (haar_conf >= CONFIDENCE_THRESHOLD and morph_conf >= CONFIDENCE_THRESHOLD) else \
                     ("haar" if haar_conf >= CONFIDENCE_THRESHOLD else "morphological")
            return DetectionResult(
                regions=combined_regions,
                confidence=max_conf,
                method=method,
                fallback_used=False,
                warnings=warnings
            )

        warnings.append(
            f"Low detection confidence: {max_conf:.2%} < {CONFIDENCE_THRESHOLD:.0%}. "
            f"Haar: {haar_conf:.2%}, Morphological: {morph_conf:.2%}. "
            "Using conservative global mask as fallback."
        )

        logger.warning(warnings[0])

        fallback_region = self._get_fallback_mask((h, w))
        return DetectionResult(
            regions=[fallback_region],
            confidence=max_conf,
            method="fallback",
            fallback_used=True,
            warnings=warnings
        )

    def _generate_random_mask(
        self,
        shape: Tuple[int, int],
        regions: List[Tuple[int, int, int, int]]
    ) -> np.ndarray:
        mask = np.zeros(shape[:2], dtype=np.uint8)

        for (x, y, w, h) in regions:
            mask_type = random.choice(["ellipse", "rect", "polygon"])
            center_x = x + w // 2
            center_y = y + h // 2

            expand_ratio = random.uniform(1.1, 1.4)
            expanded_w = int(w * expand_ratio)
            expanded_h = int(h * expand_ratio)

            if mask_type == "ellipse":
                angle = random.uniform(-25, 25)
                axes = (expanded_w // 2, expanded_h // 2)
                cv2.ellipse(
                    mask,
                    (center_x, center_y),
                    axes,
                    angle,
                    0,
                    360,
                    255,
                    -1
                )
            elif mask_type == "rect":
                pt1 = (center_x - expanded_w // 2, center_y - expanded_h // 2)
                pt2 = (center_x + expanded_w // 2, center_y + expanded_h // 2)
                cv2.rectangle(mask, pt1, pt2, 255, -1)
            else:
                num_points = random.randint(6, 12)
                points = []
                for i in range(num_points):
                    angle = (2 * math.pi * i) / num_points + random.uniform(-0.25, 0.25)
                    radius_x = (expanded_w // 2) * random.uniform(0.75, 1.25)
                    radius_y = (expanded_h // 2) * random.uniform(0.75, 1.25)
                    px = int(center_x + radius_x * math.cos(angle))
                    py = int(center_y + radius_y * math.sin(angle))
                    points.append([px, py])
                points = np.array(points, dtype=np.int32)
                cv2.fillPoly(mask, [points], 255)

        return mask

    def _apply_pixelation(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        result = image.copy()
        pixel_size = random.randint(15, 30)

        h, w = image.shape[:2]
        for y in range(0, h, pixel_size):
            for x in range(0, w, pixel_size):
                y_end = min(y + pixel_size, h)
                x_end = min(x + pixel_size, w)

                roi_mask = mask[y:y_end, x:x_end]
                if np.any(roi_mask > 0):
                    if image.ndim == 3:
                        avg_color = image[y:y_end, x:x_end][roi_mask > 0].mean(axis=0)
                        result[y:y_end, x:x_end][roi_mask > 0] = avg_color
                    else:
                        avg_color = image[y:y_end, x:x_end][roi_mask > 0].mean()
                        result[y:y_end, x:x_end][roi_mask > 0] = avg_color

        return result

    def _apply_strong_blur(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        result = image.copy()
        ksize = random.choice([31, 41, 51, 61])
        blurred = cv2.GaussianBlur(image, (ksize, ksize), 0)
        result[mask > 0] = blurred[mask > 0]
        return result

    def _apply_noise(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        result = image.copy()
        noise = np.random.normal(0, 25, image.shape[:2]).astype(np.float32)
        if image.ndim == 3:
            noise = np.stack([noise] * 3, axis=-1)

        noisy = image.astype(np.float32) + noise
        noisy = np.clip(noisy, 0, 255).astype(np.uint8)
        result[mask > 0] = noisy[mask > 0]
        return result

    def deidentify_frame(
        self,
        image: np.ndarray
    ) -> Tuple[np.ndarray, DetectionResult]:
        detection = self.detect_head_regions(image)

        if not detection.regions:
            return image, detection

        mask = self._generate_random_mask(image.shape, detection.regions)

        result = self._apply_strong_blur(image, mask)
        result = self._apply_pixelation(result, mask)
        result = self._apply_noise(result, mask)

        return result, detection

    def deidentify_frame_simple(
        self,
        image: np.ndarray
    ) -> Tuple[np.ndarray, List[Tuple[int, int, int, int]]]:
        result, detection = self.deidentify_frame(image)
        return result, detection.regions


head_detection_service = HeadDetectionService()
face_detection_service = head_detection_service
