import os
import random
import math
from typing import List, Tuple, Optional

import cv2
import numpy as np

from app.config import settings


class FaceDetectionService:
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
        return self._cascade is not None and not self._cascade.empty()

    def detect_faces(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        if not self.is_available():
            return []

        if image.ndim == 3 and image.shape[2] == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        elif image.ndim == 2:
            gray = image
        else:
            gray = image[:, :, 0] if image.ndim == 3 else image

        faces = self._cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )

        return [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in faces]

    def _generate_random_mask(
        self,
        shape: Tuple[int, int],
        faces: List[Tuple[int, int, int, int]]
    ) -> np.ndarray:
        mask = np.zeros(shape[:2], dtype=np.uint8)

        for (x, y, w, h) in faces:
            mask_type = random.choice(["ellipse", "rect", "polygon"])
            center_x = x + w // 2
            center_y = y + h // 2

            expand_ratio = random.uniform(1.1, 1.5)
            expanded_w = int(w * expand_ratio)
            expanded_h = int(h * expand_ratio)

            if mask_type == "ellipse":
                angle = random.uniform(-30, 30)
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
                    angle = (2 * math.pi * i) / num_points + random.uniform(-0.3, 0.3)
                    radius_x = (expanded_w // 2) * random.uniform(0.7, 1.3)
                    radius_y = (expanded_h // 2) * random.uniform(0.7, 1.3)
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
    ) -> Tuple[np.ndarray, List[Tuple[int, int, int, int]]]:
        faces = self.detect_faces(image)

        if not faces:
            return image, []

        mask = self._generate_random_mask(image.shape, faces)

        result = self._apply_strong_blur(image, mask)
        result = self._apply_pixelation(result, mask)
        result = self._apply_noise(result, mask)

        return result, faces


face_detection_service = FaceDetectionService()
