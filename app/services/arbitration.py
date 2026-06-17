import io
import logging
import uuid
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from datetime import datetime, timezone
import numpy as np

from app.models.schemas import (
    AnnotationItem,
    AnnotationPoint,
    AnnotationVersion,
    ArbitrationResult
)

logger = logging.getLogger(__name__)


@dataclass
class TrainingSample:
    user_id: str
    user_role: str
    historical_consistency: float
    annotation_area: float
    label: str
    version_number: int


class AnnotationArbitrator:
    def __init__(self):
        self._training_samples: List[TrainingSample] = []
        self._user_weights: Dict[str, float] = {}
        self._model_trained = False
        self._lr_weights: Optional[np.ndarray] = None
        self._lr_bias: float = 0.0

    def add_training_sample(
        self,
        user_id: str,
        user_role: str,
        historical_consistency: float,
        annotation_area: float,
        label: str,
        version_number: int
    ):
        sample = TrainingSample(
            user_id=user_id,
            user_role=user_role,
            historical_consistency=historical_consistency,
            annotation_area=annotation_area,
            label=label,
            version_number=version_number
        )
        self._training_samples.append(sample)
        self._user_weights[user_id] = historical_consistency

    def _train_logistic_regression(self, max_iter: int = 1000, lr: float = 0.1):
        if len(self._training_samples) < 2:
            logger.info("Not enough training samples for LR, using rule-based fallback")
            return False

        X_list = []
        y_list = []

        for s in self._training_samples:
            role_score = 1.0 if s.user_role == "senior" else (0.7 if s.user_role == "attending" else 0.5)
            X_list.append([
                s.historical_consistency,
                role_score,
                min(s.version_number / 10.0, 1.0),
                1.0 if s.label in ("Tumor", "Lesion", "Nodule") else 0.5
            ])
            y_list.append(1.0 if s.historical_consistency >= 0.7 else 0.0)

        X = np.array(X_list, dtype=np.float64)
        y = np.array(y_list, dtype=np.float64)

        n_samples, n_features = X.shape
        self._lr_weights = np.zeros(n_features, dtype=np.float64)
        self._lr_bias = 0.0

        for epoch in range(max_iter):
            z = X @ self._lr_weights + self._lr_bias
            pred = 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))
            error = pred - y

            dw = (X.T @ error) / n_samples
            db = error.mean()

            self._lr_weights -= lr * dw
            self._lr_bias -= lr * db

            loss = -(y * np.log(pred + 1e-10) + (1 - y) * np.log(1 - pred + 1e-10)).mean()
            if epoch % 200 == 0:
                logger.debug(f"LR training epoch {epoch}, loss={loss:.6f}")

        self._model_trained = True
        logger.info(
            f"Logistic regression trained: samples={n_samples}, "
            f"weights={self._lr_weights.tolist()}, bias={self._lr_bias:.4f}"
        )
        return True

    def _predict_user_reliability(
        self,
        user_id: str,
        user_role: str,
        historical_consistency: float,
        version_number: int
    ) -> float:
        if self._model_trained and self._lr_weights is not None:
            role_score = 1.0 if user_role == "senior" else (0.7 if user_role == "attending" else 0.5)
            X = np.array([
                historical_consistency,
                role_score,
                min(version_number / 10.0, 1.0),
                0.75
            ], dtype=np.float64)
            z = X @ self._lr_weights + self._lr_bias
            return float(1.0 / (1.0 + np.exp(-z)))
        else:
            role_weight = 1.0 if user_role == "senior" else (0.7 if user_role == "attending" else 0.5)
            base_consistency = self._user_weights.get(user_id, historical_consistency)
            return (base_consistency * 0.6 + role_weight * 0.4)

    def _annotations_to_mask(
        self,
        annotations: List[AnnotationItem],
        img_w: int = 1024,
        img_h: int = 1024
    ) -> np.ndarray:
        mask = np.zeros((img_h, img_w), dtype=np.float32)
        try:
            import cv2
            for ann in annotations:
                points = np.array([[p.x, p.y] for p in ann.points], dtype=np.int32)
                if len(points) < 3:
                    continue
                points = points.reshape((-1, 1, 2))
                cv2.fillPoly(mask, [points], 1.0)
        except ImportError:
            from PIL import Image, ImageDraw
            img = Image.new('F', (img_w, img_h), 0.0)
            draw = ImageDraw.Draw(img)
            for ann in annotations:
                pts = [(p.x, p.y) for p in ann.points]
                if len(pts) >= 3:
                    draw.polygon(pts, fill=1.0)
            mask[:] = np.array(img)
        return mask

    def _mask_to_annotation(
        self,
        binary_mask: np.ndarray,
        label: str = "Arbitrated"
    ) -> Optional[AnnotationItem]:
        try:
            import cv2
            contours, _ = cv2.findContours(
                binary_mask.astype(np.uint8),
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE
            )
            if not contours:
                return None
            largest = max(contours, key=cv2.contourArea)
            if len(largest) < 3:
                return None
            epsilon = 0.005 * cv2.arcLength(largest, True)
            approx = cv2.approxPolyDP(largest, epsilon, True)
            points = [AnnotationPoint(x=float(p[0][0]), y=float(p[0][1])) for p in approx]
        except ImportError:
            ys, xs = np.where(binary_mask > 0.5)
            if len(xs) < 5:
                return None
            cx, cy = xs.mean(), ys.mean()
            r = max(np.std(xs), np.std(ys))
            if r < 3:
                r = 5
            angles = np.linspace(0, 2 * np.pi, 12, endpoint=False)
            points = [
                AnnotationPoint(x=float(cx + r * np.cos(a)), y=float(cy + r * np.sin(a)))
                for a in angles
            ]

        return AnnotationItem(
            id=f"arb_{uuid.uuid4().hex[:8]}",
            label=label,
            points=points,
            color="#FF8800",
            arrow=False
        )

    def arbitrate(
        self,
        versions: List[AnnotationVersion],
        method: str = "logistic_regression",
        iou_threshold: float = 0.5,
        img_w: int = 1024,
        img_h: int = 1024
    ) -> ArbitrationResult:
        n = len(versions)
        if n < 2:
            raise ValueError("At least 2 versions are required for arbitration")

        logger.info(f"Starting arbitration: {n} versions, method={method}")

        if not self._model_trained:
            self._train_logistic_regression()

        user_reliability = {}
        for v in versions:
            if v.user.user_id not in self._user_weights:
                self._user_weights[v.user.user_id] = 0.6
            score = self._predict_user_reliability(
                v.user.user_id,
                v.user.role,
                self._user_weights.get(v.user.user_id, 0.6),
                v.version_number
            )
            user_reliability[v.user.user_id] = score
            self._user_weights[v.user.user_id] = 0.9 * self._user_weights.get(v.user.user_id, 0.6) + 0.1 * score

        label_masks: Dict[str, np.ndarray] = {}
        label_weights: Dict[str, List[float]] = {}

        for v in versions:
            weight = user_reliability.get(v.user.user_id, 0.5)
            for ann in v.annotations:
                if ann.label not in label_masks:
                    label_masks[ann.label] = np.zeros((img_h, img_w), dtype=np.float32)
                    label_weights[ann.label] = []
                label_masks[ann.label] += self._annotations_to_mask([ann], img_w, img_h) * weight
                label_weights[ann.label].append(weight)

        recommended = []
        confidence_scores: Dict[str, float] = {}

        for label, weighted_mask in label_masks.items():
            total_weight = sum(label_weights[label])
            if total_weight <= 0:
                continue
            normalized = weighted_mask / total_weight
            avg_weight_per_pixel = normalized.mean()
            threshold = max(0.3, 1.0 / max(n, 2))
            binary = (normalized >= threshold).astype(np.uint8)

            if binary.sum() < 10:
                continue

            ann = self._mask_to_annotation(binary, label)
            if ann:
                recommended.append(ann)
                confidence = float(min(1.0, avg_weight_per_pixel * n * 0.7 + 0.3))
                confidence_scores[ann.id] = round(confidence, 4)

        if not recommended:
            consensus_level = "no_consensus"
        else:
            avg_conf = np.mean(list(confidence_scores.values())) if confidence_scores else 0.0
            if avg_conf >= 0.8:
                consensus_level = "high"
            elif avg_conf >= 0.6:
                consensus_level = "moderate"
            else:
                consensus_level = "low"

        model_info = {
            "method": method,
            "model_trained": self._model_trained,
            "num_training_samples": len(self._training_samples),
            "user_reliability_scores": {k: round(v, 4) for k, v in user_reliability.items()},
            "num_versions_input": n,
            "iou_threshold": iou_threshold,
            "lr_weights": self._lr_weights.tolist() if self._lr_weights is not None else None,
            "lr_bias": round(self._lr_bias, 4) if self._model_trained else None
        }

        result = ArbitrationResult(
            image_id=versions[0].image_id,
            frame_index=versions[0].frame_index,
            input_versions=[v.version_id for v in versions],
            method=method,
            recommended_annotations=recommended,
            confidence_scores=confidence_scores,
            model_info=model_info,
            consensus_level=consensus_level
        )

        logger.info(
            f"Arbitration complete: {len(recommended)} recommended annotations, "
            f"consensus_level={consensus_level}, "
            f"avg_confidence={np.mean(list(confidence_scores.values())) if confidence_scores else 0.0:.4f}"
        )

        return result


annotation_arbitrator = AnnotationArbitrator()
