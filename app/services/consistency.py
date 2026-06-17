import logging
from typing import List, Dict, Tuple, Optional
import numpy as np

from app.models.schemas import (
    AnnotationItem,
    AnnotationVersion,
    IoUResult,
    ConsistencyReport,
    MultiUserConsistency
)

logger = logging.getLogger(__name__)


class ConsistencyCalculator:
    def _annotation_to_mask(self, annotation: AnnotationItem, img_w: int = 1024, img_h: int = 1024) -> np.ndarray:
        mask = np.zeros((img_h, img_w), dtype=np.uint8)
        points = np.array([[p.x, p.y] for p in annotation.points], dtype=np.int32)
        if len(points) < 3:
            if len(points) == 2:
                x1, y1 = points[0]
                x2, y2 = points[1]
                mask[min(y1, y2):max(y1, y2) + 1, min(x1, x2):max(x1, x2) + 1] = 1
            elif len(points) == 1:
                x, y = points[0]
                r = 5
                y_min, y_max = max(0, y - r), min(img_h, y + r + 1)
                x_min, x_max = max(0, x - r), min(img_w, x + r + 1)
                mask[y_min:y_max, x_min:x_max] = 1
            return mask
        try:
            import cv2
            points = points.reshape((-1, 1, 2))
            cv2.fillPoly(mask, [points], 1)
        except ImportError:
            pts = [(p.x, p.y) for p in annotation.points]
            self._fill_polygon(mask, pts)
        return mask

    def _fill_polygon(self, mask: np.ndarray, pts: List[Tuple[int, int]]):
        from PIL import Image, ImageDraw
        h, w = mask.shape
        img = Image.new('L', (w, h), 0)
        draw = ImageDraw.Draw(img)
        draw.polygon(pts, fill=1)
        mask[:] = np.array(img)

    def compute_iou(
        self,
        ann_a: AnnotationItem,
        ann_b: AnnotationItem,
        img_w: int = 1024,
        img_h: int = 1024
    ) -> IoUResult:
        mask_a = self._annotation_to_mask(ann_a, img_w, img_h)
        mask_b = self._annotation_to_mask(ann_b, img_w, img_h)

        intersection = np.logical_and(mask_a, mask_b).sum()
        union = np.logical_or(mask_a, mask_b).sum()
        area_a = mask_a.sum()
        area_b = mask_b.sum()

        iou = float(intersection) / float(union) if union > 0 else 0.0

        return IoUResult(
            annotation_id_a=ann_a.id,
            annotation_id_b=ann_b.id,
            label_a=ann_a.label,
            label_b=ann_b.label,
            iou=round(iou, 4),
            intersection_area=float(intersection),
            union_area=float(union),
            area_a=float(area_a),
            area_b=float(area_b)
        )

    def _match_annotations(
        self,
        anns_a: List[AnnotationItem],
        anns_b: List[AnnotationItem],
        iou_threshold: float = 0.3,
        img_w: int = 1024,
        img_h: int = 1024
    ) -> Tuple[List[IoUResult], List[str], List[str]]:
        matched = []
        matched_a_ids = set()
        matched_b_ids = set()

        iou_matrix = []
        for i, a in enumerate(anns_a):
            row = []
            for j, b in enumerate(anns_b):
                row.append(self.compute_iou(a, b, img_w, img_h))
            iou_matrix.append(row)

        used_b = set()
        for i, a in enumerate(anns_a):
            best_j = -1
            best_iou = -1.0
            for j, b in enumerate(anns_b):
                if j in used_b:
                    continue
                if iou_matrix[i][j].iou > best_iou:
                    best_iou = iou_matrix[i][j].iou
                    best_j = j
            if best_iou >= iou_threshold and best_j >= 0:
                matched.append(iou_matrix[i][best_j])
                matched_a_ids.add(a.id)
                matched_b_ids.add(anns_b[best_j].id)
                used_b.add(best_j)

        unmatched_a = [a.id for a in anns_a if a.id not in matched_a_ids]
        unmatched_b = [b.id for b in anns_b if b.id not in matched_b_ids]

        return matched, unmatched_a, unmatched_b

    def compare_two_versions(
        self,
        version_a: AnnotationVersion,
        version_b: AnnotationVersion,
        iou_threshold: float = 0.3,
        img_w: int = 1024,
        img_h: int = 1024
    ) -> ConsistencyReport:
        matched, unmatched_a, unmatched_b = self._match_annotations(
            version_a.annotations,
            version_b.annotations,
            iou_threshold,
            img_w,
            img_h
        )

        if matched:
            mean_iou = float(np.mean([r.iou for r in matched]))
        else:
            mean_iou = 0.0

        if mean_iou >= 0.8:
            consistency = "excellent"
        elif mean_iou >= 0.6:
            consistency = "good"
        elif mean_iou >= 0.4:
            consistency = "moderate"
        else:
            consistency = "poor"

        logger.info(
            f"Consistency compare: {version_a.version_id} vs {version_b.version_id} "
            f"=> mean_iou={mean_iou:.4f}, matched={len(matched)}, "
            f"unmatched_a={len(unmatched_a)}, unmatched_b={len(unmatched_b)}, "
            f"consistency={consistency}"
        )

        return ConsistencyReport(
            image_id=version_a.image_id,
            frame_index=version_a.frame_index,
            version_a=version_a.version_id,
            version_b=version_b.version_id,
            user_a=version_a.user.user_id,
            user_b=version_b.user.user_id,
            mean_iou=round(mean_iou, 4),
            per_annotation_iou=matched,
            matched_pairs=len(matched),
            unmatched_in_a=unmatched_a,
            unmatched_in_b=unmatched_b,
            overall_consistency=consistency
        )

    def compute_multiuser_consistency(
        self,
        versions: List[AnnotationVersion],
        iou_threshold: float = 0.3,
        img_w: int = 1024,
        img_h: int = 1024
    ) -> MultiUserConsistency:
        n = len(versions)
        user_ids = [v.user.user_id for v in versions]

        pairwise_matrix = np.zeros((n, n))
        pairwise_reports = {}

        for i in range(n):
            for j in range(n):
                if i == j:
                    pairwise_matrix[i][j] = 1.0
                elif j > i:
                    report = self.compare_two_versions(
                        versions[i], versions[j], iou_threshold, img_w, img_h
                    )
                    pairwise_matrix[i][j] = report.mean_iou
                    pairwise_matrix[j][i] = report.mean_iou
                    pairwise_reports[(i, j)] = report

        upper_tri = pairwise_matrix[np.triu_indices(n, k=1)]
        pairwise_mean = float(np.mean(upper_tri)) if len(upper_tri) > 0 else 1.0

        per_user_stats = {}
        for i in range(n):
            others_iou = [pairwise_matrix[i][j] for j in range(n) if j != i]
            per_user_stats[user_ids[i]] = {
                "user_name": versions[i].user.user_name,
                "role": versions[i].user.role,
                "mean_iou_with_others": float(np.mean(others_iou)) if others_iou else 1.0,
                "num_annotations": len(versions[i].annotations),
                "version_id": versions[i].version_id
            }

        consensus_score = pairwise_mean

        logger.info(
            f"Multi-user consistency: n={n}, pairwise_mean_iou={pairwise_mean:.4f}, "
            f"consensus_score={consensus_score:.4f}"
        )

        return MultiUserConsistency(
            image_id=versions[0].image_id if versions else "",
            frame_index=versions[0].frame_index if versions else 0,
            num_annotators=n,
            pairwise_mean_iou=round(pairwise_mean, 4),
            consensus_score=round(consensus_score, 4),
            per_user_stats=per_user_stats,
            pairwise_matrix=pairwise_matrix.tolist(),
            user_order=user_ids
        )


consistency_calculator = ConsistencyCalculator()
