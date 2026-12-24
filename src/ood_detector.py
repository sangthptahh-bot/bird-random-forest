"""Bộ phát hiện ảnh ngoài 200 loài chim CUB-200-2011 (OOD) thuần Khai phá dữ liệu cổ điển.

Hoàn toàn KHÔNG sử dụng Deep Learning. Kết hợp 3 kỹ thuật phát hiện bất thường kinh điển
trong Khai phá dữ liệu trên không gian 552 đặc trưng cổ điển (HSV/Lab + HOG + LBP + Hu):
1. Distance-based Outlier Detection: Khoảng cách Cosine trung bình tới k=5 láng giềng gần nhất
   trong không gian đặc trưng chuẩn hóa (StandardScaler + 5-NN Cosine Distance).
2. Statistical Outlier Detection: Khoảng cách Mahalanobis hiệu chỉnh hiệp phương sai (Ledoit-Wolf)
   nhằm phát hiện ảnh có phân bố màu/kết cấu dị thường (ảnh nền trơn, tài liệu, đồ vật không phải chim).
3. Predictive Uncertainty (Random Forest): Độ tin cậy bầu chọn cực đại (max_prob) và
   Shannon Entropy chuẩn hóa trên 200 lớp.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


class ClassicalOODDetector:
    """Bộ phát hiện mẫu ngoài phân bố (Out-of-Distribution) thuần scikit-learn."""

    def __init__(self, n_neighbors: int = 5) -> None:
        self.n_neighbors = n_neighbors
        self.scaler = StandardScaler()
        self.nn = NearestNeighbors(n_neighbors=n_neighbors, metric="cosine", n_jobs=-1)
        self.mahal = LedoitWolf()

        # Các ngưỡng được hiệu chuẩn từ tập kiểm thử 20% CUB-200-2011
        self.cos_dist_warn: float = 0.59
        self.cos_dist_ood: float = 0.615
        self.mahal_ood: float = 34.0
        self.prob_warn: float = 0.04
        self.entropy_warn: float = 0.90
        self.calibration_stats: dict[str, float] = {}

    def fit(self, X_train: np.ndarray) -> "ClassicalOODDetector":
        """Huấn luyện scaler, 5-NN Cosine và ước lượng hiệp phương sai Ledoit-Wolf trên tập Train."""
        X_scaled = self.scaler.fit_transform(X_train).astype(np.float32)
        self.nn.fit(X_scaled)
        self.mahal.fit(X_scaled)
        return self

    def _compute_distances(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        X_scaled = self.scaler.transform(X).astype(np.float32)
        dists, _ = self.nn.kneighbors(X_scaled)
        mean_cos_dist = dists.mean(axis=1).astype(np.float32)
        mahal_dist = np.sqrt(np.maximum(self.mahal.mahalanobis(X_scaled), 0.0)).astype(np.float32)
        return mean_cos_dist, mahal_dist

    @staticmethod
    def _normalized_entropy(proba: np.ndarray) -> np.ndarray:
        eps = 1e-12
        n_classes = proba.shape[-1]
        ent = -np.sum(proba * np.log(proba + eps), axis=-1) / np.log(n_classes)
        return ent.astype(np.float32)

    def calibrate(self, X_val: np.ndarray, rf_val_proba: np.ndarray) -> dict[str, float]:
        """Hiệu chuẩn các ngưỡng cảnh báo dựa trên phân vị của tập kiểm thử CUB-200-2011."""
        cos_dists, mahal_dists = self._compute_distances(X_val)
        max_probs = np.max(rf_val_proba, axis=1)
        entropies = self._normalized_entropy(rf_val_proba)

        # Phân vị chuẩn từ ảnh chim thật thuộc CUB-200-2011:
        # - Cảnh báo (warning): vượt phân vị 95% của tập CUB
        # - Ngoài 200 loài (ood): vượt phân vị 98% của tập CUB
        self.cos_dist_warn = float(np.percentile(cos_dists, 95))
        self.cos_dist_ood = float(np.percentile(cos_dists, 98))
        self.mahal_ood = float(np.percentile(mahal_dists, 98))
        self.prob_warn = float(np.percentile(max_probs, 10))
        self.entropy_warn = float(np.percentile(entropies, 90))

        self.calibration_stats = {
            "cos_dist_median": round(float(np.median(cos_dists)), 4),
            "cos_dist_p95": round(self.cos_dist_warn, 4),
            "cos_dist_p98": round(self.cos_dist_ood, 4),
            "mahal_median": round(float(np.median(mahal_dists)), 2),
            "mahal_p98": round(self.mahal_ood, 2),
            "prob_p10": round(self.prob_warn, 4),
            "entropy_p90": round(self.entropy_warn, 4),
        }
        return self.calibration_stats

    def evaluate_sample(self, feature_vec: np.ndarray, rf_proba: np.ndarray) -> dict[str, Any]:
        """Đánh giá một ảnh đầu vào xem có thuộc 200 loài chim CUB-200-2011 hay không."""
        x = feature_vec.reshape(1, -1)
        cos_dists, mahal_dists = self._compute_distances(x)
        cos_dist = float(cos_dists[0])
        mahal_dist = float(mahal_dists[0])
        max_prob = float(np.max(rf_proba))
        entropy = float(self._normalized_entropy(rf_proba.reshape(1, -1))[0])

        reasons: list[str] = []
        severity = "ok"  # "ok" | "warning" | "ood"

        # 1. Kiểm tra khoảng cách Cosine tới 5 láng giềng gần nhất trong 9.430 ảnh CUB
        if cos_dist >= self.cos_dist_ood:
            severity = "ood"
            reasons.append(
                f"Khoảng cách Cosine 5-NN tới dữ liệu CUB-200-2011 rất cao (**{cos_dist:.3f}** ≥ ngưỡng OOD `{self.cos_dist_ood:.3f}` — vượt quá 98% ảnh chim trong bộ dữ liệu)."
            )
        elif cos_dist >= self.cos_dist_warn:
            severity = "warning"
            reasons.append(
                f"Khoảng cách Cosine 5-NN tới tập CUB khá cao (**{cos_dist:.3f}** ≥ ngưỡng cảnh báo `{self.cos_dist_warn:.3f}`)."
            )

        # 2. Kiểm tra khoảng cách thống kê Mahalanobis
        if mahal_dist >= self.mahal_ood:
            severity = "ood"
            reasons.append(
                f"Khoảng cách thống kê Mahalanobis bất thường (**{mahal_dist:.2f}** ≥ ngưỡng `{self.mahal_ood:.2f}` — cấu trúc màu sắc/kết cấu lệch xa đặc trưng chim CUB)."
            )

        # 3. Kiểm tra độ bất định của Random Forest (max_prob thấp & entropy cao)
        if max_prob <= self.prob_warn and entropy >= self.entropy_warn:
            if severity == "warning":
                severity = "ood"
            elif severity == "ok":
                severity = "warning"
            reasons.append(
                f"Các cây quyết định trong Random Forest bị phân tán phiếu bầu (xác suất cao nhất chỉ **{max_prob*100:.1f}%**, entropy `{entropy:.3f}`)."
            )
        elif max_prob <= self.prob_warn:
            if severity == "ok":
                severity = "warning"
            reasons.append(
                f"Xác suất bầu chọn cao nhất của Random Forest khá thấp (**{max_prob*100:.1f}%** ≤ ngưỡng `{self.prob_warn*100:.1f}%`)."
            )

        return {
            "severity": severity,
            "is_ood": severity == "ood",
            "is_low_confidence": severity in ("ood", "warning"),
            "knn_cosine_distance": round(cos_dist, 4),
            "cos_dist_warn": round(self.cos_dist_warn, 4),
            "cos_dist_ood": round(self.cos_dist_ood, 4),
            "mahalanobis_distance": round(mahal_dist, 2),
            "mahal_ood": round(self.mahal_ood, 2),
            "rf_max_prob": round(max_prob, 4),
            "prob_warn": round(self.prob_warn, 4),
            "rf_entropy_norm": round(entropy, 4),
            "reasons": reasons,
        }
