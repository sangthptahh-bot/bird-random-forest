"""Trích xuất đặc trưng sâu (ConvNeXt-Tiny Pretrained) và kiểm tra ảnh ngoài tập dữ liệu (OOD).

Module này sử dụng mạng ConvNeXt-Tiny huấn luyện sẵn trên ImageNet-1K chỉ đóng vai trò
bộ trích xuất đặc trưng (Feature Extractor — 768 chiều), kết hợp với kiểm tra ngữ nghĩa
ImageNet-1K và độ tương đồng Cosine tới 200 tâm lớp CUB-200-2011 để phát hiện ảnh
không thuộc 200 loài chim (ví dụ: vẹt Macaw, gà, công, động vật khác, vật thể...).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from PIL import Image
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

# Các nhóm lớp chim trong ImageNet-1K (0..999)
IMAGENET_BIRD_IDS: set[int] = (
    set(range(7, 25))
    | set(range(80, 101))
    | set(range(127, 147))
)

# Các loài chim có trong ImageNet-1K nhưng CHẮC CHẮN KHÔNG có trong CUB-200-2011
NON_CUB_BIRD_MAP: dict[int, str] = {
    7: "Gà trống (Cock)",
    8: "Gà mái (Hen)",
    9: "Đà điểu (Ostrich)",
    21: "Diều hâu (Kite)",
    22: "Đại bàng đầu trắng (Bald Eagle)",
    23: "Kền kền (Vulture)",
    24: "Cú xám lớn (Great Grey Owl)",
    80: "Gà gô đen (Black Grouse)",
    81: "Gà gô trắng (Ptarmigan)",
    82: "Gà gô cổ xù (Ruffed Grouse)",
    83: "Gà đồng cỏ (Prairie Chicken)",
    84: "Chim công (Peacock)",
    85: "Chim cút (Quail)",
    86: "Gà gô (Partridge)",
    87: "Vẹt xám châu Phi (African Grey Parrot)",
    88: "Vẹt đuôi dài Nam Mỹ (Macaw)",
    89: "Vẹt mào trắng (Sulphur-crested Cockatoo)",
    90: "Vẹt cầu vồng (Lorikeet)",
    91: "Chim bìm bịp (Coucal)",
    92: "Chim trảu (Bee Eater)",
    93: "Chim hồng hoàng / mỏ sừng (Hornbill)",
    96: "Chim mỏ lớn (Toucan)",
    97: "Vịt trời (Drake)",
    99: "Ngỗng (Goose)",
    100: "Thiên nga đen (Black Swan)",
    127: "Cò trắng (White Stork)",
    128: "Cò đen (Black Stork)",
    129: "Cò thìa (Spoonbill)",
    130: "Hồng hạc (Flamingo)",
    131: "Diệc xanh nhỏ (Little Blue Heron)",
    132: "Cò trắng lớn (American Egret)",
    133: "Vạc rạ (Bittern)",
    134: "Sếu (Crane)",
    138: "Ô tác (Bustard)",
    145: "Chim cánh cụt hoàng đế (King Penguin)",
}


class ConvNeXtFeatureExtractor:
    """Bộ trích xuất vector 768 chiều từ ConvNeXt-Tiny kèm đầu ra phân loại ImageNet-1K."""

    def __init__(self, device: str | None = None) -> None:
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.weights = ConvNeXt_Tiny_Weights.IMAGENET1K_V1
        self.categories: list[str] = list(self.weights.meta["categories"])
        self.preprocess = self.weights.transforms()

        model = convnext_tiny(weights=self.weights)
        model.eval()
        model.to(self.device)
        self.model = model

    @torch.inference_mode()
    def extract_batch_embeddings(self, pil_images: list[Image.Image]) -> np.ndarray:
        """Trích xuất ma trận đặc trưng (N, 768) cho một batch ảnh PIL."""
        tensors = torch.stack([self.preprocess(img.convert("RGB")) for img in pil_images]).to(
            self.device
        )
        # Forward qua backbone -> avgpool -> LayerNorm -> Flatten (trước lớp Linear 1000)
        x = self.model.features(tensors)
        x = self.model.avgpool(x)
        x = self.model.classifier[0](x)  # LayerNorm2d
        x = self.model.classifier[1](x)  # Flatten -> (N, 768)
        return x.cpu().numpy().astype(np.float32)

    @torch.inference_mode()
    def extract_single_with_semantic(self, image_rgb: np.ndarray) -> dict[str, Any]:
        """Trích xuất embedding 768 chiều + dự đoán sơ bộ ImageNet-1K để phát hiện ảnh OOD."""
        pil_img = Image.fromarray(image_rgb).convert("RGB")
        tensor = self.preprocess(pil_img).unsqueeze(0).to(self.device)

        x = self.model.features(tensor)
        x = self.model.avgpool(x)
        x = self.model.classifier[0](x)
        emb = self.model.classifier[1](x)  # (1, 768)
        logits = self.model.classifier[2](emb)  # (1, 1000)
        probs = torch.softmax(logits, dim=1)[0]

        top_prob, top_idx = torch.max(probs, dim=0)
        top_id = int(top_idx.item())
        top_p = float(top_prob.item())
        top_label = self.categories[top_id]

        # Tính tổng xác suất rơi vào nhóm chim ImageNet
        bird_prob_sum = float(probs[list(IMAGENET_BIRD_IDS)].sum().item())

        return {
            "embedding": emb[0].cpu().numpy().astype(np.float32),
            "imagenet_id": top_id,
            "imagenet_label": top_label,
            "imagenet_prob": top_p,
            "imagenet_is_bird": top_id in IMAGENET_BIRD_IDS,
            "imagenet_bird_prob_sum": bird_prob_sum,
            "non_cub_bird_vn": NON_CUB_BIRD_MAP.get(top_id),
        }


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Chuẩn hóa L2 theo từng hàng để tính khoảng cách Cosine."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return (vectors / norms).astype(np.float32)


def compute_class_centroids(X_train: np.ndarray, y_train: np.ndarray, num_classes: int = 200) -> np.ndarray:
    """Tính 200 vector tâm lớp (L2-normalized) trong không gian đặc trưng sâu."""
    X_norm = l2_normalize(X_train)
    centroids = np.zeros((num_classes, X_norm.shape[1]), dtype=np.float32)
    for cls_id in range(num_classes):
        mask = y_train == cls_id
        if mask.any():
            c = X_norm[mask].mean(axis=0)
            norm = float(np.linalg.norm(c))
            centroids[cls_id] = c / norm if norm > 1e-12 else c
    return centroids


def evaluate_ood_status(
    embedding: np.ndarray,
    rf_proba: np.ndarray,
    semantic_info: dict[str, Any],
    centroids: np.ndarray,
    sim_threshold: float,
    prob_threshold: float,
) -> dict[str, Any]:
    """Đánh giá xem ảnh đầu vào có nằm ngoài 200 loài chim CUB-200-2011 hay không (OOD)."""
    emb_norm = l2_normalize(embedding.reshape(1, -1))[0]
    sims = centroids @ emb_norm
    max_sim = float(np.max(sims))
    max_prob = float(np.max(rf_proba))

    # Entropy chuẩn hóa trong [0, 1]
    eps = 1e-12
    entropy = float(-np.sum(rf_proba * np.log(rf_proba + eps)) / np.log(len(rf_proba)))

    reasons: list[str] = []
    severity = "ok"  # "ok" | "warning" | "ood"

    # 1. Kiểm tra ngữ nghĩa: phát hiện loài chim chắc chắn KHÔNG thuộc CUB-200-2011 (vẹt, công, gà, cú...)
    # Chỉ gắn cờ OOD nếu xác suất ngữ nghĩa rất cao (>= 65%) hoặc vừa nghi ngờ (>= 30%) vừa có Cosine Similarity thấp
    non_cub_vn = semantic_info.get("non_cub_bird_vn")
    im_prob = float(semantic_info.get("imagenet_prob", 0.0))
    if non_cub_vn and (im_prob >= 0.65 or (im_prob >= 0.30 and max_sim < (sim_threshold + 0.08))):
        severity = "ood"
        reasons.append(
            f"Phát hiện loài ngoài tập CUB-200-2011: **{non_cub_vn}** "
            f"(độ tin cậy ngữ nghĩa {im_prob*100:.1f}%)."
        )

    # 2. Kiểm tra ngữ nghĩa: ảnh có thể KHÔNG phải chim (chó, mèo, người, xe...)
    if (
        not semantic_info.get("imagenet_is_bird", True)
        and semantic_info.get("imagenet_bird_prob_sum", 1.0) < 0.15
        and im_prob >= 0.35
        and max_sim < (sim_threshold + 0.10)
    ):
        severity = "ood"
        reasons.append(
            f"Ảnh đầu vào có vẻ **không phải chim** (nhận diện gần nhất: "
            f"`{semantic_info['imagenet_label']}`, xác suất chim chỉ {semantic_info['imagenet_bird_prob_sum']*100:.1f}%)."
        )

    # 3. Kiểm tra khoảng cách Cosine tới 200 tâm lớp CUB-200-2011
    if max_sim < sim_threshold:
        if severity != "ood":
            severity = "ood" if max_sim < (sim_threshold - 0.06) else "warning"
        reasons.append(
            f"Độ tương đồng Cosine cực đại với 200 loài CUB chỉ đạt **{max_sim:.3f}** "
            f"(thấp hơn ngưỡng an toàn `{sim_threshold:.3f}`)."
        )

    # 4. Kiểm tra độ tự tin của Random Forest
    if max_prob < prob_threshold:
        if severity == "ok":
            severity = "warning"
        reasons.append(
            f"Xác suất bầu chọn cao nhất của Random Forest khá thấp (**{max_prob*100:.1f}%** < ngưỡng `{prob_threshold*100:.1f}%`)."
        )

    return {
        "severity": severity,
        "is_ood": severity == "ood",
        "is_low_confidence": severity in ("ood", "warning"),
        "max_centroid_similarity": round(max_sim, 4),
        "sim_threshold": round(sim_threshold, 4),
        "rf_max_prob": round(max_prob, 4),
        "prob_threshold": round(prob_threshold, 4),
        "rf_entropy_norm": round(entropy, 4),
        "imagenet_label": semantic_info.get("imagenet_label", ""),
        "imagenet_prob": round(float(semantic_info.get("imagenet_prob", 0.0)), 4),
        "non_cub_bird_vn": non_cub_vn,
        "reasons": reasons,
    }
