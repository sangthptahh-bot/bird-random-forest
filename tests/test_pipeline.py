"""Unit tests cho pipeline trích xuất đặc trưng và tiền xử lý ảnh CUB-200-2011."""

from __future__ import annotations

import numpy as np

from src.dataset import crop_with_bbox, format_species_name
from src.deep_features import compute_class_centroids, evaluate_ood_status, l2_normalize
from src.features import extract_features_from_rgb, get_feature_metadata, visualize_image_features


def test_format_species_name() -> None:
    assert format_species_name("001.Black_footed_Albatross") == "Black footed Albatross"
    assert format_species_name("200.Common_Yellowthroat") == "Common Yellowthroat"


def test_crop_with_bbox_valid_and_bounds() -> None:
    img = np.zeros((200, 300, 3), dtype=np.uint8)
    cropped = crop_with_bbox(img, (50, 40, 100, 80), padding_ratio=0.05)
    assert cropped.ndim == 3
    assert cropped.shape[2] == 3
    assert cropped.shape[0] > 80
    assert cropped.shape[1] > 100


def test_extract_features_shape_and_finite() -> None:
    rng = np.random.default_rng(42)
    img = rng.integers(0, 256, size=(160, 180, 3), dtype=np.uint8)
    vec = extract_features_from_rgb(img)
    names, groups = get_feature_metadata()

    assert vec.ndim == 1
    assert len(vec) == 552
    assert len(names) == len(vec)
    assert len(groups) == len(vec)
    assert np.all(np.isfinite(vec))


def test_visualize_image_features() -> None:
    rng = np.random.default_rng(7)
    img = rng.integers(0, 256, size=(128, 128, 3), dtype=np.uint8)
    vis = visualize_image_features(img)
    assert vis["resized_rgb"].shape == (128, 128, 3)
    assert vis["hog_image"].shape == (128, 128)
    assert vis["lbp_image"].shape == (128, 128)
    assert len(vis["h_hist"]) == 16


def test_ood_detector_flags_macaw_and_accepts_in_distribution() -> None:
    rng = np.random.default_rng(123)
    X_train = rng.normal(size=(20, 16)).astype(np.float32)
    y_train = np.array([i % 4 for i in range(20)], dtype=np.int32)
    centroids = compute_class_centroids(X_train, y_train, num_classes=4)
    assert centroids.shape == (4, 16)

    # Ảnh con vẹt (Macaw - ImageNet ID 88) phải bị gắn cờ OOD
    emb = l2_normalize(centroids[0:1])[0]
    proba = np.array([0.08, 0.05, 0.02, 0.85], dtype=np.float32)
    macaw_sem = {
        "imagenet_id": 88,
        "imagenet_label": "macaw",
        "imagenet_prob": 0.92,
        "imagenet_is_bird": True,
        "imagenet_bird_prob_sum": 0.96,
        "non_cub_bird_vn": "Vẹt đuôi dài Nam Mỹ (Macaw)",
    }
    res_ood = evaluate_ood_status(emb, proba, macaw_sem, centroids, sim_threshold=0.55, prob_threshold=0.10)
    assert res_ood["is_ood"] is True
    assert res_ood["severity"] == "ood"

    # Ảnh hợp lệ gần tâm lớp và không phải non-CUB bird phải trả về ok
    cub_sem = {
        "imagenet_id": 14,
        "imagenet_label": "indigo bunting",
        "imagenet_prob": 0.88,
        "imagenet_is_bird": True,
        "imagenet_bird_prob_sum": 0.95,
        "non_cub_bird_vn": None,
    }
    res_ok = evaluate_ood_status(emb, proba, cub_sem, centroids, sim_threshold=0.55, prob_threshold=0.10)
    assert res_ok["is_ood"] is False
    assert res_ok["severity"] == "ok"
