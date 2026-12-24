"""Unit tests cho pipeline trích xuất đặc trưng cổ điển, tiền xử lý ảnh và bộ phát hiện OOD."""

from __future__ import annotations

import numpy as np

from src.dataset import crop_with_bbox, format_species_name
from src.features import extract_features_from_rgb, get_feature_metadata, visualize_image_features
from src.ood_detector import ClassicalOODDetector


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


def test_classical_ood_detector_flags_outlier_and_accepts_inlier() -> None:
    rng = np.random.default_rng(42)
    X_train = rng.normal(loc=0.0, scale=1.0, size=(200, 16)).astype(np.float32)
    X_val = rng.normal(loc=0.0, scale=1.0, size=(100, 16)).astype(np.float32)

    val_proba = np.full((100, 10), 0.05, dtype=np.float32)
    val_proba[:, 0] = 0.55

    detector = ClassicalOODDetector(n_neighbors=5).fit(X_train)
    detector.calibrate(X_val, val_proba)

    # Điểm ngoại lai cách rất xa phân bố huấn luyện -> phải bị gắn cờ OOD
    outlier = np.full(16, 15.0, dtype=np.float32)
    flat_proba = np.full(10, 0.10, dtype=np.float32)
    res_ood = detector.evaluate_sample(outlier, flat_proba)
    assert res_ood["is_ood"] is True
    assert res_ood["severity"] == "ood"

    # Điểm nằm ngay trong phân bố huấn luyện với xác suất tự tin -> ok
    inlier = X_train[0]
    confident_proba = np.array([0.70] + [0.30 / 9] * 9, dtype=np.float32)
    res_ok = detector.evaluate_sample(inlier, confident_proba)
    assert res_ok["is_ood"] is False
    assert res_ok["severity"] == "ok"
