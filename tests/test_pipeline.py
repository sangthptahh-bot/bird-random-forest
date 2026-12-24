"""Unit tests cho pipeline trích xuất đặc trưng và tiền xử lý ảnh CUB-200-2011."""

from __future__ import annotations

import numpy as np

from src.dataset import crop_with_bbox, format_species_name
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
