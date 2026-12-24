"""Trích xuất đặc trưng ảnh cổ điển cho bài toán phân lớp loài chim (CUB-200-2011).

Các nhóm đặc trưng được trích xuất (tổng cộng 552 chiều):
1. Color HSV Global (32): Biểu đồ màu HSV toàn ảnh (H:16, S:8, V:8).
2. Color Lab Global (9): Color moments (mean, std, skewness) trong không gian CIE-Lab.
3. Color HSV Grid 2x2 (64): Biểu đồ màu HSV trên lưới 2x2 (đầu/lưng/cánh/bụng).
4. Color Lab Grid 2x2 (24): Mean & Std màu CIE-Lab trên lưới 2x2.
5. Color HSV Center (24): Biểu đồ màu HSV vùng trung tâm 50% ảnh (thân chim).
6. Texture LBP (68): Local Binary Patterns đa tỷ lệ (R=1, R=2) + lưới 2x2.
7. Shape HOG (324): Histogram of Oriented Gradients (64x64, 9 hướng, cell 16x16).
8. Shape Hu Moments (7): 7 bất biến hình dạng Hu trên ảnh mức xám.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.stats import skew
from skimage.feature import hog, local_binary_pattern

from config import HOG_IMAGE_SIZE, IMAGE_SIZE


def _normalized_hist(channel: np.ndarray, bins: int, value_range: tuple[int, int]) -> np.ndarray:
    hist = cv2.calcHist([channel], [0], None, [bins], list(value_range)).flatten()
    total = float(hist.sum())
    if total > 0:
        hist /= total
    return hist.astype(np.float32)


def _hsv_marginal_hist(hsv_img: np.ndarray, h_bins: int, s_bins: int, v_bins: int) -> np.ndarray:
    h_hist = _normalized_hist(hsv_img[:, :, 0], h_bins, (0, 180))
    s_hist = _normalized_hist(hsv_img[:, :, 1], s_bins, (0, 256))
    v_hist = _normalized_hist(hsv_img[:, :, 2], v_bins, (0, 256))
    return np.concatenate([h_hist, s_hist, v_hist])


def _lab_moments(lab_img: np.ndarray, include_skew: bool = True) -> np.ndarray:
    feats: list[float] = []
    for ch in range(3):
        vals = lab_img[:, :, ch].astype(np.float32).ravel() / 255.0
        mean_v = float(np.mean(vals))
        std_v = float(np.std(vals))
        feats.extend([mean_v, std_v])
        if include_skew:
            sk = float(skew(vals)) if std_v > 1e-6 else 0.0
            feats.append(sk)
    return np.asarray(feats, dtype=np.float32)


def _lbp_hist(gray_img: np.ndarray, radius: int, n_points: int) -> np.ndarray:
    lbp = local_binary_pattern(gray_img, P=n_points, R=radius, method="uniform")
    n_bins = n_points + 2
    hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins))
    hist = hist.astype(np.float32)
    total = float(hist.sum())
    if total > 0:
        hist /= total
    return hist


def _hu_moments(gray_img: np.ndarray) -> np.ndarray:
    moments = cv2.moments(gray_img)
    hu = cv2.HuMoments(moments).flatten()
    # Biến đổi log để ổn định biên độ
    out = np.zeros(7, dtype=np.float32)
    for i, val in enumerate(hu):
        if val != 0:
            out[i] = float(-np.sign(val) * np.log10(abs(val) + 1e-12))
    return out


def extract_features_from_rgb(image_rgb: np.ndarray) -> np.ndarray:
    """Trích xuất vector 552 đặc trưng từ ảnh RGB (đã cắt vùng chim nếu có)."""
    resized = cv2.resize(image_rgb, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(resized, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(resized, cv2.COLOR_RGB2LAB)
    gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)

    h, w = resized.shape[:2]
    mh, mw = h // 2, w // 2

    # 1. Color HSV Global (32)
    f_hsv_global = _hsv_marginal_hist(hsv, 16, 8, 8)

    # 2. Color Lab Global moments (9)
    f_lab_global = _lab_moments(lab, include_skew=True)

    # 3 & 4. Spatial 2x2 Grid Color HSV (64) & Lab (24)
    grid_slices = [
        (slice(0, mh), slice(0, mw)),
        (slice(0, mh), slice(mw, w)),
        (slice(mh, h), slice(0, mw)),
        (slice(mh, h), slice(mw, w)),
    ]
    f_hsv_grid_parts = [_hsv_marginal_hist(hsv[rs, cs], 8, 4, 4) for rs, cs in grid_slices]
    f_lab_grid_parts = [_lab_moments(lab[rs, cs], include_skew=False) for rs, cs in grid_slices]
    f_hsv_grid = np.concatenate(f_hsv_grid_parts)
    f_lab_grid = np.concatenate(f_lab_grid_parts)

    # 5. Center 50% Region HSV (24)
    ch1, ch2 = h // 4, (3 * h) // 4
    cw1, cw2 = w // 4, (3 * w) // 4
    f_hsv_center = _hsv_marginal_hist(hsv[ch1:ch2, cw1:cw2], 12, 6, 6)

    # 6. Texture LBP: Global (R=1, P=8 -> 10), Global (R=2, P=16 -> 18), 2x2 Grid (R=1, P=8 -> 40)
    f_lbp_r1 = _lbp_hist(gray, radius=1, n_points=8)
    f_lbp_r2 = _lbp_hist(gray, radius=2, n_points=16)
    f_lbp_grid = np.concatenate([_lbp_hist(gray[rs, cs], radius=1, n_points=8) for rs, cs in grid_slices])
    f_lbp = np.concatenate([f_lbp_r1, f_lbp_r2, f_lbp_grid])

    # 7. Shape HOG trên ảnh xám 64x64 (324)
    gray_hog = cv2.resize(gray, HOG_IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    f_hog = hog(
        gray_hog,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    ).astype(np.float32)

    # 8. Shape Hu Moments (7)
    f_hu = _hu_moments(gray)

    feature_vector = np.concatenate(
        [
            f_hsv_global,
            f_lab_global,
            f_hsv_grid,
            f_lab_grid,
            f_hsv_center,
            f_lbp,
            f_hog,
            f_hu,
        ]
    ).astype(np.float32)

    return np.nan_to_num(feature_vector, nan=0.0, posinf=0.0, neginf=0.0)


def get_feature_metadata() -> tuple[list[str], list[str]]:
    """Trả về danh sách tên từng đặc trưng và nhóm đặc trưng tương ứng (552 chiều)."""
    names: list[str] = []
    groups: list[str] = []

    def add_group(prefix: str, group_name: str, count: int) -> None:
        for i in range(count):
            names.append(f"{prefix}_{i}")
            groups.append(group_name)

    # 1. Color HSV Global (32)
    add_group("HSV_Global_H", "Color_HSV_Global", 16)
    add_group("HSV_Global_S", "Color_HSV_Global", 8)
    add_group("HSV_Global_V", "Color_HSV_Global", 8)

    # 2. Color Lab Global (9)
    for ch in ("L", "A", "B"):
        for stat in ("mean", "std", "skew"):
            names.append(f"Lab_Global_{ch}_{stat}")
            groups.append("Color_Lab")

    # 3. Color HSV Grid 2x2 (64)
    quads = ("TL", "TR", "BL", "BR")
    for q in quads:
        add_group(f"HSV_{q}_H", "Color_HSV_Spatial", 8)
        add_group(f"HSV_{q}_S", "Color_HSV_Spatial", 4)
        add_group(f"HSV_{q}_V", "Color_HSV_Spatial", 4)

    # 4. Color Lab Grid 2x2 (24)
    for q in quads:
        for ch in ("L", "A", "B"):
            for stat in ("mean", "std"):
                names.append(f"Lab_{q}_{ch}_{stat}")
                groups.append("Color_Lab")

    # 5. Color HSV Center (24)
    add_group("HSV_Center_H", "Color_HSV_Center", 12)
    add_group("HSV_Center_S", "Color_HSV_Center", 6)
    add_group("HSV_Center_V", "Color_HSV_Center", 6)

    # 6. Texture LBP (68)
    add_group("LBP_Global_R1", "Texture_LBP", 10)
    add_group("LBP_Global_R2", "Texture_LBP", 18)
    for q in quads:
        add_group(f"LBP_{q}_R1", "Texture_LBP", 10)

    # 7. Shape HOG (324)
    add_group("HOG", "Shape_HOG", 324)

    # 8. Shape Hu Moments (7)
    add_group("Hu_Moment", "Shape_Hu", 7)

    return names, groups


def visualize_image_features(image_rgb: np.ndarray) -> dict[str, np.ndarray]:
    """Tạo ảnh minh họa trực quan HOG, LBP và histogram màu HSV cho giao diện Streamlit."""
    resized = cv2.resize(image_rgb, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(resized, cv2.COLOR_RGB2HSV)

    # HOG visualization
    _, hog_vis = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        visualize=True,
        block_norm="L2-Hys",
    )
    hog_max = float(hog_vis.max())
    hog_img = ((hog_vis / hog_max) * 255).astype(np.uint8) if hog_max > 0 else np.zeros_like(gray)

    # LBP visualization
    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    lbp_max = float(lbp.max())
    lbp_img = ((lbp / lbp_max) * 255).astype(np.uint8) if lbp_max > 0 else np.zeros_like(gray)

    # HSV histograms
    h_hist = _normalized_hist(hsv[:, :, 0], 16, (0, 180))
    s_hist = _normalized_hist(hsv[:, :, 1], 16, (0, 256))
    v_hist = _normalized_hist(hsv[:, :, 2], 16, (0, 256))

    return {
        "resized_rgb": resized,
        "hog_image": hog_img,
        "lbp_image": lbp_img,
        "h_hist": h_hist,
        "s_hist": s_hist,
        "v_hist": v_hist,
    }
