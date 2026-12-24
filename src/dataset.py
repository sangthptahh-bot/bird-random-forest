"""Đọc metadata, chia Train/Test 80/20 phân tầng, thống kê EDA và tiền xử lý ảnh CUB-200-2011."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from config import BBOX_PADDING_RATIO, CUB_DIR, IMAGES_DIR, RANDOM_STATE, TEST_SIZE


def format_species_name(raw_name: str) -> str:
    """Chuyển '001.Black_footed_Albatross' thành 'Black footed Albatross'."""
    name = raw_name.split(".", 1)[-1] if "." in raw_name else raw_name
    return name.replace("_", " ").strip()


def load_cub_metadata(
    cub_dir: Path = CUB_DIR,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Gộp metadata CUB-200-2011 và chia Train/Test theo tỷ lệ 80/20 phân tầng (Stratified)."""
    images_df = pd.read_csv(
        cub_dir / "images.txt",
        sep=" ",
        names=["image_id", "rel_path"],
    )
    labels_df = pd.read_csv(
        cub_dir / "image_class_labels.txt",
        sep=" ",
        names=["image_id", "class_id"],
    )
    classes_df = pd.read_csv(
        cub_dir / "classes.txt",
        sep=" ",
        names=["class_id", "raw_class_name"],
    )
    bboxes_df = pd.read_csv(
        cub_dir / "bounding_boxes.txt",
        sep=" ",
        names=["image_id", "bbox_x", "bbox_y", "bbox_w", "bbox_h"],
    )

    df = (
        images_df.merge(labels_df, on="image_id")
        .merge(classes_df, on="class_id")
        .merge(bboxes_df, on="image_id")
    )
    df["species_name"] = df["raw_class_name"].apply(format_species_name)
    df["label"] = df["class_id"] - 1  # 0-indexed (0..199)
    df["full_path"] = df["rel_path"].apply(lambda p: str(cub_dir / "images" / p))
    df = df.sort_values("image_id").reset_index(drop=True)

    # Chia tập Train/Test theo tỷ lệ 80/20 phân tầng trên cả 200 loài
    indices = np.arange(len(df))
    train_idx, _ = train_test_split(
        indices,
        test_size=test_size,
        random_state=random_state,
        stratify=df["label"].to_numpy(),
    )
    is_train = np.zeros(len(df), dtype=np.int8)
    is_train[train_idx] = 1
    df["is_train"] = is_train
    return df


def load_image_rgb(image_path: str | Path) -> np.ndarray:
    """Đọc ảnh dạng RGB numpy array (hỗ trợ đường dẫn có ký tự đặc biệt/Unicode)."""
    data = np.fromfile(str(image_path), dtype=np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Không thể đọc ảnh: {image_path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def crop_with_bbox(
    image_rgb: np.ndarray,
    bbox: tuple[float, float, float, float] | None,
    padding_ratio: float = BBOX_PADDING_RATIO,
) -> np.ndarray:
    """Cắt vùng chứa chim dựa trên bounding box (x, y, w, h) kèm biên đệm nhỏ."""
    if bbox is None:
        return image_rgb

    h_img, w_img = image_rgb.shape[:2]
    x, y, w, h = bbox
    if w <= 2 or h <= 2:
        return image_rgb

    pad_x = w * padding_ratio
    pad_y = h * padding_ratio

    x1 = max(0, int(round(x - pad_x)))
    y1 = max(0, int(round(y - pad_y)))
    x2 = min(w_img, int(round(x + w + pad_x)))
    y2 = min(h_img, int(round(y + h + pad_y)))

    if x2 - x1 < 4 or y2 - y1 < 4:
        return image_rgb
    return image_rgb[y1:y2, x1:x2]


def compute_eda_stats(df: pd.DataFrame) -> dict[str, Any]:
    """Tính toán các thống kê khám phá dữ liệu (EDA) phục vụ báo cáo & Streamlit."""
    total_images = int(len(df))
    num_classes = int(df["class_id"].nunique())
    train_count = int((df["is_train"] == 1).sum())
    test_count = int((df["is_train"] == 0).sum())

    per_class = (
        df.groupby(["class_id", "species_name"])
        .agg(
            total=("image_id", "count"),
            train=("is_train", "sum"),
        )
        .reset_index()
    )
    per_class["test"] = per_class["total"] - per_class["train"]

    bbox_areas = df["bbox_w"] * df["bbox_h"]
    bbox_ratios = (df["bbox_w"] / df["bbox_h"].clip(lower=1.0)).clip(upper=5.0)

    rep_rows = df[df["is_train"] == 1].groupby("label").first().reset_index()
    representative_images = {
        int(row["label"]): str(row["rel_path"]) for _, row in rep_rows.iterrows()
    }

    return {
        "split_strategy": "Stratified 80/20",
        "total_images": total_images,
        "num_classes": num_classes,
        "train_count": train_count,
        "test_count": test_count,
        "train_ratio": round(train_count / total_images, 4),
        "test_ratio": round(test_count / total_images, 4),
        "min_images_per_class": int(per_class["total"].min()),
        "max_images_per_class": int(per_class["total"].max()),
        "mean_images_per_class": round(float(per_class["total"].mean()), 2),
        "median_bbox_width": round(float(df["bbox_w"].median()), 1),
        "median_bbox_height": round(float(df["bbox_h"].median()), 1),
        "median_bbox_area": round(float(bbox_areas.median()), 1),
        "mean_bbox_aspect_ratio": round(float(bbox_ratios.mean()), 3),
        "per_class_counts": per_class.to_dict(orient="records"),
        "representative_images": representative_images,
    }


def get_image_path_from_rel(rel_path: str, images_dir: Path = IMAGES_DIR) -> Path:
    """Chuyển đường dẫn tương đối trong CUB thành đường dẫn tuyệt đối."""
    return images_dir / rel_path
