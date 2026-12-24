"""Pipeline huấn luyện, so sánh mô hình, hiệu chuẩn OOD cổ điển và đánh giá Random Forest (Train/Test 80/20)."""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    top_k_accuracy_score,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from tqdm import tqdm

from config import (
    ARTIFACTS_DIR,
    CUB_DIR,
    EDA_STATS_PATH,
    FEATURES_CACHE_PATH,
    METRICS_PATH,
    MODEL_PATH,
    RANDOM_STATE,
    RF_PARAMS,
)
from src.dataset import compute_eda_stats, crop_with_bbox, load_cub_metadata, load_image_rgb
from src.download_data import ensure_dataset
from src.features import extract_features_from_rgb, get_feature_metadata
from src.ood_detector import ClassicalOODDetector


def _extract_single_row(row_tuple: tuple[str, float, float, float, float]) -> np.ndarray:
    full_path, bx, by, bw, bh = row_tuple
    img_rgb = load_image_rgb(full_path)
    cropped = crop_with_bbox(img_rgb, (bx, by, bw, bh))
    return extract_features_from_rgb(cropped)


def extract_or_load_features(
    df: pd.DataFrame,
    cache_path: Path = FEATURES_CACHE_PATH,
    force_recompute: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Trích xuất (hoặc nạp từ cache) ma trận 552 đặc trưng rồi tách theo cột is_train (80/20)."""
    is_train_mask = df["is_train"].to_numpy(dtype=np.int8) == 1
    y_all = df["label"].to_numpy(dtype=np.int32)

    if cache_path.exists() and not force_recompute:
        print(f"[Features] Đang nạp đặc trưng cổ điển từ cache: {cache_path}")
        cached = np.load(cache_path)
        X_all = cached["X"]
        if len(X_all) == len(df):
            return (
                X_all[is_train_mask],
                y_all[is_train_mask],
                X_all[~is_train_mask],
                y_all[~is_train_mask],
            )
        print("[Features] Cache không khớp số lượng ảnh, sẽ trích xuất lại.")

    print(f"[Features] Đang trích xuất 552 đặc trưng cho {len(df):,} ảnh (song song đa luồng)...")
    t0 = time.perf_counter()
    tasks = list(
        zip(
            df["full_path"].tolist(),
            df["bbox_x"].tolist(),
            df["bbox_y"].tolist(),
            df["bbox_w"].tolist(),
            df["bbox_h"].tolist(),
        )
    )

    batch_size = 256
    feature_batches: list[np.ndarray] = []
    with tqdm(total=len(tasks), desc="Extracting Features", unit="img") as pbar:
        for start in range(0, len(tasks), batch_size):
            batch = tasks[start : start + batch_size]
            res = Parallel(n_jobs=-1, prefer="threads")(
                delayed(_extract_single_row)(item) for item in batch
            )
            feature_batches.append(np.vstack(res))
            pbar.update(len(batch))

    X_all = np.vstack(feature_batches).astype(np.float32)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, X=X_all, y=y_all, is_train=is_train_mask.astype(np.int8))
    elapsed = time.perf_counter() - t0
    print(f"[Features] Hoàn tất trích xuất {X_all.shape} trong {elapsed:.1f}s. Đã lưu cache: {cache_path}")

    return (
        X_all[is_train_mask],
        y_all[is_train_mask],
        X_all[~is_train_mask],
        y_all[~is_train_mask],
    )


def evaluate_classifier(
    model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    all_labels: np.ndarray,
) -> dict[str, float]:
    """Tính các chỉ số phân lớp đa lớp chuẩn cho 200 loài chim."""
    y_pred = model.predict(X_test)
    top1 = float(accuracy_score(y_test, y_pred))
    macro_p = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
    macro_r = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))

    top5 = top1
    top10 = top1
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_test)
        top5 = float(top_k_accuracy_score(y_test, proba, k=5, labels=all_labels))
        top10 = float(top_k_accuracy_score(y_test, proba, k=10, labels=all_labels))

    return {
        "top1_accuracy": round(top1, 4),
        "top5_accuracy": round(top5, 4),
        "top10_accuracy": round(top10, 4),
        "macro_precision": round(macro_p, 4),
        "macro_recall": round(macro_r, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
    }


def train_rf_with_learning_curve(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    all_labels: np.ndarray,
    tree_steps: tuple[int, ...] = (50, 100, 150, 200, 300),
) -> tuple[RandomForestClassifier, list[dict[str, Any]], float, np.ndarray]:
    """Huấn luyện Random Forest tăng dần số cây (warm_start) để vẽ đường cong hội tụ."""
    print(f"[Train] Đang huấn luyện Random Forest (80/20 split) theo các mốc số cây: {tree_steps} ...")
    rf = RandomForestClassifier(
        n_estimators=tree_steps[0],
        max_features=RF_PARAMS["max_features"],
        min_samples_split=RF_PARAMS["min_samples_split"],
        min_samples_leaf=RF_PARAMS["min_samples_leaf"],
        oob_score=True,
        warm_start=True,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )

    curve: list[dict[str, Any]] = []
    total_train_time = 0.0
    last_proba = np.empty((0, len(all_labels)), dtype=np.float32)

    for n_trees in tree_steps:
        rf.set_params(n_estimators=n_trees)
        t0 = time.perf_counter()
        rf.fit(X_train, y_train)
        total_train_time += time.perf_counter() - t0

        proba = rf.predict_proba(X_test)
        last_proba = proba
        y_pred = np.argmax(proba, axis=1)
        top1 = float(accuracy_score(y_test, y_pred))
        top5 = float(top_k_accuracy_score(y_test, proba, k=5, labels=all_labels))
        oob = float(rf.oob_score_)

        print(
            f"  -> n_estimators={n_trees:3d} | OOB={oob*100:.2f}% | "
            f"Top-1={top1*100:.2f}% | Top-5={top5*100:.2f}% | Time={total_train_time:.1f}s"
        )
        curve.append(
            {
                "n_estimators": n_trees,
                "oob_score": round(oob, 4),
                "top1_accuracy": round(top1, 4),
                "top5_accuracy": round(top5, 4),
                "cumulative_train_seconds": round(total_train_time, 2),
            }
        )

    return rf, curve, total_train_time, last_proba


def run_baseline_comparisons(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    all_labels: np.ndarray,
) -> list[dict[str, Any]]:
    """Huấn luyện và đánh giá các thuật toán cơ sở để so sánh với Random Forest."""
    baselines: list[tuple[str, Any]] = [
        (
            "Decision Tree (CART)",
            DecisionTreeClassifier(random_state=RANDOM_STATE),
        ),
        (
            "K-Nearest Neighbors (k=7)",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("knn", KNeighborsClassifier(n_neighbors=7, weights="distance", n_jobs=-1)),
                ]
            ),
        ),
        (
            "Extra Trees (200 cây)",
            ExtraTreesClassifier(
                n_estimators=200,
                max_features="sqrt",
                n_jobs=-1,
                random_state=RANDOM_STATE,
            ),
        ),
    ]

    results: list[dict[str, Any]] = []
    for name, clf in baselines:
        print(f"[Baseline] Đang huấn luyện {name} ...")
        t0 = time.perf_counter()
        clf.fit(X_train, y_train)
        train_sec = time.perf_counter() - t0
        metrics = evaluate_classifier(clf, X_test, y_test, all_labels)
        print(
            f"  -> {name}: Top-1={metrics['top1_accuracy']*100:.2f}% | "
            f"Top-5={metrics['top5_accuracy']*100:.2f}% | "
            f"Macro-F1={metrics['macro_f1']*100:.2f}% ({train_sec:.1f}s)"
        )
        results.append(
            {
                "model_name": name,
                "train_seconds": round(train_sec, 2),
                **metrics,
            }
        )
    return results


def compute_detailed_analysis(
    rf: RandomForestClassifier,
    proba: np.ndarray,
    y_test: np.ndarray,
    class_names: list[str],
    all_labels: np.ndarray,
) -> dict[str, Any]:
    """Tính phân tích chuyên sâu: theo loài, cặp nhầm lẫn, độ quan trọng đặc trưng, confusion matrix."""
    y_pred = np.argmax(proba, axis=1)
    cm = confusion_matrix(y_test, y_pred, labels=all_labels)

    per_class_rows: list[dict[str, Any]] = []
    for idx, species in enumerate(class_names):
        support = int(cm[idx].sum())
        correct = int(cm[idx, idx])
        acc = (correct / support) if support > 0 else 0.0
        mask = y_test == idx
        if mask.any():
            top5_preds = np.argsort(proba[mask], axis=1)[:, -5:]
            top5_acc = float(np.mean([idx in row for row in top5_preds]))
        else:
            top5_acc = 0.0
        per_class_rows.append(
            {
                "label": idx,
                "species_name": species,
                "support": support,
                "correct": correct,
                "accuracy": round(acc, 4),
                "top5_accuracy": round(top5_acc, 4),
            }
        )

    confused_pairs: list[dict[str, Any]] = []
    n_cls = len(class_names)
    for i in range(n_cls):
        for j in range(n_cls):
            if i != j and cm[i, j] > 0:
                confused_pairs.append(
                    {
                        "true_label": i,
                        "true_species": class_names[i],
                        "pred_label": j,
                        "pred_species": class_names[j],
                        "count": int(cm[i, j]),
                    }
                )
    confused_pairs.sort(key=lambda x: x["count"], reverse=True)

    feat_names, feat_groups = get_feature_metadata()
    importances = rf.feature_importances_
    group_totals: dict[str, float] = defaultdict(float)
    group_counts: dict[str, int] = defaultdict(int)
    for g, imp in zip(feat_groups, importances):
        group_totals[g] += float(imp)
        group_counts[g] += 1

    feature_group_importance = sorted(
        [
            {
                "group": g,
                "total_importance": round(val, 5),
                "feature_count": group_counts[g],
                "mean_importance": round(val / group_counts[g], 6),
            }
            for g, val in group_totals.items()
        ],
        key=lambda x: x["total_importance"],
        reverse=True,
    )

    top_indices = np.argsort(importances)[::-1][:25]
    top_features = [
        {
            "feature_name": feat_names[int(i)],
            "group": feat_groups[int(i)],
            "importance": round(float(importances[int(i)]), 6),
        }
        for i in top_indices
    ]

    return {
        "per_class_metrics": per_class_rows,
        "top_confused_pairs": confused_pairs[:20],
        "feature_group_importance": feature_group_importance,
        "top_features": top_features,
        "confusion_matrix": cm.tolist(),
    }


def main(force_recompute_features: bool = False) -> None:
    """Chạy toàn bộ pipeline thuần Khai phá dữ liệu (80/20 split + Random Forest + Classical OOD)."""
    ensure_dataset(keep_archive=False)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    print("[Pipeline] Đang nạp metadata CUB-200-2011 (phân chia Stratified Train/Test 80/20)...")
    df = load_cub_metadata(CUB_DIR)

    eda_stats = compute_eda_stats(df)
    with open(EDA_STATS_PATH, "w", encoding="utf-8") as f:
        json.dump(eda_stats, f, ensure_ascii=False, indent=2)
    print(
        f"[EDA] Train={eda_stats['train_count']:,} ({eda_stats['train_ratio']*100:.1f}%) | "
        f"Test={eda_stats['test_count']:,} ({eda_stats['test_ratio']*100:.1f}%). Đã lưu: {EDA_STATS_PATH}"
    )

    class_map = df[["label", "species_name"]].drop_duplicates().sort_values("label")
    class_names = class_map["species_name"].tolist()
    all_labels = np.arange(len(class_names), dtype=np.int32)

    X_train, y_train, X_test, y_test = extract_or_load_features(
        df,
        cache_path=FEATURES_CACHE_PATH,
        force_recompute=force_recompute_features,
    )

    # Huấn luyện Random Forest (300 cây) kèm đường cong học
    rf_model, learning_curve, rf_train_seconds, rf_test_proba = train_rf_with_learning_curve(
        X_train,
        y_train,
        X_test,
        y_test,
        all_labels,
        tree_steps=(50, 100, 150, 200, RF_PARAMS["n_estimators"]),
    )
    rf_metrics = evaluate_classifier(rf_model, X_test, y_test, all_labels)
    rf_metrics["oob_score"] = round(float(rf_model.oob_score_), 4)
    rf_metrics["train_seconds"] = round(rf_train_seconds, 2)

    # Huấn luyện & hiệu chuẩn bộ phát hiện OOD cổ điển (5-NN Cosine + Mahalanobis + RF Entropy)
    print("[OOD] Đang huấn luyện & hiệu chuẩn bộ phát hiện ảnh ngoài 200 loài (thuần cổ điển)...")
    ood_detector = ClassicalOODDetector(n_neighbors=5).fit(X_train)
    ood_stats = ood_detector.calibrate(X_test, rf_test_proba)
    print(f"  -> Ngưỡng OOD cổ điển: {ood_stats}")

    # Huấn luyện & so sánh các mô hình cơ sở
    baseline_results = run_baseline_comparisons(X_train, y_train, X_test, y_test, all_labels)
    comparison_table = baseline_results + [
        {
            "model_name": f"Random Forest ({RF_PARAMS['n_estimators']} cây) [Chính]",
            "train_seconds": round(rf_train_seconds, 2),
            "top1_accuracy": rf_metrics["top1_accuracy"],
            "top5_accuracy": rf_metrics["top5_accuracy"],
            "top10_accuracy": rf_metrics["top10_accuracy"],
            "macro_precision": rf_metrics["macro_precision"],
            "macro_recall": rf_metrics["macro_recall"],
            "macro_f1": rf_metrics["macro_f1"],
            "weighted_f1": rf_metrics["weighted_f1"],
        }
    ]

    detailed = compute_detailed_analysis(rf_model, rf_test_proba, y_test, class_names, all_labels)

    model_bundle = {
        "model": rf_model,
        "ood_detector": ood_detector,
        "class_names": class_names,
        "feature_dim": int(X_train.shape[1]),
        "rf_params": RF_PARAMS,
        "split_strategy": "Stratified 80/20",
    }
    print(f"[Save] Đang lưu mô hình Random Forest + Classical OOD tại: {MODEL_PATH} ...")
    joblib.dump(model_bundle, MODEL_PATH, compress=3)
    model_size_mb = MODEL_PATH.stat().st_size / (1024**2)
    print(f"[Save] Đã lưu mô hình ({model_size_mb:.1f} MB).")

    evaluation_payload = {
        "dataset": "CUB-200-2011",
        "split_strategy": "Stratified 80/20",
        "num_classes": len(class_names),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "feature_dim": int(X_train.shape[1]),
        "model_size_mb": round(model_size_mb, 2),
        "rf_params": RF_PARAMS,
        "rf_metrics": rf_metrics,
        "ood_calibration": ood_stats,
        "learning_curve": learning_curve,
        "model_comparison": comparison_table,
        "class_names": class_names,
        **detailed,
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(evaluation_payload, f, ensure_ascii=False, indent=2)
    print(f"[Save] Đã lưu kết quả đánh giá tại: {METRICS_PATH}")

    print("\n=== TÓM TẮT KẾT QUẢ RANDOM FOREST THUẦN CỔ ĐIỂN (80/20 SPLIT - 200 LOÀI) ===")
    print(f"  Train / Test   : {len(X_train):,} / {len(X_test):,} (80% / 20%)")
    print(f"  Top-1 Accuracy : {rf_metrics['top1_accuracy']*100:.2f}%")
    print(f"  Top-5 Accuracy : {rf_metrics['top5_accuracy']*100:.2f}%")
    print(f"  Top-10 Accuracy: {rf_metrics['top10_accuracy']*100:.2f}%")
    print(f"  OOB Score      : {rf_metrics['oob_score']*100:.2f}%")
    print(f"  Macro F1-Score : {rf_metrics['macro_f1']*100:.2f}%")


if __name__ == "__main__":
    main()
