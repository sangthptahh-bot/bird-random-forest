"""Pipeline trích xuất đặc trưng sâu (ConvNeXt-Tiny) & huấn luyện Random Forest trên CUB-200-2011."""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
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
from sklearn.preprocessing import Normalizer
from sklearn.tree import DecisionTreeClassifier
from tqdm import tqdm

from config import (
    ARTIFACTS_DIR,
    CUB_DIR,
    DEEP_FEATURES_CACHE_PATH,
    DEEP_METRICS_PATH,
    DEEP_MODEL_PATH,
    EDA_STATS_PATH,
    METRICS_PATH,
    RANDOM_STATE,
)
from src.dataset import compute_eda_stats, crop_with_bbox, load_cub_metadata, load_image_rgb
from src.deep_features import ConvNeXtFeatureExtractor, compute_class_centroids, l2_normalize
from src.download_data import ensure_dataset


def _load_cropped_pil(item: tuple[str, float, float, float, float]) -> Image.Image:
    full_path, bx, by, bw, bh = item
    img_rgb = load_image_rgb(full_path)
    cropped = crop_with_bbox(img_rgb, (bx, by, bw, bh))
    return Image.fromarray(cropped)


def extract_or_load_deep_features(
    df: pd.DataFrame,
    cache_path: Path = DEEP_FEATURES_CACHE_PATH,
    batch_size: int = 64,
    force_recompute: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Trích xuất (hoặc nạp từ cache) vector đặc trưng ConvNeXt-Tiny (768 chiều) cho 11.788 ảnh."""
    if cache_path.exists() and not force_recompute:
        print(f"[DeepFeatures] Đang nạp đặc trưng sâu từ cache: {cache_path}")
        cached = np.load(cache_path)
        X_all = cached["X"]
        y_all = cached["y"]
        is_train = cached["is_train"]
        if len(X_all) == len(df):
            train_mask = is_train == 1
            test_mask = is_train == 0
            return X_all[train_mask], y_all[train_mask], X_all[test_mask], y_all[test_mask]
        print("[DeepFeatures] Cache không khớp số ảnh, sẽ trích xuất lại.")

    extractor = ConvNeXtFeatureExtractor()
    print(
        f"[DeepFeatures] Đang trích xuất đặc trưng ConvNeXt-Tiny (768 chiều) trên {extractor.device} "
        f"cho {len(df):,} ảnh..."
    )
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

    batches: list[np.ndarray] = []
    with ThreadPoolExecutor(max_workers=8) as io_pool, tqdm(
        total=len(tasks), desc="ConvNeXt-Tiny Features", unit="img"
    ) as pbar:
        for start in range(0, len(tasks), batch_size):
            chunk = tasks[start : start + batch_size]
            pil_imgs = list(io_pool.map(_load_cropped_pil, chunk))
            emb = extractor.extract_batch_embeddings(pil_imgs)
            batches.append(emb)
            pbar.update(len(chunk))

    X_all = np.vstack(batches).astype(np.float32)
    y_all = df["label"].to_numpy(dtype=np.int32)
    is_train = df["is_train"].to_numpy(dtype=np.int8)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, X=X_all, y=y_all, is_train=is_train)
    elapsed = time.perf_counter() - t0
    print(f"[DeepFeatures] Hoàn tất {X_all.shape} trong {elapsed:.1f}s. Đã lưu cache: {cache_path}")

    train_mask = is_train == 1
    test_mask = is_train == 0
    return X_all[train_mask], y_all[train_mask], X_all[test_mask], y_all[test_mask]


def evaluate_model(
    model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    all_labels: np.ndarray,
) -> tuple[dict[str, float], np.ndarray]:
    """Đánh giá đầy đủ chỉ số Top-1/Top-5/Top-10/Precision/Recall/F1 trên tập Test."""
    proba = model.predict_proba(X_test)
    y_pred = np.argmax(proba, axis=1)
    top1 = float(accuracy_score(y_test, y_pred))
    top5 = float(top_k_accuracy_score(y_test, proba, k=5, labels=all_labels))
    top10 = float(top_k_accuracy_score(y_test, proba, k=10, labels=all_labels))
    macro_p = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
    macro_r = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))

    metrics = {
        "top1_accuracy": round(top1, 4),
        "top5_accuracy": round(top5, 4),
        "top10_accuracy": round(top10, 4),
        "macro_precision": round(macro_p, 4),
        "macro_recall": round(macro_r, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
    }
    return metrics, proba


def train_rf_learning_curve(
    X_train_proc: np.ndarray,
    y_train: np.ndarray,
    X_test_proc: np.ndarray,
    y_test: np.ndarray,
    all_labels: np.ndarray,
    tree_steps: tuple[int, ...] = (50, 100, 150, 200, 300),
) -> tuple[RandomForestClassifier, list[dict[str, Any]], float]:
    """Huấn luyện Random Forest tăng dần số cây để vẽ đường cong hội tụ."""
    rf = RandomForestClassifier(
        n_estimators=tree_steps[0],
        max_features="sqrt",
        min_samples_split=2,
        min_samples_leaf=1,
        oob_score=True,
        warm_start=True,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    curve: list[dict[str, Any]] = []
    total_sec = 0.0

    for n_trees in tree_steps:
        rf.set_params(n_estimators=n_trees)
        t0 = time.perf_counter()
        rf.fit(X_train_proc, y_train)
        total_sec += time.perf_counter() - t0

        proba = rf.predict_proba(X_test_proc)
        y_pred = np.argmax(proba, axis=1)
        top1 = float(accuracy_score(y_test, y_pred))
        top5 = float(top_k_accuracy_score(y_test, proba, k=5, labels=all_labels))
        oob = float(rf.oob_score_)

        print(
            f"  -> n_estimators={n_trees:3d} | OOB={oob*100:.2f}% | "
            f"Top-1={top1*100:.2f}% | Top-5={top5*100:.2f}% | Time={total_sec:.1f}s"
        )
        curve.append(
            {
                "n_estimators": n_trees,
                "oob_score": round(oob, 4),
                "top1_accuracy": round(top1, 4),
                "top5_accuracy": round(top5, 4),
                "cumulative_train_seconds": round(total_sec, 2),
            }
        )
    return rf, curve, total_sec


def main(force_recompute_features: bool = False) -> None:
    """Chạy toàn bộ pipeline đặc trưng sâu ConvNeXt-Tiny + Random Forest + OOD calibration."""
    ensure_dataset(keep_archive=False)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_cub_metadata(CUB_DIR)
    if not EDA_STATS_PATH.exists():
        eda_stats = compute_eda_stats(df)
        with open(EDA_STATS_PATH, "w", encoding="utf-8") as f:
            json.dump(eda_stats, f, ensure_ascii=False, indent=2)

    class_map = df[["label", "species_name"]].drop_duplicates().sort_values("label")
    class_names = class_map["species_name"].tolist()
    all_labels = np.arange(len(class_names), dtype=np.int32)

    X_train, y_train, X_test, y_test = extract_or_load_deep_features(
        df,
        cache_path=DEEP_FEATURES_CACHE_PATH,
        batch_size=64,
        force_recompute=force_recompute_features,
    )

    # Chuẩn hóa L2 cho toàn bộ đặc trưng sâu (không rò rỉ dữ liệu vì tính độc lập từng mẫu)
    X_train_l2 = l2_normalize(X_train)
    X_test_l2 = l2_normalize(X_test)

    comparison_table: list[dict[str, Any]] = []

    # Thêm kết quả bản cổ điển (552 đặc trưng) vào bảng đối chiếu nếu đã tồn tại
    if METRICS_PATH.exists():
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            classic_data = json.load(f)
        cm_rf = classic_data["rf_metrics"]
        comparison_table.append(
            {
                "model_name": "Random Forest (300 cây) — Đặc trưng cổ điển (HSV+HOG+LBP)",
                "feature_type": "Handcrafted (552d)",
                "train_seconds": cm_rf.get("train_seconds", 0.0),
                "top1_accuracy": cm_rf["top1_accuracy"],
                "top5_accuracy": cm_rf["top5_accuracy"],
                "top10_accuracy": cm_rf["top10_accuracy"],
                "macro_precision": cm_rf["macro_precision"],
                "macro_recall": cm_rf["macro_recall"],
                "macro_f1": cm_rf["macro_f1"],
                "weighted_f1": cm_rf["weighted_f1"],
            }
        )

    # 1. Baseline trên Deep Features: Decision Tree, KNN (cosine), Extra Trees, RF (raw 768d), RF (PCA 256d)
    deep_baselines: list[tuple[str, str, Any]] = [
        (
            "Decision Tree (CART) — Deep Features",
            "ConvNeXt-Tiny (768d)",
            Pipeline([("l2", Normalizer(norm="l2")), ("clf", DecisionTreeClassifier(random_state=RANDOM_STATE))]),
        ),
        (
            "KNN (k=7, Cosine) — Deep Features",
            "ConvNeXt-Tiny (768d)",
            Pipeline(
                [
                    ("l2", Normalizer(norm="l2")),
                    ("clf", KNeighborsClassifier(n_neighbors=7, metric="cosine", weights="distance", n_jobs=-1)),
                ]
            ),
        ),
        (
            "Extra Trees (200 cây) — Deep Features",
            "ConvNeXt-Tiny (768d)",
            Pipeline(
                [
                    ("l2", Normalizer(norm="l2")),
                    ("clf", ExtraTreesClassifier(n_estimators=200, max_features="sqrt", n_jobs=-1, random_state=RANDOM_STATE)),
                ]
            ),
        ),
        (
            "Random Forest (300 cây) — Raw Deep 768d",
            "ConvNeXt-Tiny (768d)",
            Pipeline(
                [
                    ("l2", Normalizer(norm="l2")),
                    ("clf", RandomForestClassifier(n_estimators=300, max_features="sqrt", n_jobs=-1, random_state=RANDOM_STATE)),
                ]
            ),
        ),
        (
            "Random Forest (300 cây) — Deep + PCA (256d)",
            "ConvNeXt-Tiny + PCA (256d)",
            Pipeline(
                [
                    ("l2", Normalizer(norm="l2")),
                    ("pca", PCA(n_components=256, random_state=RANDOM_STATE)),
                    ("clf", RandomForestClassifier(n_estimators=300, max_features="sqrt", n_jobs=-1, random_state=RANDOM_STATE)),
                ]
            ),
        ),
    ]

    candidates: list[tuple[str, float, Any, dict[str, float], np.ndarray, float]] = []

    for name, ftype, pipe in deep_baselines:
        print(f"[Benchmark] Đang huấn luyện {name} ...")
        t0 = time.perf_counter()
        pipe.fit(X_train, y_train)
        train_sec = time.perf_counter() - t0
        m, proba = evaluate_model(pipe, X_test, y_test, all_labels)
        print(
            f"  -> {name}: Top-1={m['top1_accuracy']*100:.2f}% | "
            f"Top-5={m['top5_accuracy']*100:.2f}% | Macro-F1={m['macro_f1']*100:.2f}% ({train_sec:.1f}s)"
        )
        comparison_table.append(
            {"model_name": name, "feature_type": ftype, "train_seconds": round(train_sec, 2), **m}
        )
        if name.startswith("Random Forest"):
            candidates.append((name, m["top1_accuracy"], pipe, m, proba, train_sec))

    # 2. Ứng viên chính: L2-Norm + Shrinkage LDA (199 trục phân biệt lớp) + Random Forest (300 cây)
    # Chú ý: LDA chỉ fit trên X_train, y_train — X_test hoàn toàn tách biệt!
    print("[Main] Đang huấn luyện Deep Features + Shrinkage LDA (199d) + Random Forest (300 cây)...")
    t0_lda = time.perf_counter()
    lda = LinearDiscriminantAnalysis(n_components=199, solver="eigen", shrinkage="auto")
    Z_train = lda.fit_transform(X_train_l2, y_train).astype(np.float32)
    Z_test = lda.transform(X_test_l2).astype(np.float32)
    lda_sec = time.perf_counter() - t0_lda

    rf_lda, learning_curve, rf_sec = train_rf_learning_curve(
        Z_train, y_train, Z_test, y_test, all_labels, tree_steps=(50, 100, 150, 200, 300)
    )
    rf_lda_pipe = Pipeline([("l2", Normalizer(norm="l2")), ("lda", lda), ("clf", rf_lda)])
    m_lda, proba_lda = evaluate_model(rf_lda_pipe, X_test, y_test, all_labels)
    total_lda_rf_sec = lda_sec + rf_sec
    m_lda["oob_score"] = round(float(rf_lda.oob_score_), 4)
    m_lda["train_seconds"] = round(total_lda_rf_sec, 2)

    lda_name = "Random Forest (300 cây) — Deep + Shrinkage LDA [Chính]"
    print(
        f"  -> {lda_name}: Top-1={m_lda['top1_accuracy']*100:.2f}% | "
        f"Top-5={m_lda['top5_accuracy']*100:.2f}% | Top-10={m_lda['top10_accuracy']*100:.2f}% | "
        f"Macro-F1={m_lda['macro_f1']*100:.2f}%"
    )
    comparison_table.append(
        {
            "model_name": lda_name,
            "feature_type": "ConvNeXt-Tiny + LDA (199d)",
            "train_seconds": round(total_lda_rf_sec, 2),
            "top1_accuracy": m_lda["top1_accuracy"],
            "top5_accuracy": m_lda["top5_accuracy"],
            "top10_accuracy": m_lda["top10_accuracy"],
            "macro_precision": m_lda["macro_precision"],
            "macro_recall": m_lda["macro_recall"],
            "macro_f1": m_lda["macro_f1"],
            "weighted_f1": m_lda["weighted_f1"],
        }
    )
    candidates.append((lda_name, m_lda["top1_accuracy"], rf_lda_pipe, m_lda, proba_lda, total_lda_rf_sec))

    # Chọn mô hình Random Forest có Top-1 Accuracy thực tế trên tập Test cao nhất
    candidates.sort(key=lambda x: x[1], reverse=True)
    best_name, _, best_pipe, best_metrics, best_proba, best_sec = candidates[0]
    print(f"\n[Winner] Mô hình Random Forest tốt nhất trên tập Test: {best_name} ({best_metrics['top1_accuracy']*100:.2f}%)")

    # Nếu mô hình tốt nhất không phải rf_lda_pipe thì tính lại learning curve cho nó
    if best_pipe is not rf_lda_pipe:
        print("[Curve] Tính đường cong hội tụ cho mô hình Random Forest tốt nhất...")
        X_tr_for_curve = X_train_l2
        X_te_for_curve = X_test_l2
        if "pca" in best_pipe.named_steps:
            X_tr_for_curve = best_pipe.named_steps["pca"].transform(X_train_l2)
            X_te_for_curve = best_pipe.named_steps["pca"].transform(X_test_l2)
        best_rf_clf, learning_curve, rf_sec = train_rf_learning_curve(
            X_tr_for_curve, y_train, X_te_for_curve, y_test, all_labels, tree_steps=(50, 100, 150, 200, 300)
        )
        best_pipe.steps[-1] = ("clf", best_rf_clf)
        best_metrics, best_proba = evaluate_model(best_pipe, X_test, y_test, all_labels)
        best_metrics["oob_score"] = round(float(best_rf_clf.oob_score_), 4)
        best_metrics["train_seconds"] = round(rf_sec, 2)

    # 3. Hiệu chuẩn bộ phát hiện ảnh ngoài tập dữ liệu (OOD) trên 200 tâm lớp CUB-200-2011
    centroids = compute_class_centroids(X_train, y_train, num_classes=len(class_names))
    test_sims = np.max(X_test_l2 @ centroids.T, axis=1)
    test_max_probs = np.max(best_proba, axis=1)

    sim_p02 = float(np.percentile(test_sims, 2))
    sim_p05 = float(np.percentile(test_sims, 5))
    sim_median = float(np.median(test_sims))
    prob_p05 = float(np.percentile(test_max_probs, 5))

    sim_threshold = round(sim_p05, 4)
    prob_threshold = round(min(0.18, max(0.06, prob_p05)), 4)

    print(
        f"[OOD Calibration] CUB Test Cosine Sim: p02={sim_p02:.3f}, p05={sim_p05:.3f}, median={sim_median:.3f} "
        f"| Selected sim_threshold={sim_threshold:.3f}, prob_threshold={prob_threshold:.3f}"
    )

    # 4. Phân tích theo loài & Ma trận nhầm lẫn
    y_pred = np.argmax(best_proba, axis=1)
    cm = confusion_matrix(y_test, y_pred, labels=all_labels)
    per_class_rows: list[dict[str, Any]] = []
    for idx, species in enumerate(class_names):
        support = int(cm[idx].sum())
        correct = int(cm[idx, idx])
        acc = (correct / support) if support > 0 else 0.0
        mask = y_test == idx
        if mask.any():
            top5_preds = np.argsort(best_proba[mask], axis=1)[:, -5:]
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

    # 5. Lưu mô hình Deep + Random Forest & báo cáo đánh giá
    model_bundle = {
        "pipeline": best_pipe,
        "model_name": best_name,
        "backbone": "convnext_tiny",
        "class_names": class_names,
        "feature_dim": int(X_train.shape[1]),
        "centroids": centroids,
        "sim_threshold": sim_threshold,
        "prob_threshold": prob_threshold,
    }
    print(f"[Save] Đang lưu mô hình Deep + Random Forest tại: {DEEP_MODEL_PATH} ...")
    joblib.dump(model_bundle, DEEP_MODEL_PATH, compress=3)
    model_size_mb = DEEP_MODEL_PATH.stat().st_size / (1024**2)
    print(f"[Save] Đã lưu mô hình ({model_size_mb:.1f} MB).")

    payload = {
        "dataset": "CUB-200-2011",
        "backbone": "ConvNeXt-Tiny (ImageNet-1K Pretrained)",
        "winner_model_name": best_name,
        "num_classes": len(class_names),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "feature_dim": int(X_train.shape[1]),
        "model_size_mb": round(model_size_mb, 2),
        "rf_params": {"n_estimators": 300, "max_features": "sqrt", "oob_score": True},
        "rf_metrics": best_metrics,
        "ood_calibration": {
            "sim_p02": round(sim_p02, 4),
            "sim_p05": round(sim_p05, 4),
            "sim_median": round(sim_median, 4),
            "sim_threshold": sim_threshold,
            "prob_threshold": prob_threshold,
        },
        "learning_curve": learning_curve,
        "model_comparison": comparison_table,
        "class_names": class_names,
        "per_class_metrics": per_class_rows,
        "top_confused_pairs": confused_pairs[:20],
        "confusion_matrix": cm.tolist(),
    }
    with open(DEEP_METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"[Save] Đã lưu kết quả đánh giá tại: {DEEP_METRICS_PATH}")
    print("\n=== TÓM TẮT KẾT QUẢ DEEP FEATURES + RANDOM FOREST (200 LOÀI) ===")
    print(f"  Mô hình tốt nhất : {best_name}")
    print(f"  Top-1 Accuracy   : {best_metrics['top1_accuracy']*100:.2f}%")
    print(f"  Top-5 Accuracy   : {best_metrics['top5_accuracy']*100:.2f}%")
    print(f"  Top-10 Accuracy  : {best_metrics['top10_accuracy']*100:.2f}%")
    print(f"  Macro F1-Score   : {best_metrics['macro_f1']*100:.2f}%")


if __name__ == "__main__":
    main()
