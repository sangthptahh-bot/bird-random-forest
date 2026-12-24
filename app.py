"""Ứng dụng Streamlit: Hệ thống nhận diện giống loài chim (CUB-200-2011 + Random Forest)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image
from streamlit_cropper import st_cropper

from config import (
    CUB_DIR,
    DEEP_METRICS_PATH,
    DEEP_MODEL_PATH,
    EDA_STATS_PATH,
    IMAGES_DIR,
    METRICS_PATH,
    MODEL_PATH,
)
from src.dataset import crop_with_bbox, load_cub_metadata, load_image_rgb
from src.deep_features import ConvNeXtFeatureExtractor, evaluate_ood_status
from src.features import extract_features_from_rgb, visualize_image_features

st.set_page_config(
    page_title="Nhận Diện Giống Loài Chim - Random Forest (CUB-200-2011)",
    page_icon="🐦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .hero-card {
        background: linear-gradient(135deg, #0f4c5c 0%, #1b6ca8 55%, #2a9d8f 100%);
        padding: 1.5rem 2rem;
        border-radius: 14px;
        color: white;
        margin-bottom: 1.2rem;
    }
    .hero-card h1 {
        margin: 0 0 0.35rem 0;
        font-size: 1.8rem;
        color: #ffffff;
    }
    .hero-card p {
        margin: 0;
        opacity: 0.92;
        font-size: 0.98rem;
    }
    .kpi-box {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #1b6ca8;
        border-radius: 10px;
        padding: 0.9rem 1.1rem;
    }
    .kpi-label {
        font-size: 0.8rem;
        color: #475569;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.03em;
    }
    .kpi-value {
        font-size: 1.55rem;
        font-weight: 700;
        color: #0f172a;
        margin-top: 0.2rem;
    }
    .pred-badge {
        background: #ecfdf5;
        border: 1px solid #10b981;
        color: #065f46;
        padding: 0.85rem 1rem;
        border-radius: 10px;
        font-size: 1.05rem;
        font-weight: 600;
    }
    .ood-badge {
        background: #fef2f2;
        border: 1.5px solid #ef4444;
        color: #991b1b;
        padding: 0.95rem 1.1rem;
        border-radius: 10px;
        font-size: 0.98rem;
        margin-bottom: 0.75rem;
    }
    .warn-badge {
        background: #fffbeb;
        border: 1.5px solid #f59e0b;
        color: #92400e;
        padding: 0.9rem 1.1rem;
        border-radius: 10px;
        font-size: 0.95rem;
        margin-bottom: 0.75rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Đang nạp mô hình Random Forest (Deep Features)...")
def load_deep_bundle(path: Path = DEEP_MODEL_PATH) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return joblib.load(path)


@st.cache_resource(show_spinner="Đang nạp mô hình Random Forest (Đặc trưng cổ điển)...")
def load_classic_bundle(path: Path = MODEL_PATH) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return joblib.load(path)


@st.cache_resource(show_spinner="Đang nạp bộ trích xuất đặc trưng ConvNeXt-Tiny...")
def load_deep_extractor() -> ConvNeXtFeatureExtractor:
    return ConvNeXtFeatureExtractor()


@st.cache_data(show_spinner=False)
def load_json_file(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_metadata_cached() -> pd.DataFrame | None:
    if not (CUB_DIR / "images.txt").exists():
        return None
    return load_cub_metadata(CUB_DIR)


def render_kpi(label: str, value: str) -> None:
    st.markdown(
        f"""
        <div class="kpi-box">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def draw_bbox_on_image(img_rgb: np.ndarray, bbox: tuple[float, float, float, float]) -> np.ndarray:
    out = img_rgb.copy()
    x, y, w, h = [int(round(v)) for v in bbox]
    cv2.rectangle(out, (x, y), (x + w, y + h), (16, 185, 129), 3)
    return out


def predict_species_deep(
    image_rgb: np.ndarray,
    bundle: dict[str, Any],
    extractor: ConvNeXtFeatureExtractor,
    top_k: int = 5,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    sem = extractor.extract_single_with_semantic(image_rgb)
    emb = sem["embedding"]
    proba = bundle["pipeline"].predict_proba(emb.reshape(1, -1))[0]
    class_names = bundle["class_names"]

    top_indices = np.argsort(proba)[::-1][:top_k]
    results = [
        {
            "rank": rank + 1,
            "label": int(idx),
            "species_name": class_names[int(idx)],
            "probability": float(proba[int(idx)]),
        }
        for rank, idx in enumerate(top_indices)
    ]

    ood = evaluate_ood_status(
        embedding=emb,
        rf_proba=proba,
        semantic_info=sem,
        centroids=bundle["centroids"],
        sim_threshold=bundle["sim_threshold"],
        prob_threshold=bundle["prob_threshold"],
    )
    return results, ood


def predict_species_classic(
    image_rgb: np.ndarray,
    bundle: dict[str, Any],
    top_k: int = 5,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    feats = extract_features_from_rgb(image_rgb)
    model = bundle["model"]
    class_names = bundle["class_names"]
    proba = model.predict_proba(feats.reshape(1, -1))[0]
    top_indices = np.argsort(proba)[::-1][:top_k]
    results = [
        {
            "rank": rank + 1,
            "label": int(idx),
            "species_name": class_names[int(idx)],
            "probability": float(proba[int(idx)]),
        }
        for rank, idx in enumerate(top_indices)
    ]
    max_p = float(proba[int(top_indices[0])])
    severity = "warning" if max_p < 0.08 else "ok"
    reasons = (
        [f"Xác suất cao nhất của mô hình cổ điển chỉ đạt **{max_p*100:.1f}%** (rất thấp, ảnh có thể nằm ngoài 200 loài CUB-200-2011)."]
        if severity == "warning"
        else []
    )
    return results, {
        "severity": severity,
        "is_ood": False,
        "is_low_confidence": severity != "ok",
        "rf_max_prob": max_p,
        "reasons": reasons,
    }


def render_feature_visuals(image_rgb: np.ndarray) -> None:
    vis = visualize_image_features(image_rgb)
    c1, c2, c3 = st.columns(3)
    with c1:
        st.image(vis["resized_rgb"], caption="Ảnh chuẩn hóa (128×128)", width="stretch")
    with c2:
        st.image(vis["hog_image"], caption="Đặc trưng hình dạng HOG", width="stretch")
    with c3:
        st.image(vis["lbp_image"], caption="Đặc trưng kết cấu LBP", width="stretch")

    fig_hsv = go.Figure()
    fig_hsv.add_trace(go.Bar(x=list(range(16)), y=vis["h_hist"], name="Hue (Sắc độ)", marker_color="#ef4444"))
    fig_hsv.add_trace(go.Bar(x=list(range(16)), y=vis["s_hist"], name="Saturation (Độ bão hòa)", marker_color="#10b981"))
    fig_hsv.add_trace(go.Bar(x=list(range(16)), y=vis["v_hist"], name="Value (Độ sáng)", marker_color="#3b82f6"))
    fig_hsv.update_layout(
        title="Phân bố Histogram màu HSV của ảnh đầu vào",
        xaxis_title="Bin màu",
        yaxis_title="Tỷ lệ chuẩn hóa",
        barmode="group",
        height=300,
        margin=dict(l=20, r=20, t=45, b=30),
    )
    st.plotly_chart(fig_hsv, width="stretch")


def render_overview_tab(
    eda_stats: dict[str, Any] | None,
    deep_metrics: dict[str, Any] | None,
    classic_metrics: dict[str, Any] | None,
    df_meta: pd.DataFrame | None,
) -> None:
    st.subheader("1. Giới thiệu bài toán & Quy trình Khai phá dữ liệu (KDD)")
    col_left, col_right = st.columns([1.3, 1])
    with col_left:
        st.markdown(
            """
            **Đề tài:** *Xây dựng hệ thống nhận diện giống loài chim bằng kỹ thuật phân lớp dựa trên thuật toán Random Forest.*

            - **Bộ dữ liệu:** **Caltech-UCSD Birds-200-2011 (CUB-200-2011)** — bộ dữ liệu chuẩn quốc tế cho bài toán phân lớp tinh (*Fine-Grained Image Classification*) gồm **200 loài chim hoang dã Bắc Mỹ** với **11.788 ảnh** kèm khung giới hạn (*Bounding Box*).
            - **Tiền xử lý:** Cắt vùng chứa chim theo Bounding Box (thêm biên đệm 5%) để loại bỏ nhiễu nền.
            - **So sánh 2 phương pháp trích xuất đặc trưng cho Random Forest:**
              1. **Đặc trưng cổ điển (552 chiều):** Màu sắc không gian (`HSV` + `CIE-Lab`), Kết cấu (`LBP`) và Hình dạng (`HOG` + `Hu Moments`).
              2. **Đặc trưng sâu (Deep Features — ConvNeXt-Tiny, 768 chiều + Shrinkage LDA):** Trích xuất vector biểu diễn ngữ nghĩa từ mạng CNN huấn luyện sẵn rồi phân lớp bằng **Random Forest (300 cây)** — nâng độ chính xác vượt trội trên cả 200 loài.
            - **Cơ chế cảnh báo ngoài tập dữ liệu (Out-of-Distribution — OOD):** Kết hợp khoảng cách Cosine tới 200 tâm lớp CUB-200-2011, độ tự tin phiếu bầu Random Forest và kiểm tra ngữ nghĩa ImageNet-1K giúp phát hiện ngay ảnh không thuộc 200 loài CUB (như vẹt Macaw, gà, công, động vật khác...).
            """
        )
    with col_right:
        if eda_stats:
            r1c1, r1c2 = st.columns(2)
            with r1c1:
                render_kpi("Tổng số ảnh", f"{eda_stats['total_images']:,}")
            with r1c2:
                render_kpi("Số loài chim", f"{eda_stats['num_classes']}")
            st.write("")
            r2c1, r2c2 = st.columns(2)
            with r2c1:
                render_kpi("Tập huấn luyện", f"{eda_stats['train_count']:,}")
            with r2c2:
                render_kpi("Tập kiểm thử", f"{eda_stats['test_count']:,}")
            st.write("")
            active_m = deep_metrics if deep_metrics else classic_metrics
            if active_m:
                r3c1, r3c2 = st.columns(2)
                with r3c1:
                    render_kpi("Top-1 Accuracy (RF)", f"{active_m['rf_metrics']['top1_accuracy']*100:.2f}%")
                with r3c2:
                    render_kpi("Top-5 Accuracy (RF)", f"{active_m['rf_metrics']['top5_accuracy']*100:.2f}%")

    if eda_stats:
        st.divider()
        st.subheader("2. Khám phá dữ liệu (EDA) — Phân bố ảnh theo 200 loài chim")
        per_class_df = pd.DataFrame(eda_stats["per_class_counts"])
        c1, c2 = st.columns([1.6, 1])
        with c1:
            fig_dist = px.histogram(
                per_class_df,
                x="total",
                nbins=20,
                title="Phân bố số lượng ảnh trên mỗi loài (200 loài)",
                labels={"total": "Số lượng ảnh / loài", "count": "Số loài"},
                color_discrete_sequence=["#1b6ca8"],
            )
            fig_dist.update_layout(height=340, margin=dict(l=20, r=20, t=45, b=30))
            st.plotly_chart(fig_dist, width="stretch")
        with c2:
            split_df = pd.DataFrame(
                {
                    "Tập dữ liệu": ["Train (Huấn luyện)", "Test (Kiểm thử)"],
                    "Số ảnh": [eda_stats["train_count"], eda_stats["test_count"]],
                }
            )
            fig_pie = px.pie(
                split_df,
                values="Số ảnh",
                names="Tập dữ liệu",
                title="Tỷ lệ phân chia Train / Test chuẩn CUB-200-2011",
                color_discrete_sequence=["#2a9d8f", "#e76f51"],
                hole=0.42,
            )
            fig_pie.update_layout(height=340, margin=dict(l=20, r=20, t=45, b=30))
            st.plotly_chart(fig_pie, width="stretch")

    if df_meta is not None:
        st.divider()
        st.subheader("3. Khám phá ảnh mẫu trong tập CUB-200-2011")
        species_list = sorted(df_meta["species_name"].unique().tolist())
        sel_col1, sel_col2 = st.columns([2, 1])
        with sel_col1:
            chosen_species = st.selectbox("Chọn loài chim để xem ảnh mẫu:", species_list, index=0)
        with sel_col2:
            show_bbox = st.checkbox("Hiển thị khung Bounding Box", value=True)

        subset = df_meta[df_meta["species_name"] == chosen_species].head(4)
        img_cols = st.columns(len(subset))
        for col, (_, row) in zip(img_cols, subset.iterrows()):
            try:
                img = load_image_rgb(row["full_path"])
                if show_bbox:
                    img = draw_bbox_on_image(
                        img,
                        (row["bbox_x"], row["bbox_y"], row["bbox_w"], row["bbox_h"]),
                    )
                split_label = "Train" if row["is_train"] == 1 else "Test"
                col.image(img, caption=f"ID #{row['image_id']} ({split_label})", width="stretch")
            except Exception:
                col.warning("Không đọc được ảnh mẫu.")


def render_predict_tab(
    deep_bundle: dict[str, Any] | None,
    classic_bundle: dict[str, Any] | None,
    eda_stats: dict[str, Any] | None,
    df_meta: pd.DataFrame | None,
    use_deep_mode: bool,
) -> None:
    st.subheader("🔍 Nhận diện giống loài chim bằng Random Forest")

    active_bundle = deep_bundle if use_deep_mode else classic_bundle
    if active_bundle is None:
        cmd = "python -m src.train_deep" if use_deep_mode else "python -m src.train"
        st.error(f"Chưa tìm thấy file mô hình tương ứng. Vui lòng chạy `{cmd}` trước.")
        return

    # Danh sách tra cứu 200 loài hỗ trợ
    with st.expander("📋 Tra cứu nhanh danh sách 200 loài chim có trong CUB-200-2011 (lưu ý: không có vẹt, gà, công...)"):
        query = st.text_input("Tìm tên loài chim (tiếng Anh, ví dụ: Cardinal, Blue Jay, Hummingbird, Kingfisher...):", "")
        all_species = active_bundle["class_names"]
        filtered = [s for s in all_species if query.lower() in s.lower()] if query.strip() else all_species
        st.caption(f"Tìm thấy **{len(filtered)} / {len(all_species)}** loài trong tập dữ liệu CUB-200-2011:")
        st.write(", ".join(filtered))

    mode = st.radio(
        "Chọn nguồn ảnh đầu vào:",
        ["Tải ảnh chim từ máy tính", "Chọn nhanh ảnh từ tập kiểm thử (Test CUB-200-2011)"],
        horizontal=True,
    )

    input_rgb: np.ndarray | None = None
    ground_truth: str | None = None

    if mode == "Tải ảnh chim từ máy tính":
        uploaded = st.file_uploader("Tải lên ảnh loài chim (JPG, JPEG, PNG)", type=["jpg", "jpeg", "png"])
        if uploaded is not None:
            pil_img = Image.open(uploaded).convert("RGB")
            use_crop = st.checkbox(
                "Bật khung cắt (Crop) vùng chứa chim để tăng độ chính xác",
                value=True,
                help="Mô hình được huấn luyện trên ảnh đã cắt theo Bounding Box để loại nền nhiễu.",
            )
            if use_crop:
                st.caption("Kéo khung hình chữ nhật bao quanh chú chim:")
                cropped_pil = st_cropper(pil_img, realtime_update=True, box_color="#10b981", aspect_ratio=None)
                input_rgb = np.array(cropped_pil.convert("RGB"))
            else:
                input_rgb = np.array(pil_img)
    else:
        if df_meta is None:
            st.warning("Không tìm thấy thư mục dữ liệu CUB-200-2011 để chọn ảnh mẫu.")
            return
        test_df = df_meta[df_meta["is_train"] == 0].reset_index(drop=True)
        c_sel1, c_sel2 = st.columns([2, 1])
        with c_sel1:
            species_opts = sorted(test_df["species_name"].unique().tolist())
            selected_sp = st.selectbox("Lọc theo loài trong tập Test:", species_opts, index=10)
        sp_rows = test_df[test_df["species_name"] == selected_sp].reset_index(drop=True)
        with c_sel2:
            img_idx = st.number_input(
                f"Chọn ảnh (0 - {len(sp_rows) - 1}):",
                min_value=0,
                max_value=max(0, len(sp_rows) - 1),
                value=0,
                step=1,
            )
        row = sp_rows.iloc[int(img_idx)]
        raw_rgb = load_image_rgb(row["full_path"])
        auto_bbox = (row["bbox_x"], row["bbox_y"], row["bbox_w"], row["bbox_h"])
        ground_truth = str(row["species_name"])

        use_bbox_crop = st.checkbox("Tự động cắt theo Bounding Box chuẩn của CUB-200-2011", value=True)
        input_rgb = crop_with_bbox(raw_rgb, auto_bbox) if use_bbox_crop else raw_rgb

    if input_rgb is None:
        st.info("Hãy tải một bức ảnh chim hoặc chọn ảnh từ tập Test để bắt đầu nhận diện.")
        return

    if use_deep_mode:
        extractor = load_deep_extractor()
        with st.spinner("Đang trích xuất Deep Features (ConvNeXt-Tiny), kiểm tra OOD và phân lớp Random Forest..."):
            top_preds, ood_info = predict_species_deep(input_rgb, active_bundle, extractor, top_k=5)
    else:
        with st.spinner("Đang trích xuất 552 đặc trưng cổ điển và phân lớp bằng Random Forest..."):
            top_preds, ood_info = predict_species_classic(input_rgb, active_bundle, top_k=5)

    best = top_preds[0]
    col_img, col_res = st.columns([1, 1.4])

    with col_img:
        st.image(input_rgb, caption="Ảnh vùng chim đưa vào mô hình", width="stretch")
        if ground_truth:
            matched_top1 = best["species_name"] == ground_truth
            matched_top5 = any(p["species_name"] == ground_truth for p in top_preds)
            if matched_top1:
                st.success(f"Nhãn thực tế: **{ground_truth}** — Dự đoán CHÍNH XÁC (Top-1)!")
            elif matched_top5:
                st.info(f"Nhãn thực tế: **{ground_truth}** — Nằm trong **Top-5** dự đoán!")
            else:
                st.warning(f"Nhãn thực tế: **{ground_truth}**")

        if use_deep_mode and "max_centroid_similarity" in ood_info:
            st.caption(
                f"Chỉ số OOD — Cosine Similarity với tâm lớp CUB gần nhất: "
                f"**{ood_info['max_centroid_similarity']:.3f}** (ngưỡng an toàn `{ood_info['sim_threshold']:.3f}`) | "
                f"Entropy: `{ood_info['rf_entropy_norm']:.3f}`"
            )

    with col_res:
        # Hiển thị cảnh báo OOD nếu ảnh không thuộc 200 loài CUB-200-2011
        if ood_info["severity"] == "ood":
            reasons_html = "<br/>".join(f"• {r}" for r in ood_info["reasons"])
            st.markdown(
                f"""
                <div class="ood-badge">
                    <strong>⚠️ CẢNH BÁO NGOÀI TẬP DỮ LIỆU (Out-of-Distribution)</strong><br/>
                    Ảnh này nhiều khả năng <strong>KHÔNG thuộc 200 loài chim trong tập CUB-200-2011</strong>.<br/>
                    {reasons_html}<br/>
                    <em>Gợi ý: Biểu đồ bên dưới chỉ là 5 loài gần nhất trong 200 loài CUB-200-2011 mang tính tham khảo.</em>
                </div>
                """,
                unsafe_allow_html=True,
            )
        elif ood_info["severity"] == "warning":
            reasons_html = "<br/>".join(f"• {r}" for r in ood_info["reasons"])
            st.markdown(
                f"""
                <div class="warn-badge">
                    <strong>⚠️ ĐỘ TIN CẬY THẤP</strong><br/>
                    {reasons_html}<br/>
                    <em>Hãy thử cắt khung (Crop) sát chú chim hơn, hoặc kiểm tra xem loài này có thuộc 200 loài CUB-200-2011 không.</em>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="pred-badge">
                    🏆 Loài chim dự đoán (Top-1): {best['species_name']}
                    <br/>Độ tin cậy (Random Forest): {best['probability']*100:.2f}%
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.write("")

        pred_df = pd.DataFrame(top_preds)
        pred_df["prob_pct"] = pred_df["probability"] * 100
        fig_bar = px.bar(
            pred_df.sort_values("prob_pct", ascending=True),
            x="prob_pct",
            y="species_name",
            orientation="h",
            text=pred_df.sort_values("prob_pct", ascending=True)["prob_pct"].map(lambda v: f"{v:.2f}%"),
            title="Top-5 giống loài chim gần nhất trong CUB-200-2011",
            labels={"prob_pct": "Xác suất (%)", "species_name": "Loài chim"},
            color="prob_pct",
            color_continuous_scale="Reds" if ood_info["severity"] == "ood" else "Tealgrn",
        )
        fig_bar.update_layout(height=300, showlegend=False, coloraxis_showscale=False, margin=dict(l=10, r=20, t=40, b=20))
        st.plotly_chart(fig_bar, width="stretch")

        if eda_stats and "representative_images" in eda_stats:
            rep_rel = eda_stats["representative_images"].get(str(best["label"]))
            if rep_rel:
                rep_path = IMAGES_DIR / rep_rel
                if rep_path.exists():
                    with st.expander(
                        f"📷 Xem ảnh mẫu đối chiếu của loài '{best['species_name']}'",
                        expanded=(ood_info["severity"] != "ood"),
                    ):
                        st.image(load_image_rgb(rep_path), caption=f"Ảnh mẫu CUB-200-2011: {best['species_name']}", width=280)

    with st.expander("🔬 Xem trực quan đặc trưng cổ điển (HSV, HOG, LBP) của ảnh này"):
        render_feature_visuals(input_rgb)


def render_evaluation_tab(
    deep_metrics: dict[str, Any] | None,
    classic_metrics: dict[str, Any] | None,
) -> None:
    st.subheader("📊 Đánh giá & So sánh hiệu năng mô hình trên toàn bộ 200 loài chim")

    available_views = []
    if deep_metrics is not None:
        available_views.append("Deep Features (ConvNeXt-Tiny) + Random Forest [Nâng cấp]")
    if classic_metrics is not None:
        available_views.append("Đặc trưng cổ điển (HSV+Lab+HOG+LBP, 552d) + Random Forest")

    if not available_views:
        st.error("Chưa có dữ liệu đánh giá.")
        return

    chosen_view = st.radio("Chọn bộ kết quả đánh giá chi tiết:", available_views, horizontal=True)
    metrics = deep_metrics if "Deep Features" in chosen_view else classic_metrics
    assert metrics is not None

    rf_m = metrics["rf_metrics"]
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi("Top-1 Accuracy", f"{rf_m['top1_accuracy']*100:.2f}%")
    with k2:
        render_kpi("Top-5 Accuracy", f"{rf_m['top5_accuracy']*100:.2f}%")
    with k3:
        render_kpi("Top-10 Accuracy", f"{rf_m['top10_accuracy']*100:.2f}%")
    with k4:
        render_kpi("OOB Score", f"{rf_m.get('oob_score', 0.0)*100:.2f}%")
    with k5:
        render_kpi("Macro F1-Score", f"{rf_m['macro_f1']*100:.2f}%")

    st.caption(
        f"Xác suất đoán ngẫu nhiên trên **200 loài chim** chỉ là `0.50%`. "
        f"Mô hình đang xem đạt **{rf_m['top1_accuracy']*100:.2f}% Top-1** (gấp **{rf_m['top1_accuracy']/0.005:.1f} lần** đoán ngẫu nhiên) "
        f"và **{rf_m['top5_accuracy']*100:.2f}% Top-5** trên tập kiểm thử chuẩn 5.794 ảnh."
    )

    st.divider()
    st.subheader("1. So sánh hiệu năng giữa các thuật toán & phương pháp đặc trưng")
    comp_df = pd.DataFrame(metrics["model_comparison"])
    display_comp = comp_df.copy()
    for col in ("top1_accuracy", "top5_accuracy", "top10_accuracy", "macro_precision", "macro_recall", "macro_f1"):
        display_comp[col] = (display_comp[col] * 100).round(2)

    cols_to_show = ["model_name", "top1_accuracy", "top5_accuracy", "top10_accuracy", "macro_f1", "train_seconds"]
    rename_map = {
        "model_name": "Mô hình",
        "top1_accuracy": "Top-1 (%)",
        "top5_accuracy": "Top-5 (%)",
        "top10_accuracy": "Top-10 (%)",
        "macro_f1": "Macro F1 (%)",
        "train_seconds": "Thời gian train (s)",
    }
    st.dataframe(
        display_comp[cols_to_show].rename(columns=rename_map),
        width="stretch",
        hide_index=True,
    )

    melted = display_comp.melt(
        id_vars="model_name",
        value_vars=["top1_accuracy", "top5_accuracy", "macro_f1"],
        var_name="Chỉ số",
        value_name="Giá trị (%)",
    )
    melted["Chỉ số"] = melted["Chỉ số"].replace(
        {"top1_accuracy": "Top-1 Accuracy", "top5_accuracy": "Top-5 Accuracy", "macro_f1": "Macro F1-Score"}
    )
    fig_comp = px.bar(
        melted,
        x="model_name",
        y="Giá trị (%)",
        color="Chỉ số",
        barmode="group",
        title="Biểu đồ so sánh hiệu năng giữa các mô hình",
        color_discrete_sequence=["#1b6ca8", "#2a9d8f", "#f4a261"],
    )
    fig_comp.update_layout(xaxis_title="", height=410, margin=dict(l=20, r=20, t=45, b=30))
    st.plotly_chart(fig_comp, width="stretch")

    st.divider()
    st.subheader("2. Ảnh hưởng của số lượng cây (n_estimators) đến Random Forest")
    curve_df = pd.DataFrame(metrics["learning_curve"])
    fig_curve = go.Figure()
    fig_curve.add_trace(
        go.Scatter(
            x=curve_df["n_estimators"],
            y=curve_df["top1_accuracy"] * 100,
            mode="lines+markers",
            name="Test Top-1 Accuracy (%)",
            line=dict(color="#1b6ca8", width=3),
        )
    )
    fig_curve.add_trace(
        go.Scatter(
            x=curve_df["n_estimators"],
            y=curve_df["oob_score"] * 100,
            mode="lines+markers",
            name="OOB Score (%)",
            line=dict(color="#e76f51", width=2.5, dash="dash"),
        )
    )
    fig_curve.add_trace(
        go.Scatter(
            x=curve_df["n_estimators"],
            y=curve_df["top5_accuracy"] * 100,
            mode="lines+markers",
            name="Test Top-5 Accuracy (%)",
            line=dict(color="#2a9d8f", width=3),
        )
    )
    fig_curve.update_layout(
        title="Đường cong hội tụ của Random Forest theo số lượng cây quyết định",
        xaxis_title="Số lượng cây (n_estimators)",
        yaxis_title="Độ chính xác (%)",
        height=370,
        margin=dict(l=20, r=20, t=45, b=30),
    )
    st.plotly_chart(fig_curve, width="stretch")

    st.divider()
    st.subheader("3. Phân tích theo loài & Các cặp loài hay nhầm lẫn")
    per_cls_df = pd.DataFrame(metrics["per_class_metrics"])
    per_cls_df["acc_pct"] = (per_cls_df["accuracy"] * 100).round(2)

    c_best, c_worst = st.columns(2)
    with c_best:
        best15 = per_cls_df.sort_values(["accuracy", "top5_accuracy"], ascending=False).head(15)
        fig_best = px.bar(
            best15.sort_values("acc_pct", ascending=True),
            x="acc_pct",
            y="species_name",
            orientation="h",
            title="Top 15 loài dễ nhận diện nhất (Top-1 %)",
            labels={"acc_pct": "Accuracy (%)", "species_name": ""},
            color_discrete_sequence=["#2a9d8f"],
        )
        fig_best.update_layout(height=420, margin=dict(l=10, r=10, t=45, b=20))
        st.plotly_chart(fig_best, width="stretch")
    with c_worst:
        worst15 = per_cls_df.sort_values(["accuracy", "top5_accuracy"], ascending=True).head(15)
        fig_worst = px.bar(
            worst15.sort_values("acc_pct", ascending=False),
            x="acc_pct",
            y="species_name",
            orientation="h",
            title="Top 15 loài khó nhận diện nhất (Top-1 %)",
            labels={"acc_pct": "Accuracy (%)", "species_name": ""},
            color_discrete_sequence=["#e76f51"],
        )
        fig_worst.update_layout(height=420, margin=dict(l=10, r=10, t=45, b=20))
        st.plotly_chart(fig_worst, width="stretch")

    st.markdown("**Top 10 cặp loài hay bị nhầm lẫn nhất:**")
    pairs_df = pd.DataFrame(metrics["top_confused_pairs"][:10])
    if not pairs_df.empty:
        st.dataframe(
            pairs_df.rename(
                columns={
                    "true_species": "Loài thực tế",
                    "pred_species": "Loài bị dự đoán nhầm",
                    "count": "Số lượt nhầm",
                }
            )[["Loài thực tế", "Loài bị dự đoán nhầm", "Số lượt nhầm"]],
            width="stretch",
            hide_index=True,
        )

    st.divider()
    st.subheader("4. Ma trận nhầm lẫn (Confusion Matrix) theo nhóm loài")
    cm = np.array(metrics["confusion_matrix"])
    class_names = metrics["class_names"]
    top10_default = per_cls_df.sort_values("accuracy", ascending=False)["species_name"].head(10).tolist()
    selected_species = st.multiselect(
        "Chọn từ 2 đến 20 loài để hiển thị Ma trận nhầm lẫn:",
        options=class_names,
        default=top10_default,
        key=f"cm_select_{chosen_view[:8]}",
    )
    if len(selected_species) >= 2:
        sel_idx = [class_names.index(s) for s in selected_species]
        sub_cm = cm[np.ix_(sel_idx, sel_idx)]
        fig_cm = px.imshow(
            sub_cm,
            x=selected_species,
            y=selected_species,
            text_auto=True,
            color_continuous_scale="Blues",
            labels=dict(x="Loài dự đoán", y="Loài thực tế", color="Số ảnh"),
            title=f"Confusion Matrix ({len(selected_species)} loài đã chọn)",
        )
        fig_cm.update_layout(height=520, margin=dict(l=20, r=20, t=45, b=20))
        st.plotly_chart(fig_cm, width="stretch")


def render_feature_tab(classic_metrics: dict[str, Any] | None, df_meta: pd.DataFrame | None) -> None:
    st.subheader("🧬 Phân tích tầm quan trọng đặc trưng (Random Forest Feature Importance)")
    if classic_metrics is None:
        st.error("Chưa có dữ liệu phân tích đặc trưng (`artifacts/evaluation_metrics.json`).")
        return

    group_df = pd.DataFrame(classic_metrics["feature_group_importance"])
    group_df["importance_pct"] = (group_df["total_importance"] * 100).round(2)

    c1, c2 = st.columns([1.2, 1])
    with c1:
        fig_grp = px.bar(
            group_df.sort_values("importance_pct", ascending=True),
            x="importance_pct",
            y="group",
            orientation="h",
            text=group_df.sort_values("importance_pct", ascending=True)["importance_pct"].map(lambda v: f"{v:.2f}%"),
            title="Tổng mức độ đóng góp theo từng nhóm đặc trưng cổ điển (%)",
            labels={"importance_pct": "Tỷ trọng đóng góp (%)", "group": "Nhóm đặc trưng"},
            color="importance_pct",
            color_continuous_scale="Viridis",
        )
        fig_grp.update_layout(height=380, coloraxis_showscale=False, margin=dict(l=10, r=20, t=45, b=20))
        st.plotly_chart(fig_grp, width="stretch")
    with c2:
        st.markdown("**Bảng thống kê chi tiết từng nhóm đặc trưng (552 chiều):**")
        st.dataframe(
            group_df.rename(
                columns={
                    "group": "Nhóm đặc trưng",
                    "feature_count": "Số chiều",
                    "importance_pct": "Tổng đóng góp (%)",
                    "mean_importance": "TB / đặc trưng",
                }
            )[["Nhóm đặc trưng", "Số chiều", "Tổng đóng góp (%)", "TB / đặc trưng"]],
            width="stretch",
            hide_index=True,
        )

    st.divider()
    top_f_df = pd.DataFrame(classic_metrics["top_features"][:20])
    fig_top = px.bar(
        top_f_df.sort_values("importance", ascending=True),
        x="importance",
        y="feature_name",
        color="group",
        orientation="h",
        title="Top 20 đặc trưng cổ điển quan trọng nhất theo chỉ số Gini Importance",
        labels={"importance": "Gini Importance", "feature_name": "Tên đặc trưng", "group": "Nhóm"},
    )
    fig_top.update_layout(height=520, margin=dict(l=10, r=20, t=45, b=20))
    st.plotly_chart(fig_top, width="stretch")

    if df_meta is not None:
        st.divider()
        st.subheader("Minh họa trực quan quy trình trích xuất đặc trưng trên ảnh CUB-200-2011")
        sample_species = st.selectbox(
            "Chọn loài chim để xem trích xuất đặc trưng:",
            sorted(df_meta["species_name"].unique().tolist()),
            key="feat_vis_species",
        )
        sample_row = df_meta[df_meta["species_name"] == sample_species].iloc[0]
        raw = load_image_rgb(sample_row["full_path"])
        cropped = crop_with_bbox(
            raw, (sample_row["bbox_x"], sample_row["bbox_y"], sample_row["bbox_w"], sample_row["bbox_h"])
        )
        render_feature_visuals(cropped)


def main() -> None:
    st.markdown(
        """
        <div class="hero-card">
            <h1>🐦 Hệ Thống Nhận Diện Giống Loài Chim — Random Forest</h1>
            <p>Đề tài Khai phá dữ liệu | Bộ dữ liệu CUB-200-2011 (200 loài chim) | Deep Features (ConvNeXt-Tiny) + Đặc trưng cổ điển + Cảnh báo OOD</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    deep_bundle = load_deep_bundle()
    classic_bundle = load_classic_bundle()
    deep_metrics = load_json_file(DEEP_METRICS_PATH)
    classic_metrics = load_json_file(METRICS_PATH)
    eda_stats = load_json_file(EDA_STATS_PATH)
    df_meta = load_metadata_cached()

    with st.sidebar:
        st.header("⚙️ Cấu hình mô hình")
        mode_options = []
        if deep_bundle is not None:
            mode_options.append("🚀 Deep Features (ConvNeXt-Tiny) + RF [Khuyên dùng]")
        if classic_bundle is not None:
            mode_options.append("🎨 Đặc trưng cổ điển (HSV+HOG+LBP) + RF")

        if mode_options:
            selected_mode = st.radio("Chọn bộ trích xuất đặc trưng:", mode_options, index=0)
            use_deep_mode = selected_mode.startswith("🚀")
        else:
            use_deep_mode = True
            st.warning("Chưa có mô hình nào được huấn luyện.")

        st.divider()
        st.header("📌 Chỉ số mô hình đang dùng")
        shown_m = deep_metrics if (use_deep_mode and deep_metrics) else classic_metrics
        if shown_m is not None:
            st.success("Trạng thái: **Sẵn sàng**")
            st.metric("Top-1 Accuracy", f"{shown_m['rf_metrics']['top1_accuracy']*100:.2f}%")
            st.metric("Top-5 Accuracy", f"{shown_m['rf_metrics']['top5_accuracy']*100:.2f}%")
            st.metric("Top-10 Accuracy", f"{shown_m['rf_metrics']['top10_accuracy']*100:.2f}%")
            if use_deep_mode:
                st.caption("Đã bật bộ bảo vệ phát hiện ảnh ngoài 200 loài (OOD Guard).")

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "🔍 Nhận diện loài chim",
            "🏠 Tổng quan & EDA",
            "📊 Đánh giá & So sánh mô hình",
            "🧬 Phân tích đặc trưng",
        ]
    )

    with tab1:
        render_predict_tab(deep_bundle, classic_bundle, eda_stats, df_meta, use_deep_mode)
    with tab2:
        render_overview_tab(eda_stats, deep_metrics, classic_metrics, df_meta)
    with tab3:
        render_evaluation_tab(deep_metrics, classic_metrics)
    with tab4:
        render_feature_tab(classic_metrics, df_meta)


if __name__ == "__main__":
    main()
