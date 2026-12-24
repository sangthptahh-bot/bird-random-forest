# 🐦 Hệ Thống Nhận Diện Giống Loài Chim — Random Forest (CUB-200-2011)

Đề tài môn **Khai phá dữ liệu (Data Mining)** (thuần cổ điển — **không sử dụng Deep Learning**):  
> **Xây dựng hệ thống nhận diện giống loài chim bằng kỹ thuật phân lớp dựa trên thuật toán Random Forest** sử dụng bộ dữ liệu **Caltech-UCSD Birds-200-2011 (CUB-200-2011)** chia **Stratified Train/Test 80/20** và giao diện web **Streamlit**.

---

## 1. Tổng quan hệ thống

- **Bộ dữ liệu:** [CUB-200-2011](https://data.caltech.edu/records/65de6-vp158) gồm **11.788 ảnh** thuộc **200 loài chim hoang dã Bắc Mỹ**, kèm tọa độ khung giới hạn (*Bounding Box*).
- **Chiến lược chia dữ liệu:** **Stratified 80% Train / 20% Test** (`9.430` ảnh huấn luyện / `2.358` ảnh kiểm thử, giữ cân bằng tỷ lệ trên tất cả 200 loài).
- **Tiền xử lý ảnh:** Cắt vùng chứa chim theo Bounding Box (thêm biên đệm 5%) để loại bỏ nhiễu nền và chuẩn hóa kích thước `128×128`.
- **Trích xuất đặc trưng cổ điển (552 chiều):**
  - **Màu sắc không gian (HSV + CIE-Lab, 153 chiều):** Biểu đồ màu HSV toàn ảnh (`32`), lưới không gian 2×2 (`64`), vùng trung tâm 50% (`24`), cùng thống kê Color Moments trong không gian CIE-Lab (`33`).
  - **Kết cấu bề mặt (LBP, 68 chiều):** Local Binary Patterns đa tỷ lệ (`R=1`, `R=2`) và lưới 2×2 mô tả hoa văn lông chim.
  - **Hình dạng & biên cạnh (HOG + Hu Moments, 331 chiều):** Histogram of Oriented Gradients (`324`) và 7 bất biến hình dạng Hu (`7`).
- **Thuật toán phân lớp chính:** **Random Forest** (`n_estimators=300`, `max_features='sqrt'`, `oob_score=True`), đối chiếu thực nghiệm với **Decision Tree (CART)**, **K-Nearest Neighbors (`k=7`)** và **Extra Trees**.
- **Bộ cảnh báo ảnh ngoài 200 loài chim (OOD Guard thuần cổ điển — `src/ood_detector.py`):**
  - **5-NN Cosine Distance** (phát hiện ngoại lai theo khoảng cách trong không gian 552 đặc trưng chuẩn hóa, hiệu chuẩn phân vị 95% = `0.5989` và 98% = `0.6172`).
  - **Mahalanobis Distance (Ledoit-Wolf)** (phát hiện ngoại lai thống kê, phân vị 98% = `34.04`).
  - **Random Forest Uncertainty** (độ tin cậy bầu chọn cực đại và Shannon Entropy chuẩn hóa trên 200 lớp).
- **Giao diện Streamlit (`app.py`):** 4 tab tương tác (*Nhận diện loài chim* kèm cắt vùng chim bằng `streamlit-cropper`, cảnh báo OOD và ô tra cứu 200 loài; *Tổng quan & EDA*; *Đánh giá & So sánh mô hình*; *Phân tích đặc trưng*).

---

## 2. Cấu trúc thư mục

```text
.
├── app.py                      # Ứng dụng giao diện Streamlit (4 tab + OOD Guard cổ điển)
├── config.py                   # Cấu hình đường dẫn, tỷ lệ 80/20, tham số đặc trưng & Random Forest
├── requirements.txt            # Danh sách thư viện Python (thuần scikit-learn / OpenCV / Streamlit)
├── src/
│   ├── download_data.py        # Tự động tải & giải nén bộ dữ liệu CUB-200-2011
│   ├── dataset.py              # Đọc metadata, chia Stratified 80/20, thống kê EDA, cắt Bounding Box
│   ├── features.py             # Trích xuất 552 đặc trưng cổ điển (HSV/Lab + HOG + LBP + Hu)
│   ├── ood_detector.py         # Bộ phát hiện ảnh ngoài 200 loài thuần cổ điển (5-NN + Mahalanobis + Entropy)
│   └── train.py                # Huấn luyện, hiệu chuẩn OOD, so sánh baseline & lưu mô hình
├── tests/
│   └── test_pipeline.py        # Kiểm thử đơn vị (pytest)
└── artifacts/
    ├── eda_stats.json          # Thống kê EDA (80/20)
    └── evaluation_metrics.json # Kết quả đánh giá & so sánh mô hình (80/20)
```

---

## 3. Hướng dẫn cài đặt và chạy

### Bước 1: Cài đặt thư viện
```bash
pip install -r requirements.txt
```

### Bước 2: Tải dữ liệu & Huấn luyện mô hình (80/20)
```bash
python -m src.train
```

### Bước 3: Chạy giao diện Streamlit
```bash
streamlit run app.py
```

### Bước 4: Chạy kiểm thử đơn vị
```bash
pytest -v
```

---

## 4. Kết quả thực nghiệm trên toàn bộ 200 loài chim (Stratified 80/20 — 2.358 ảnh Test)

*(Xác suất đoán ngẫu nhiên trên 200 loài chỉ là `0.50%` ở Top-1 và `2.50%` ở Top-5)*

| Mô hình | Top-1 Accuracy | Top-5 Accuracy | Top-10 Accuracy | Macro F1-Score | Thời gian train |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Decision Tree (CART) | 4.79% | 6.66% | 9.03% | 4.61% | 91.8s |
| K-Nearest Neighbors (`k=7`) | 9.08% | 22.09% | 26.97% | 9.13% | 0.1s |
| Extra Trees (`200` cây) | 14.25% | 32.23% | 42.88% | 12.96% | 7.8s |
| **Random Forest (`300` cây) [Chính]** | **18.24%** | **38.93%** | **51.36%** | **16.62%** | **102.6s** |

**Đường cong hội tụ theo số lượng cây của Random Forest (80/20):**
- `50` cây → Top-1: `10.69%` | Top-5: `25.02%` | OOB: `6.62%`
- `100` cây → Top-1: `13.91%` | Top-5: `30.45%` | OOB: `8.99%`
- `150` cây → Top-1: `15.31%` | Top-5: `35.58%` | OOB: `10.46%`
- `200` cây → Top-1: `16.79%` | Top-5: `36.64%` | OOB: `11.48%`
- `300` cây → Top-1: **`18.24%`** | Top-5: **`38.93%`** | OOB: **`13.22%`**
