# 🐦 Hệ Thống Nhận Diện Giống Loài Chim — Random Forest (CUB-200-2011)

Đề tài môn **Khai phá dữ liệu (Data Mining)**:  
> **Xây dựng hệ thống nhận diện giống loài chim bằng kỹ thuật phân lớp dựa trên thuật toán Random Forest** sử dụng bộ dữ liệu **Caltech-UCSD Birds-200-2011 (CUB-200-2011)** và giao diện web **Streamlit**.

---

## 1. Tổng quan hệ thống

- **Bộ dữ liệu:** [CUB-200-2011](https://data.caltech.edu/records/65de6-vp158) gồm **11.788 ảnh** thuộc **200 loài chim** (5.994 ảnh huấn luyện / 5.794 ảnh kiểm thử theo phân chia chuẩn), kèm tọa độ khung giới hạn (*Bounding Box*).
- **Tiền xử lý ảnh:** Cắt vùng chứa chim theo Bounding Box (thêm biên đệm 5%) để loại bỏ nhiễu nền và chuẩn hóa kích thước `128×128`.
- **Trích xuất đặc trưng cổ điển (552 chiều):**
  - **Màu sắc không gian (HSV + CIE-Lab, 153 chiều):** Biểu đồ màu HSV toàn ảnh (`32`), lưới không gian 2×2 (`64`), vùng trung tâm 50% (`24`), cùng các thống kê Color Moments trong không gian CIE-Lab (`33`).
  - **Kết cấu bề mặt (LBP, 68 chiều):** Local Binary Patterns đa tỷ lệ (`R=1`, `R=2`) và lưới 2×2 mô tả hoa văn lông chim.
  - **Hình dạng & biên cạnh (HOG + Hu Moments, 331 chiều):** Histogram of Oriented Gradients (`324`) và 7 bất biến hình dạng Hu (`7`).
- **Thuật toán phân lớp:** **Random Forest** (`n_estimators=300`, `max_features='sqrt'`, `oob_score=True`), đối chiếu thực nghiệm với **Decision Tree (CART)**, **K-Nearest Neighbors (k=7)** và **Extra Trees**.
- **Giao diện Streamlit (`app.py`):**
  - **Nhận diện loài chim:** Tải ảnh từ máy (hỗ trợ cắt vùng chim tương tác với `streamlit-cropper`) hoặc chọn ảnh mẫu từ tập Test, hiển thị Top-5 loài dự đoán, ảnh mẫu đối chiếu và biểu đồ trực quan HSV / HOG / LBP.
  - **Tổng quan & EDA:** Thống kê phân bố ảnh theo 200 loài, tỷ lệ Train/Test, xem ảnh mẫu kèm Bounding Box.
  - **Đánh giá & So sánh mô hình:** Bảng so sánh thuật toán, đường cong hội tụ theo số lượng cây (`n_estimators`), Top 15 loài dễ/khó nhận diện nhất, các cặp loài hay nhầm lẫn và Confusion Matrix tương tác.
  - **Phân tích đặc trưng:** Đóng góp theo nhóm đặc trưng và Top 20 đặc trưng quan trọng nhất (Gini Importance).

---

## 2. Cấu trúc thư mục

```text
.
├── app.py                     # Ứng dụng giao diện Streamlit
├── config.py                  # Cấu hình đường dẫn, tham số đặc trưng & Random Forest
├── requirements.txt           # Danh sách thư viện Python
├── src/
│   ├── download_data.py       # Tự động tải & giải nén bộ dữ liệu CUB-200-2011
│   ├── dataset.py             # Đọc metadata, thống kê EDA, cắt ảnh theo Bounding Box
│   ├── features.py            # Trích xuất 552 đặc trưng (HSV/Lab + HOG + LBP + Hu)
│   └── train.py               # Huấn luyện, so sánh baseline, đánh giá & lưu mô hình
├── tests/
│   └── test_pipeline.py       # Kiểm thử đơn vị (pytest)
└── artifacts/
    ├── eda_stats.json         # Thống kê EDA
    └── evaluation_metrics.json # Kết quả đánh giá & so sánh mô hình
```

---

## 3. Hướng dẫn cài đặt và chạy

### Bước 1: Cài đặt thư viện
```bash
pip install -r requirements.txt
```

### Bước 2: Tải dữ liệu & Huấn luyện mô hình
```bash
python -m src.train
```
Lệnh trên sẽ tự động:
1. Tải và giải nén `CUB_200_2011` (~1.07 GB) vào thư mục `data/CUB_200_2011/`.
2. Trích xuất 552 đặc trưng cho toàn bộ 11.788 ảnh và lưu cache tại `data/cub200_features.npz`.
3. Huấn luyện mô hình **Random Forest (300 cây)** cùng các mô hình đối chiếu (*Decision Tree*, *KNN*, *Extra Trees*).
4. Lưu mô hình tại `artifacts/rf_cub200_model.joblib` và báo cáo kết quả tại `artifacts/evaluation_metrics.json`.

### Bước 3: Chạy giao diện Streamlit
```bash
streamlit run app.py
```

### Bước 4: Chạy kiểm thử đơn vị
```bash
pytest -v
```

---

## 4. Kết quả thực nghiệm trên toàn bộ 200 loài chim (CUB-200-2011)

Đánh giá trên tập kiểm thử chuẩn gồm **5.794 ảnh** (200 loài, xác suất đoán ngẫu nhiên Top-1 là `0.50%`):

| Mô hình | Top-1 Accuracy | Top-5 Accuracy | Top-10 Accuracy | Macro F1-Score | Thời gian huấn luyện |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Decision Tree (CART) | 3.95% | 5.97% | 8.53% | 3.91% | 34.1s |
| K-Nearest Neighbors (`k=7`) | 7.92% | 20.85% | 25.53% | 8.17% | 0.0s |
| Extra Trees (`200` cây) | 11.84% | 28.65% | 39.28% | 10.73% | 3.7s |
| **Random Forest (`300` cây) [Chính]** | **15.27%** | **34.76%** | **46.25%** | **13.96%** | **52.1s** |

**Đường cong hội tụ theo số lượng cây của Random Forest:**
- `50` cây → Top-1: `8.99%` | Top-5: `22.18%` | OOB: `5.39%`
- `100` cây → Top-1: `11.22%` | Top-5: `27.99%` | OOB: `7.44%`
- `150` cây → Top-1: `12.75%` | Top-5: `30.57%` | OOB: `8.63%`
- `200` cây → Top-1: `13.81%` | Top-5: `32.29%` | OOB: `9.48%`
- `300` cây → Top-1: `15.27%` | Top-5: `34.76%` | OOB: `10.59%`

**Nhận xét:** Random Forest vượt trội gần **3,9 lần** so với một cây quyết định đơn lẻ (CART) và gấp **30,5 lần** đoán ngẫu nhiên nhờ cơ chế Bagging + chọn ngẫu nhiên tập con đặc trưng (`max_features='sqrt'`) giúp giảm phương sai mạnh mẽ trên không gian 552 đặc trưng.

