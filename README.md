# 🐦 Hệ Thống Nhận Diện Giống Loài Chim — Random Forest (CUB-200-2011)

Đề tài môn **Khai phá dữ liệu (Data Mining)**:  
> **Xây dựng hệ thống nhận diện giống loài chim bằng kỹ thuật phân lớp dựa trên thuật toán Random Forest** sử dụng bộ dữ liệu **Caltech-UCSD Birds-200-2011 (CUB-200-2011)** và giao diện web **Streamlit**.

---

## 1. Tổng quan hệ thống

- **Bộ dữ liệu:** [CUB-200-2011](https://data.caltech.edu/records/65de6-vp158) gồm **11.788 ảnh** thuộc **200 loài chim hoang dã Bắc Mỹ** (`5.994` ảnh huấn luyện / `5.794` ảnh kiểm thử theo phân chia chuẩn), kèm tọa độ khung giới hạn (*Bounding Box*).
- **Tiền xử lý ảnh:** Cắt vùng chứa chim theo Bounding Box (thêm biên đệm 5%) để loại bỏ nhiễu nền.
- **So sánh 2 phương pháp trích xuất đặc trưng cho Random Forest:**
  1. **Đặc trưng cổ điển (552 chiều):**
     - **Màu sắc không gian (HSV + CIE-Lab, 153 chiều):** Biểu đồ màu HSV toàn ảnh (`32`), lưới không gian 2×2 (`64`), vùng trung tâm 50% (`24`), cùng thống kê Color Moments trong không gian CIE-Lab (`33`).
     - **Kết cấu bề mặt (LBP, 68 chiều):** Local Binary Patterns đa tỷ lệ (`R=1`, `R=2`) và lưới 2×2.
     - **Hình dạng & biên cạnh (HOG + Hu Moments, 331 chiều):** Histogram of Oriented Gradients (`324`) và 7 bất biến hình dạng Hu (`7`).
  2. **Đặc trưng sâu (Deep Features — ConvNeXt-Tiny Pretrained, 768 chiều + Shrinkage LDA 199 chiều) [Khuyên dùng]:**
     - Sử dụng mạng `ConvNeXt-Tiny` (ImageNet-1K) làm bộ trích xuất đặc trưng cố định (Feature Extractor), chuẩn hóa L2, chiếu giảm chiều có giám sát bằng **Shrinkage LDA** (199 trục phân biệt lớp, chỉ fit trên tập Train) rồi phân lớp bằng **Random Forest (300 cây)**.
- **Bộ bảo vệ phát hiện ảnh ngoài tập dữ liệu (Out-of-Distribution — OOD Guard):**
  - Kết hợp **độ tương đồng Cosine tới 200 tâm lớp CUB-200-2011** (hiệu chuẩn theo phân vị 5% trên tập kiểm thử: ngưỡng `0.598`), **độ tự tin bầu chọn Random Forest** và **kiểm tra ngữ nghĩa ImageNet-1K** để cảnh báo ngay khi người dùng tải lên ảnh không thuộc 200 loài chim CUB (ví dụ: *Vẹt Macaw*, *Chim công*, *Gà*, *Cú mèo*, hoặc ảnh không phải chim).
- **Giao diện Streamlit (`app.py`):**
  - Chuyển đổi linh hoạt giữa chế độ **Deep Features + Random Forest** và **Đặc trưng cổ điển + Random Forest**.
  - **Nhận diện loài chim:** Tải ảnh từ máy (có cắt vùng chim tương tác với `streamlit-cropper`) hoặc chọn ảnh mẫu từ tập Test, cảnh báo OOD tức thời, ô tra cứu 200 loài hỗ trợ, Top-5 loài dự đoán kèm ảnh đối chiếu và biểu đồ HSV/HOG/LBP.
  - **Tổng quan & EDA**, **Đánh giá & So sánh mô hình**, **Phân tích đặc trưng (Feature Importance)**.

---

## 2. Cấu trúc thư mục

```text
.
├── app.py                          # Ứng dụng giao diện Streamlit (4 tab + OOD Guard)
├── config.py                       # Cấu hình đường dẫn, tham số đặc trưng & mô hình
├── requirements.txt                # Danh sách thư viện Python
├── src/
│   ├── download_data.py            # Tự động tải & giải nén bộ dữ liệu CUB-200-2011
│   ├── dataset.py                  # Đọc metadata, thống kê EDA, cắt ảnh theo Bounding Box
│   ├── features.py                 # Trích xuất 552 đặc trưng cổ điển (HSV/Lab + HOG + LBP + Hu)
│   ├── deep_features.py            # Trích xuất đặc trưng ConvNeXt-Tiny (768d) & bộ phát hiện OOD
│   ├── train.py                    # Huấn luyện & đánh giá Random Forest trên đặc trưng cổ điển
│   └── train_deep.py               # Huấn luyện & đánh giá Random Forest trên đặc trưng sâu + OOD
├── tests/
│   └── test_pipeline.py            # Kiểm thử đơn vị (pytest)
└── artifacts/
    ├── eda_stats.json              # Thống kê EDA
    ├── evaluation_metrics.json     # Kết quả thực nghiệm đặc trưng cổ điển
    └── deep_evaluation_metrics.json # Kết quả thực nghiệm đặc trưng sâu & so sánh tổng hợp
```

---

## 3. Hướng dẫn cài đặt và chạy

### Bước 1: Cài đặt thư viện
```bash
pip install -r requirements.txt
```

### Bước 2: Tải dữ liệu & Huấn luyện mô hình
```bash
# Huấn luyện mô hình đặc trưng cổ điển (HSV + Lab + HOG + LBP + Hu -> Random Forest)
python -m src.train

# Huấn luyện mô hình nâng cấp (ConvNeXt-Tiny Deep Features + Shrinkage LDA -> Random Forest + OOD)
python -m src.train_deep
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

## 4. Kết quả thực nghiệm trên toàn bộ 200 loài chim (5.794 ảnh Test)

*(Xác suất đoán ngẫu nhiên trên 200 loài chim chỉ là `0.50%` ở Top-1 và `2.50%` ở Top-5)*

| Mô hình | Đặc trưng | Top-1 Accuracy | Top-5 Accuracy | Top-10 Accuracy | Macro F1 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Decision Tree (CART) | Cổ điển (`552d`) | 3.95% | 5.97% | 8.53% | 3.91% |
| KNN (`k=7`) | Cổ điển (`552d`) | 7.92% | 20.85% | 25.53% | 8.17% |
| Extra Trees (`200` cây) | Cổ điển (`552d`) | 11.84% | 28.65% | 39.28% | 10.73% |
| Random Forest (`300` cây) | Cổ điển (`552d`) | 15.27% | 34.76% | 46.25% | 13.96% |
| Decision Tree (CART) | Deep (`ConvNeXt-Tiny`, `768d`) | 17.19% | 19.07% | 21.28% | 17.16% |
| Extra Trees (`200` cây) | Deep (`ConvNeXt-Tiny`, `768d`) | 54.95% | 82.02% | 89.09% | 54.09% |
| Random Forest (`300` cây) | Deep + PCA (`256d`) | 55.87% | 82.50% | 89.71% | 55.00% |
| KNN (`k=7`, Cosine) | Deep (`ConvNeXt-Tiny`, `768d`) | 56.51% | 80.95% | 83.05% | 56.45% |
| Random Forest (`300` cây) | Raw Deep (`768d`) | 57.15% | 83.83% | 90.52% | 56.24% |
| **Random Forest (`300` cây) [Chính]** | **Deep + Shrinkage LDA (`199d`)** | **64.34%** | **89.30%** | **94.27%** | **63.80%** |

**Đường cong hội tụ Random Forest (`Deep + Shrinkage LDA`):**
- `50` cây → Top-1: `52.73%` | Top-5: `78.86%` | OOB: `42.41%`
- `100` cây → Top-1: `58.60%` | Top-5: `84.54%` | OOB: `50.33%`
- `150` cây → Top-1: `61.68%` | Top-5: `86.81%` | OOB: `54.19%`
- `200` cây → Top-1: `62.37%` | Top-5: `88.40%` | OOB: `56.86%`
- `300` cây → Top-1: **`64.34%`** | Top-5: **`89.30%`** | OOB: **`59.96%`**
