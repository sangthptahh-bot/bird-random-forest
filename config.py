"""Cấu hình trung tâm cho hệ thống nhận diện giống loài chim (CUB-200-2011 + Random Forest)."""

from pathlib import Path

# Đường dẫn thư mục gốc dự án
BASE_DIR = Path(__file__).resolve().parent

# Đường dẫn dữ liệu
DATA_DIR = BASE_DIR / "data"
ARCHIVE_PATH = DATA_DIR / "CUB_200_2011.tgz"
CUB_DIR = DATA_DIR / "CUB_200_2011"
IMAGES_DIR = CUB_DIR / "images"
FEATURES_CACHE_PATH = DATA_DIR / "cub200_features.npz"
DEEP_FEATURES_CACHE_PATH = DATA_DIR / "cub200_convnext_features.npz"

# Đường dẫn lưu mô hình và kết quả đánh giá
ARTIFACTS_DIR = BASE_DIR / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "rf_cub200_model.joblib"
DEEP_MODEL_PATH = ARTIFACTS_DIR / "rf_cub200_deep_model.joblib"
METRICS_PATH = ARTIFACTS_DIR / "evaluation_metrics.json"
DEEP_METRICS_PATH = ARTIFACTS_DIR / "deep_evaluation_metrics.json"
EDA_STATS_PATH = ARTIFACTS_DIR / "eda_stats.json"

# URL tải bộ dữ liệu CUB-200-2011 (ưu tiên mirror tốc độ cao CDN, dự phòng CaltechDATA)
CUB_DOWNLOAD_URLS = [
    "https://huggingface.co/heatingma/pygmtools/resolve/main/CUB_200_2011.tgz",
    "https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz?download=1",
    "http://www.vision.caltech.edu/visipedia-data/CUB-200-2011/CUB_200_2011.tgz",
]

# Tham số tiền xử lý ảnh & trích xuất đặc trưng
IMAGE_SIZE = (128, 128)
HOG_IMAGE_SIZE = (64, 64)
BBOX_PADDING_RATIO = 0.05  # Mở rộng thêm 5% quanh bounding box để giữ biên cánh/mỏ

# Tham số mô hình Random Forest
RANDOM_STATE = 42
NUM_CLASSES = 200  # Toàn bộ 200 loài chim trong CUB-200-2011

RF_PARAMS = {
    "n_estimators": 300,
    "max_features": "sqrt",
    "min_samples_split": 2,
    "min_samples_leaf": 1,
    "oob_score": True,
    "n_jobs": -1,
    "random_state": RANDOM_STATE,
}
