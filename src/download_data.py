"""Tự động tải và giải nén bộ dữ liệu CUB-200-2011."""

from __future__ import annotations

import tarfile
from pathlib import Path

import requests
from tqdm import tqdm

from config import ARCHIVE_PATH, CUB_DIR, CUB_DOWNLOAD_URLS, DATA_DIR


def is_dataset_ready(cub_dir: Path = CUB_DIR) -> bool:
    """Kiểm tra xem bộ dữ liệu CUB-200-2011 đã đầy đủ hay chưa."""
    required_files = [
        cub_dir / "images.txt",
        cub_dir / "classes.txt",
        cub_dir / "image_class_labels.txt",
        cub_dir / "train_test_split.txt",
        cub_dir / "bounding_boxes.txt",
        cub_dir / "images",
    ]
    return all(p.exists() for p in required_files)


def download_file(urls: list[str], dest: Path, chunk_size: int = 1024 * 1024) -> Path:
    """Tải file từ danh sách URL dự phòng với thanh tiến trình."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    last_error: Exception | None = None

    for url in urls:
        print(f"[Download] Đang thử tải từ: {url}")
        try:
            with requests.get(url, stream=True, timeout=60, allow_redirects=True) as resp:
                resp.raise_for_status()
                content_type = resp.headers.get("Content-Type", "")
                total_size = int(resp.headers.get("Content-Length", 0))

                # Tránh lưu nhầm trang HTML lỗi thay vì file nén .tgz
                if "text/html" in content_type.lower():
                    raise ValueError(f"URL trả về HTML thay vì file nén ({content_type}).")

                # Kiểm tra nếu file đã tải hoàn chỉnh trước đó
                if dest.exists() and total_size > 0 and dest.stat().st_size == total_size:
                    print(f"[Download] File đã tồn tại và khớp dung lượng ({total_size / (1024**2):.1f} MB).")
                    return dest

                tmp_dest = dest.with_suffix(dest.suffix + ".part")
                with open(tmp_dest, "wb") as f, tqdm(
                    total=total_size,
                    unit="B",
                    unit_scale=True,
                    unit_divisor=1024,
                    desc="CUB_200_2011.tgz",
                ) as pbar:
                    for chunk in resp.iter_content(chunk_size=chunk_size):
                        if chunk:
                            f.write(chunk)
                            pbar.update(len(chunk))

                tmp_dest.replace(dest)
                print(f"[Download] Tải thành công: {dest} ({dest.stat().st_size / (1024**2):.1f} MB)")
                return dest
        except Exception as exc:
            print(f"[Download] Không tải được từ {url}: {exc}")
            last_error = exc

    raise RuntimeError(f"Không thể tải bộ dữ liệu CUB-200-2011 từ tất cả mirror. Lỗi cuối: {last_error}")


def extract_archive(archive_path: Path, extract_to: Path) -> None:
    """Giải nén file .tgz an toàn."""
    print(f"[Extract] Đang giải nén {archive_path.name} vào {extract_to} ...")
    with tarfile.open(archive_path, "r:gz") as tar:
        members = tar.getmembers()
        for member in tqdm(members, desc="Extracting", unit="file"):
            # Ngăn path traversal
            member_path = (extract_to / member.name).resolve()
            if not str(member_path).startswith(str(extract_to.resolve())):
                raise ValueError(f"Phát hiện đường dẫn không an toàn trong file nén: {member.name}")
            tar.extract(member, path=extract_to)
    print("[Extract] Giải nén hoàn tất!")


def ensure_dataset(keep_archive: bool = False) -> Path:
    """Đảm bảo CUB-200-2011 đã sẵn sàng trong thư mục data/CUB_200_2011."""
    if is_dataset_ready(CUB_DIR):
        print(f"[Dataset] CUB-200-2011 đã sẵn sàng tại: {CUB_DIR}")
        return CUB_DIR

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not ARCHIVE_PATH.exists():
        download_file(CUB_DOWNLOAD_URLS, ARCHIVE_PATH)

    extract_archive(ARCHIVE_PATH, DATA_DIR)

    if not is_dataset_ready(CUB_DIR):
        raise RuntimeError(f"Giải nén xong nhưng không tìm thấy cấu trúc chuẩn tại {CUB_DIR}")

    if not keep_archive and ARCHIVE_PATH.exists():
        ARCHIVE_PATH.unlink()
        print("[Dataset] Đã xóa file nén tạm để tiết kiệm dung lượng ổ đĩa.")

    return CUB_DIR


if __name__ == "__main__":
    ensure_dataset(keep_archive=False)
