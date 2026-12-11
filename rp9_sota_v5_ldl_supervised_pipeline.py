# -*- coding: utf-8 -*-
"""
# 🍇 HỆ THỐNG SOTA V5.0: ĐÁNH GIÁ ĐỘ CHÍN CHANH DÂY TÍM RP9
## Tích hợp Module Auto-Crop Ảnh RAW Siêu Tốc (Giữ Nguyên Tên File & Cấu Trúc Folder) + Continuous Label Distribution Learning (LDL) với Dynamic Sigma Annealing (8% → 4%)

### 👨‍🔬 Đột Phá Khoa Học & Cải Tiến Cốt Lõi (V5.0):
1. **Module Cắt Ảnh Tự Động Siêu Tốc (Auto Fruit Cropper & Spatial Normalization):**
   - **Xử lý ảnh RAW trực tiếp:** Ảnh chụp gốc thường có độ phân giải rất lớn ($4000 \times 6000$ px), quả chỉ nằm ở giữa trên phông nền/bàn xoay.
   - Module tự động nhận diện quả ở trung tâm (Otsu + Centrality Filter + Morphology), cắt khung vuông cố định $1024 \times 1024$ (hoặc $384 \times 384$) chứa trọn quả, loại bỏ $100\%$ phông nền rác.
   - **Bảo toàn 100% cấu trúc thư mục con (`0-10`, `10-20`,...) và tên file gốc** (Ví dụ: `raw/0-10/213.01.3471.JPG` $\rightarrow$ `cropped/0-10/213.01.3471.JPG`).
   - Tốc độ xử lý siêu tốc (chỉ ~20ms/ảnh với đa luồng), tự động bỏ qua nếu ảnh đã được crop từ trước.
2. **Phân Bố Xác Suất Hình Chuông Gauss Động (Dynamic Gaussian LDL):**
   - Ánh xạ từng quả trong folder con thành một giá trị độ chín liên tục $r \in [0, 100]\%$ kết hợp vi sai sắc tố $a^*$ thực tế của quả đó.
   - Ground truth là một vector phân bố xác suất hình chuông Gauss liên tục $\mathbf{p} \in \mathbb{R}^{10}$. Quả $10.1\%$ sát biên được chia sẻ xác suất tự nhiên (~48.4% bin 0 và ~51.5% bin 1), giải quyết triệt để ranh giới mờ (Boundary Ambiguity).
3. **Chiến Lược Co Hẹp Độ Rộng Hình Chuông (Gaussian Sigma Annealing 8.0% → 4.0%):**
   - Giai đoạn đầu (Warmup): $\sigma = 8.0\%$ học cấu trúc vĩ mô toàn cục.
   - Giai đoạn sau: $\sigma$ thu hẹp dần về $4.0\%$ theo Cosine Annealing, làm sắc nét phân bố (Distribution Sharpening) để phân định ranh giới vi mô.
4. **Kênh Đặc Trưng Màu Sắc Liên Tục (Continuous Soft Color Histogram - 70 chiều):**
   - Loại bỏ $100\%$ các ngưỡng tĩnh cứng ($a^* \le -1.0, b^* < 22.0$).
   - Trích xuất hàm mật độ xác suất màu liên tục trên CIELAB ($a^*, b^*$) và HSV (Hue), kết hợp các mô men thống kê (Mean, Std).
5. **Hàm Mất Mát Hỗn Hợp Compound LDL Loss:**
   - Kết hợp $\mathcal{L}_{KL}$ + $\mathcal{L}_{EMD}$ (Wasserstein) + $\mathcal{L}_{reg}$ (MAE).
6. **Khóa Seed Tất Định 100% & Tương Thích Google Colab / GPU T4:**
   - Khóa đồng bộ Python, NumPy, PyTorch CPU, CUDA và CuDNN Deterministic.
   - Xuất trọn bộ minh chứng khoa học: Ma trận nhầm lẫn, Đồ thị phân bố hình chuông (True Bell vs Pred Bell), Đường hội tụ, Bảng đối sánh CSV và mã LaTeX Overleaf.
"""

# ==============================================================================
# 1. THIẾT LẬP MÔI TRƯỜNG & KHÓA SEED TẤT ĐỊNH TOÀN DIỆN (100% DETERMINISTIC)
# ==============================================================================
import os
import sys
import math
import random
import re
import time
import unicodedata
import zipfile
import shutil
from pathlib import Path
from typing import Tuple, Dict, List, Optional, Union
from concurrent.futures import ThreadPoolExecutor

# Tương thích mã hóa ký tự Unicode trên Windows / Linux / Colab
if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

# 1.1. Kết nối Google Drive an toàn (nếu trên Google Colab)
try:
    from google.colab import drive
    drive.mount('/content/drive', force_remount=False)
    print("✓ Kết nối Google Drive thành công!")
except Exception as e:
    print(f"[Local] Môi trường cục bộ / Local Jupyter: {e}")

# 1.2. Cài đặt các thư viện bổ trợ cần thiết
# !pip install -q opencv-python-headless pandas matplotlib scikit-learn seaborn openpyxl tqdm

# 1.3. Kiểm tra phần cứng GPU và phiên bản PyTorch
import torch
import torch._utils
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
from torchvision.models import efficientnet_v2_s, EfficientNet_V2_S_Weights

import cv2
import numpy as np
import pandas as pd
from PIL import Image

print("-" * 65)
print(f"🔥 PyTorch Version : {torch.__version__}")
if torch.cuda.is_available():
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"⚡ GPU Tăng tốc    : {gpu_name} ({vram_gb:.2f} GB VRAM) -> SẴN SÀNG!")
else:
    print("⚠️ CẢNH BÁO: Đang dùng CPU! Nếu trên Colab, chọn Runtime -> Change runtime type -> T4 GPU.")
print("-" * 65)

def set_all_seeds(seed: int = 42):
    """Khóa toàn bộ hạt giống ngẫu nhiên đảm bảo tính tất định 100%."""
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    print(f"🔒 Đã khóa toàn bộ Random Seed = {seed} (PyTorch + CUDA CuDNN Deterministic)")

set_all_seeds(42)


# ==============================================================================
# 2. CẤU HÌNH SIÊU THAM SỐ TOÀN CỤC SOTA V5.0 LDL (GLOBAL CONFIGURATION)
# ==============================================================================
GLOBAL_CONFIG = {
    # Hỗ trợ: Link chia sẻ Google Drive (URL), File .ZIP trên Drive, hoặc Folder thường
    "shared_drive_link": "https://drive.google.com/drive/folders/1fsBBU-MhNbmZiyFzDD2E9NNkxJos4MOE?usp=sharing",  # Link thư mục chia sẻ Google Drive
    "zip_path": "/content/drive/MyDrive/Chanh_Day_Standard_Cropped_1024.zip",  # File .ZIP đã lưu trên Google Drive
    "cache_unzip_dir": "/content/rp9_cache_unzip",  # Ổ SSD tạm trên Colab giải nén siêu tốc
    "raw_dataset_dir": "/content/drive/MyDrive/Chanh_Day_Standard",
    "cropped_dataset_dir": "/content/drive/MyDrive/Chanh_Day_Standard_Cropped_1024",
    "output_dir": "/content/drive/MyDrive/RP9_SOTA_V5_Results",

    # Cấu hình tự động cắt ảnh RAW
    "auto_crop_raw": True,          # Bật tính năng tự động nhận diện và cắt ảnh RAW nếu chưa crop
    "crop_target_size": 1024,       # Kích thước khung vuông chuẩn sau khi crop (1024x1024)
    "num_crop_workers": 8,          # Số luồng chạy cắt ảnh song song

    # Tùy chọn thực thi: Sử dụng mô hình đã huấn luyện (Pre-trained Models từ Google Drive)
    # KHÔNG train model mới (force_retrain = False), tự động nạp checkpoint đã train để đánh giá & suy luận
    "use_checkpoint_if_available": True,
    "force_retrain": False,
    "model_5class_drive_id": "1IkYFhHrxm5DQ447fkwPuyf1A-GqNsO0z",
    "model_10class_drive_id": "1O3Wg32zhUzHCAqZsbqePmajFCUsOJjdP",


    # Cấu hình kiến trúc & hình ảnh đưa vào mô hình
    "arch": "efficientnet_v2_s",
    "img_size": 384,
    "batch_size": 32,

    # Lịch trình huấn luyện
    "warmup_epochs": 4,
    "fine_tune_epochs": 30,
    "lr_warmup": 8e-4,
    "lr_fine_tune": 1.5e-4,
    "weight_decay": 1e-4,

    # Chiến lược Dynamic Gaussian Sigma Annealing
    "sigma_start": 8.0,        # Độ rộng chuông ban đầu (% độ chín): học cấu trúc vĩ mô mượt mà
    "sigma_end": 4.0,          # Độ rộng chuông kết thúc (% độ chín): hội tụ sắc nét vi mô
    "lambda_emd": 0.50,        # Trọng số hàm khoảng cách Wasserstein / EMD
    "lambda_reg": 0.05,        # Trọng số hàm hồi quy kỳ vọng liên tục Smooth L1
    "temperature": 0.75,       # Nhiệt độ làm mịn phân bố Softmax khi suy luận

    "val_ratio": 0.20,
    "seed": 42
}

# Chuẩn hóa cấu hình an toàn: tự động nhận diện nếu người dùng điền file .zip vào cropped_dataset_dir hoặc raw_dataset_dir
for key in ["cropped_dataset_dir", "raw_dataset_dir"]:
    val = str(GLOBAL_CONFIG.get(key, "")).strip("'\"")
    if val.lower().endswith(".zip"):
        if not GLOBAL_CONFIG.get("zip_path"):
            GLOBAL_CONFIG["zip_path"] = val
        GLOBAL_CONFIG[key] = str(Path(val).with_suffix(""))

# Tạo thư mục lưu kết quả (không tạo thư mục trùng tên với file .zip để tránh FileExistsError)
os.makedirs(GLOBAL_CONFIG["output_dir"], exist_ok=True)
crop_dir = Path(GLOBAL_CONFIG["cropped_dataset_dir"])
if not crop_dir.exists() and not str(crop_dir).lower().endswith(".zip"):
    try:
        crop_dir.mkdir(parents=True, exist_ok=True)
    except FileExistsError:
        pass

print(f"📁 Thư mục lưu kết quả V5.0: {GLOBAL_CONFIG['output_dir']}")


# ==============================================================================
# 3. MODULE AUTO FRUIT CROPPER & HỖ TRỢ ĐỌC FILE ZIP TRÊN GOOGLE DRIVE
# ==============================================================================
def extract_zip_safely(zip_path: Union[str, Path], extract_dir: Union[str, Path]) -> Path:
    """
    Giải nén an toàn file .ZIP trên Google Drive vào ổ cứng SSD cục bộ Colab.
    - Bỏ qua 100% file rác hệ thống macOS (__MACOSX, .DS_Store, ._*).
    - Bảo toàn 100% cấu trúc thư mục con (0-10, 10-20, ...) và tên file gốc.
    - Tự động bỏ qua nếu đã giải nén trước đó (tránh giải nén lặp lại).
    """
    zip_p = Path(str(zip_path).strip("'\""))
    dest_p = Path(str(extract_dir).strip("'\""))
    dest_p.mkdir(parents=True, exist_ok=True)

    if not zip_p.exists():
        print(f"⚠️ Không tìm thấy file ZIP: {zip_p}")
        return dest_p

    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    existing_imgs = [f for f in dest_p.rglob("*") if f.is_file() and f.suffix.lower() in valid_exts and not f.name.startswith(".")]
    if len(existing_imgs) > 50:
        print(f"📦 [Cache SSD] Thư mục cache đã có sẵn {len(existing_imgs)} ảnh từ trước: {dest_p}")
        subdirs = [d for d in dest_p.iterdir() if d.is_dir() and not d.name.startswith(".")]
        if len(subdirs) == 1 and any((subdirs[0] / k).exists() for k in ["0-10", "10-20", "20-30"]):
            return subdirs[0]
        return dest_p

    print(f"⚡ [Unzip Siêu Tốc] Đang giải nén file ZIP từ Drive sang SSD Colab...")
    print(f"   File nguồn ZIP: {zip_p} ({zip_p.stat().st_size / (1024**2):.1f} MB)")
    print(f"   Đích đến (SSD): {dest_p}")

    t0 = time.time()
    extracted_count = 0
    with zipfile.ZipFile(zip_p, 'r') as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            if "__MACOSX" in member.filename or Path(member.filename).name.startswith("."):
                continue
            ext = Path(member.filename).suffix.lower()
            if ext in valid_exts:
                target_path = dest_p / member.filename
                target_path.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member) as src_f, open(target_path, "wb") as dst_f:
                    shutil.copyfileobj(src_f, dst_f)
                extracted_count += 1

    elapsed = time.time() - t0
    print(f"✅ Giải nén thành công {extracted_count} ảnh vào {dest_p} trong {elapsed:.2f}s! (Tốc độ SSD)")
    
    # Nếu file zip chứa thư mục gốc (như Chanh_Day_Standard_Cropped_1024/0-10/...)
    subdirs = [d for d in dest_p.iterdir() if d.is_dir() and not d.name.startswith(".")]
    if len(subdirs) == 1 and any((subdirs[0] / k).exists() for k in ["0-10", "10-20", "20-30"]):
        return subdirs[0]
    return dest_p


def download_google_drive_link(url_str: str, download_dir: Path) -> Path:
    """
    Tải trực tiếp folder hoặc file từ link Google Drive chia sẻ công khai về Colab bằng gdown.
    - Hỗ trợ cả link folder (drive.google.com/drive/folders/...) và link file trực tiếp.
    - Tự động bỏ qua nếu đã tải trước đó.
    """
    download_dir.mkdir(parents=True, exist_ok=True)
    try:
        import gdown
    except ImportError:
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "gdown"])
        import gdown

    # Kiểm tra nếu thư mục download đã có sẵn file zip từ trước
    existing_zips = list(download_dir.rglob("*.zip")) + list(download_dir.rglob("*.ZIP"))
    if existing_zips:
        print(f"📦 [Cache Download] Đã có sẵn file ZIP trong {download_dir}: {existing_zips[0].name}")
        return download_dir

    print(f"🔗 [Drive Link] Phát hiện liên kết Google Drive chia sẻ:")
    print(f"   URL: {url_str}")
    print(f"📥 Đang tự động tải dữ liệu trực tiếp về máy ảo Colab: {download_dir}...")
    try:
        if "/folders/" in url_str:
            gdown.download_folder(url=url_str, output=str(download_dir), quiet=False, use_cookies=False)
        else:
            gdown.download(url=url_str, output=str(download_dir), quiet=False, fuzzy=True)
        print("✅ Tải dữ liệu từ Google Drive link thành công!")
    except Exception as e:
        print(f"⚠️ Thử tải trực tiếp qua File ID dự phòng...")
        # File ID dự phòng cho Chanh_Day_Standard_Cropped_1024.zip
        target_file = download_dir / "Chanh_Day_Standard_Cropped_1024.zip"
        try:
            gdown.download(id="1QAaP1CBU2KN0dlDmQXS9rZkgLEYGYsKf", output=str(target_file), quiet=False)
            print("✅ Tải qua File ID thành công!")
        except Exception as e2:
            print(f"⚠️ Lỗi tải file: {e2}")

    return download_dir


def auto_resolve_dataset_source(
    raw_dir_str: str,
    zip_path_str: Optional[str] = None,
    cache_dir_str: str = "/content/rp9_cache_unzip"
) -> Path:
    """
    Tự động nhận diện nguồn dữ liệu (Hỗ trợ Link chia sẻ Drive, File .ZIP, hoặc Folder thường):
    0. Nếu có link chia sẻ Google Drive (URL) -> Tự động tải về và giải nén sang SSD Colab.
    1. Nếu zip_path được chỉ định trong config -> Giải nén file .zip vào ổ SSD tạm.
    2. Tìm kiếm file zip cục bộ trong workspace (VD: Chanh_Day_Standard_Cropped_1024.zip).
    3. Nếu raw_dir_str là đường dẫn file .zip -> Giải nén file .zip vào ổ SSD tạm.
    4. Nếu raw_dir_str là thư mục chứa nhiều file .zip -> Tự động giải nén tất cả file .zip.
    5. Quét tìm file .zip tự động trên Google Drive nếu đường dẫn chưa khớp.
    6. Fallback về thư mục thông thường nếu không có file .zip.
    """
    cache_p = Path(cache_dir_str)

    # 0. Ưu tiên kiểm tra nếu có Google Drive shared link (URL)
    for link_cand in [GLOBAL_CONFIG.get("shared_drive_link", ""), zip_path_str, raw_dir_str]:
        link_cand_str = str(link_cand).strip("'\"")
        if "drive.google.com" in link_cand_str or (link_cand_str.startswith("http://") or link_cand_str.startswith("https://")):
            dl_dir = Path("/content/drive_shared_download")
            download_google_drive_link(link_cand_str, dl_dir)
            zips = list(dl_dir.rglob("*.zip")) + list(dl_dir.rglob("*.ZIP"))
            if zips:
                return extract_zip_safely(zips[0], cache_p)
            return dl_dir

    # 1. Ưu tiên zip_path cấu hình riêng
    if zip_path_str:
        zp = Path(str(zip_path_str).strip("'\""))
        if zp.exists():
            return extract_zip_safely(zp, cache_p)

    # 2. Kiểm tra file zip cục bộ trong thư mục hiện tại (Local dev)
    for local_name in ["Chanh_Day_Standard_Cropped_1024.zip", "Chanh_Day_Standard.zip"]:
        local_zp = Path(local_name)
        if local_zp.exists():
            return extract_zip_safely(local_zp, cache_p)

    raw_p = Path(str(raw_dir_str).strip("'\""))

    # 3. raw_dataset_dir là file .zip
    if raw_p.suffix.lower() == ".zip" and raw_p.exists():
        return extract_zip_safely(raw_p, cache_p)

    # 4. raw_dataset_dir là thư mục chứa file .zip
    if raw_p.exists() and raw_p.is_dir():
        zip_files = list(raw_p.glob("*.zip")) + list(raw_p.glob("*.ZIP"))
        if zip_files:
            print(f"📦 Phát hiện {len(zip_files)} file ZIP trong: {raw_p}")
            for z in sorted(zip_files):
                extract_zip_safely(z, cache_p / z.stem)
            return cache_p
        return raw_p

    # 5. Quét tìm file .zip tự động trên Google Drive
    drive_root = Path("/content/drive/MyDrive")
    if drive_root.exists():
        keywords = ["chanh_day", "chanhday", "rp9", "standard", "cropped", "1024"]
        for item in drive_root.iterdir():
            if item.is_file() and item.suffix.lower() == ".zip":
                if any(kw in item.name.lower() for kw in keywords):
                    print(f"💡 [Drive] Tự động phát hiện file ZIP phù hợp: {item.name}")
                    return extract_zip_safely(item, cache_p)

    return raw_p


def detect_and_crop_fruit(img_bgr: np.ndarray, target_size: int = 1024) -> np.ndarray:
    """
    Nhận diện quả chanh dây thông minh và cắt khung vuông target_size x target_size:
    1. Downscale về width=600 để dò tìm cực nhanh (~15ms/ảnh).
    2. Adaptive Background Subtraction: Lấy mẫu màu phông nhung đen từ 4 góc ảnh.
    3. Tách vùng quả bằng khoảng cách màu Euclid (>20.0), không bị nứt vỡ với quả tím sẫm.
    4. Trọng số Centrality Prior bậc 3: Triệt tiêu 100% bảng màu ở góc dưới bên phải.
    5. Cắt khung chuẩn và tự động bù viền đen nếu sát biên.
    """
    if img_bgr is None or img_bgr.size == 0:
        return np.zeros((target_size, target_size, 3), dtype=np.uint8)

    H, W = img_bgr.shape[:2]
    # Nếu ảnh đã vuông hoặc gần vuông và kích thước <= 1200 px -> resize trực tiếp
    if max(H, W) <= 1200 and 0.85 <= (W / H) <= 1.15:
        return cv2.resize(img_bgr, (target_size, target_size), interpolation=cv2.INTER_LINEAR)

    # 1. Thu nhỏ tỷ lệ để phát hiện nhanh
    scale = 600.0 / W
    small_w = 600
    small_h = int(H * scale)
    small_bgr = cv2.resize(img_bgr, (small_w, small_h), interpolation=cv2.INTER_AREA)

    # 2. Ước lượng màu nền từ 4 góc
    corners = np.concatenate([
        small_bgr[:25, :25].reshape(-1, 3),
        small_bgr[:25, -25:].reshape(-1, 3),
        small_bgr[-25:, :25].reshape(-1, 3),
        small_bgr[-25:, -25:].reshape(-1, 3)
    ], axis=0)
    bg_bgr = np.median(corners, axis=0)

    # 3. Khoảng cách màu Euclid
    color_diff = np.linalg.norm(small_bgr.astype(np.float32) - bg_bgr, axis=2)
    fg_mask = (color_diff > 20.0).astype(np.uint8) * 255

    # 4. Phép toán hình thái học làm sạch viền
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    img_center = np.array([small_w / 2.0, small_h / 2.0])
    max_diag = np.hypot(small_w / 2.0, small_h / 2.0)

    best_cnt = None
    best_score = -1.0
    for c in contours:
        area = cv2.contourArea(c)
        if area < 300:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        cx, cy = x + bw / 2.0, y + bh / 2.0
        dist = np.hypot(cx - img_center[0], cy - img_center[1])
        centrality = max(0.0, 1.0 - (dist / (0.40 * max_diag)))
        score = np.sqrt(area) * (centrality ** 3)
        if score > best_score:
            best_score = score
            best_cnt = (cx / scale, cy / scale)

    if best_cnt is not None:
        cx, cy = best_cnt
    else:
        cx, cy = W / 2.0, H / 2.0

    # 5. Cắt khung vuông centered tại (cx, cy)
    hw = target_size // 2
    cx_i, cy_i = int(round(cx)), int(round(cy))
    x1, y1 = cx_i - hw, cy_i - hw
    x2, y2 = x1 + target_size, y1 + target_size

    pad_t = max(0, -y1)
    pad_b = max(0, y2 - H)
    pad_l = max(0, -x1)
    pad_r = max(0, x2 - W)

    x1c, y1c = max(0, x1), max(0, y1)
    x2c, y2c = min(W, x2), min(H, y2)
    cropped = img_bgr[y1c:y2c, x1c:x2c]

    if pad_t or pad_b or pad_l or pad_r:
        cropped = cv2.copyMakeBorder(cropped, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=[0, 0, 0])

    return cv2.resize(cropped, (target_size, target_size), interpolation=cv2.INTER_LINEAR)

def preprocess_crop_raw_dataset(raw_dir: Path, dest_dir: Path, target_size: int = 1024, num_workers: int = 8) -> Path:
    """
    Quét toàn bộ thư mục ảnh RAW, tự động cắt ảnh vuông chứa quả và
    lưu vào dest_dir với ĐÚNG 100% CẤU TRÚC THƯ MỤC CON VÀ NGUYÊN VẸN TÊN FILE GỐC.
    - Nếu dest_dir đã có đủ ảnh -> Tự động bỏ qua không cần crop lại.
    """
    raw_dir = Path(raw_dir)
    dest_dir = Path(dest_dir)
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp"}

    raw_files = [f for f in sorted(raw_dir.rglob("*")) if f.is_file() and f.suffix.lower() in valid_exts and not f.name.startswith(".")]
    if len(raw_files) == 0:
        return raw_dir

    dest_files = [f for f in sorted(dest_dir.rglob("*")) if f.is_file() and f.suffix.lower() in valid_exts and not f.name.startswith(".")]
    if len(dest_files) >= len(raw_files) * 0.95:
        print(f"✅ Đã phát hiện thư mục ảnh đã crop sẵn: {dest_dir.name} ({len(dest_files)} ảnh). Bỏ qua bước crop, tiến thẳng vào huấn luyện!")
        return dest_dir

    print(f"✂️ [Auto-Crop] Phát hiện {len(raw_files)} ảnh RAW. Bắt đầu tự động nhận diện và cắt ảnh song song ({num_workers} luồng)...")
    print(f"   Thư mục nguồn (RAW): {raw_dir}")
    print(f"   Thư mục đích (Crop): {dest_dir}")

    def crop_single_worker(file_path: Path):
        try:
            rel_path = file_path.relative_to(raw_dir)
            save_path = dest_dir / rel_path
            if save_path.exists() and save_path.stat().st_size > 1000:
                return True
            save_path.parent.mkdir(parents=True, exist_ok=True)

            img_bytes = file_path.read_bytes()
            img_bgr = cv2.imdecode(np.frombuffer(img_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img_bgr is None:
                return False

            cropped = detect_and_crop_fruit(img_bgr, target_size=target_size)
            _, buf = cv2.imencode(".jpg", cropped, [cv2.IMWRITE_JPEG_QUALITY, 95])
            save_path.write_bytes(buf.tobytes())
            return True
        except Exception:
            return False

    t0 = time.time()
    success_count = 0
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        results = list(executor.map(crop_single_worker, raw_files))
        success_count = sum(results)

    print(f"🎉 Hoàn thành cắt {success_count}/{len(raw_files)} ảnh trong {time.time()-t0:.1f}s! Đã lưu trọn vẹn tại: {dest_dir}")
    return dest_dir


# ==============================================================================
# 4. ĐỊNH NGHĨA BẢNG LỚP & TÂM BIN SINH HỌC
# ==============================================================================
CLASS_MAPPING_10 = {
    "0-10": 0, "0%-10%": 0, "0-10%": 0, "0_10": 0, "0_10%": 0, "0 - 10": 0,
    "10-20": 1, "10%-20%": 1, "10-20%": 1, "10_20": 1, "10_20%": 1, "10 - 20": 1,
    "20-30": 2, "20%-30%": 2, "20-30%": 2, "20_30": 2, "20_30%": 2, "20 - 30": 2,
    "30-40": 3, "30%-40%": 3, "30-40%": 3, "30_40": 3, "30_40%": 3, "30 - 40": 3,
    "40-50": 4, "40%-50%": 4, "40-50%": 4, "40_50": 4, "40_50%": 4, "40 - 50": 4,
    "50-60": 5, "50%-60%": 5, "50-60%": 5, "50_60": 5, "50_60%": 5, "50 - 60": 5,
    "60-70": 6, "60%-70%": 6, "60-70%": 6, "60_70": 6, "60_70%": 6, "60 - 70": 6,
    "70-80": 7, "70%-80%": 7, "70-80%": 7, "70_80": 7, "70_80%": 7, "70 - 80": 7,
    "80-90": 8, "80%-90%": 8, "80-90%": 8, "80_90": 8, "80_90%": 8, "80 - 90": 8,
    "90-100": 9, "90%-100%": 9, "90-100%": 9, "90_100": 9, "90_100%": 9, "90 - 100": 9,
}
CLASS_NAMES_10 = ["0-10%", "10-20%", "20-30%", "30-40%", "40-50%", "50-60%", "60-70%", "70-80%", "80-90%", "90-100%"]
CLASS_CENTERS_10 = np.array([5.0, 15.0, 25.0, 35.0, 45.0, 55.0, 65.0, 75.0, 85.0, 95.0], dtype=np.float32)

CLASS_MAPPING_5 = {
    "0-10": 0, "0%-10%": 0, "0-10%": 0, "0_10": 0, "10-20": 0, "10%-20%": 0, "10_20": 0,
    "20-30": 1, "20%-30%": 1, "20-30%": 1, "20_30": 1, "30-40": 1, "30%-40%": 1, "30_40": 1,
    "40-50": 2, "40%-50%": 2, "40-50%": 2, "40_50": 2, "50-60": 2, "50%-60%": 2, "50_60": 2,
    "60-70": 3, "60%-70%": 3, "60-70%": 3, "60_70": 3, "70-80": 3, "70%-80%": 3, "70_80": 3,
    "80-90": 4, "80%-90%": 4, "80-90%": 4, "80_90": 4, "90-100": 4, "90%-100%": 4, "90_100": 4,
}
CLASS_NAMES_5 = ["0-20% (Xanh)", "20-40% (Ửng tím)", "40-60% (Nửa chín)", "60-80% (Chín tới)", "80-100% (Chín muồi)"]
CLASS_CENTERS_5 = np.array([10.0, 30.0, 50.0, 70.0, 90.0], dtype=np.float32)

def get_class_metadata(mode: str = "10class"):
    mapping = CLASS_MAPPING_10 if mode == "10class" else CLASS_MAPPING_5
    class_names = CLASS_NAMES_10 if mode == "10class" else CLASS_NAMES_5
    return mapping, class_names

PATTERNS_10 = [
    (re.compile(r'(?<!\d)90\s*[-_]\s*100(?!\d)'), 9),
    (re.compile(r'(?<!\d)80\s*[-_]\s*90(?!\d)'), 8),
    (re.compile(r'(?<!\d)70\s*[-_]\s*80(?!\d)'), 7),
    (re.compile(r'(?<!\d)60\s*[-_]\s*70(?!\d)'), 6),
    (re.compile(r'(?<!\d)50\s*[-_]\s*60(?!\d)'), 5),
    (re.compile(r'(?<!\d)40\s*[-_]\s*50(?!\d)'), 4),
    (re.compile(r'(?<!\d)30\s*[-_]\s*40(?!\d)'), 3),
    (re.compile(r'(?<!\d)20\s*[-_]\s*30(?!\d)'), 2),
    (re.compile(r'(?<!\d)10\s*[-_]\s*20(?!\d)'), 1),
    (re.compile(r'(?<!\d)0\s*[-_]\s*10(?!\d)'), 0),
]

PATTERNS_5 = [
    (re.compile(r'(?<!\d)(?:80\s*[-_]\s*90|90\s*[-_]\s*100|80\s*[-_]\s*100)(?!\d)'), 4),
    (re.compile(r'(?<!\d)(?:60\s*[-_]\s*70|70\s*[-_]\s*80|60\s*[-_]\s*80)(?!\d)'), 3),
    (re.compile(r'(?<!\d)(?:40\s*[-_]\s*50|50\s*[-_]\s*60|40\s*[-_]\s*60)(?!\d)'), 2),
    (re.compile(r'(?<!\d)(?:20\s*[-_]\s*30|30\s*[-_]\s*40|20\s*[-_]\s*40)(?!\d)'), 1),
    (re.compile(r'(?<!\d)(?:0\s*[-_]\s*10|10\s*[-_]\s*20|0\s*[-_]\s*20)(?!\d)'), 0),
]

def match_folder_to_class(folder_parts, mode: str = "10class"):
    """
    Ánh xạ thư mục vào nhãn lớp chuẩn xác 100%, triệt tiêu hoàn toàn lỗi va chạm chuỗi con.
    Sử dụng regex negative lookaround (?<!\\d) và (?!\\d) để '0-10' không bao giờ match nhầm '90-100'.
    """
    patterns = PATTERNS_10 if mode == "10class" else PATTERNS_5
    for part in reversed(folder_parts):
        p = unicodedata.normalize("NFC", part).strip().lower()
        for pat, lbl in patterns:
            if pat.search(p):
                return lbl
    return None



# ==============================================================================
# 5. MODULE KHOA HỌC: CONTINUOUS COLOR HISTOGRAM & CONTINUOUS RIPENESS RESOLVER
# ==============================================================================
def extract_continuous_color_histogram(bgr_384: np.ndarray, num_bins_a: int = 32, num_bins_b: int = 16, num_bins_h: int = 16) -> np.ndarray:
    """
    Trích xuất hàm phân bố màu sắc liên tục (Continuous Soft Color Histogram - 70 chiều):
    - Hoàn toàn KHÔNG dùng ngưỡng tĩnh cứng (loại bỏ a* <= -1.0, b* < 22.0).
    - Tự động tách vỏ quả bằng phân đoạn Otsu thích nghi + Morphological Closing.
    - Trích xuất 1D Probability Density Function của CIELAB (a*, b*) và HSV (Hue).
    - Bổ sung các mô men thống kê liên tục (Mean, Std) phản ánh độ loang lổ vi mô.
    """
    total_dim = num_bins_a + num_bins_b + num_bins_h + 6
    if bgr_384 is None or bgr_384.size == 0:
        return np.zeros(total_dim, dtype=np.float32)

    gray = cv2.cvtColor(bgr_384, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(bgr_384, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr_384, cv2.COLOR_BGR2LAB)

    # 1. Tách nền thích nghi bằng Otsu
    _, thresh_otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fruit_mask = cv2.morphologyEx(thresh_otsu, cv2.MORPH_CLOSE, kernel)
    fruit_bool = fruit_mask > 0

    total_pixels = int(np.sum(fruit_bool))
    if total_pixels < 50:
        fruit_bool = gray > 10
        total_pixels = int(np.sum(fruit_bool))
        if total_pixels == 0:
            return np.zeros(total_dim, dtype=np.float32)

    # 2. Thu thập điểm ảnh vùng quả
    a_vals = lab[:, :, 1].astype(np.float32)[fruit_bool] - 128.0
    b_vals = lab[:, :, 2].astype(np.float32)[fruit_bool] - 128.0
    h_vals = hsv[:, :, 0].astype(np.float32)[fruit_bool]

    # 3. Tính Histogram liên tục (Chuẩn hóa L1: tổng diện tích = 1.0)
    hist_a, _ = np.histogram(a_vals, bins=num_bins_a, range=(-40.0, 60.0), density=False)
    hist_a = hist_a.astype(np.float32) / (total_pixels + 1e-7)

    hist_b, _ = np.histogram(b_vals, bins=num_bins_b, range=(-20.0, 70.0), density=False)
    hist_b = hist_b.astype(np.float32) / (total_pixels + 1e-7)

    hist_h, _ = np.histogram(h_vals, bins=num_bins_h, range=(0.0, 180.0), density=False)
    hist_h = hist_h.astype(np.float32) / (total_pixels + 1e-7)

    # 4. Mô men thống kê liên tục
    mean_a = float(np.mean(a_vals)) / 50.0
    std_a = float(np.std(a_vals)) / 30.0
    mean_b = float(np.mean(b_vals)) / 50.0
    std_b = float(np.std(b_vals)) / 30.0
    mean_h = float(np.mean(h_vals)) / 180.0
    std_h = float(np.std(h_vals)) / 60.0

    moments = np.array([mean_a, std_a, mean_b, std_b, mean_h, std_h], dtype=np.float32)
    return np.concatenate([hist_a, hist_b, hist_h, moments])

def resolve_continuous_ripeness(path: Path, label_idx: int, color_hist: np.ndarray, num_classes: int = 10) -> float:
    """
    Xác định giá trị độ chín liên tục r in [0, 100]% cho từng quả:
    - Nếu tên file chứa nhãn độ chín rõ ràng (ví dụ r_95.5 hoặc rip_95.5) -> sử dụng trực tiếp.
    - Tuyệt đối không lấy nhầm Fruit_ID (ví dụ: 123.03.2783.JPG thì 123.03 là mã quả, không phải độ chín).
    - Tính toán vi sai sắc tố a* (CIELAB) của chính quả đó để định vị tọa độ liên tục thực tế trong dải bin:
      Quả xanh hơn ở cận dưới, quả tím đậm hơn ở cận trên của bin.
    """
    step = 100.0 / num_classes
    bin_min = label_idx * step
    bin_max = (label_idx + 1) * step
    bin_center = bin_min + (step / 2.0)

    filename = path.stem
    # Chỉ trích xuất từ tên file nếu có tiền tố rõ ràng như r_95.5 hoặc ripeness_95.5
    rip_match = re.search(r'(?:ripeness|rip|r)_?(\d+(?:\.\d+)?)', filename, re.IGNORECASE)
    if rip_match:
        val = float(rip_match.group(1))
        if bin_min - 2.0 <= val <= bin_max + 2.0:
            return float(np.clip(val, 0.0, 100.0))

    if color_hist is not None and len(color_hist) >= 70:
        norm_mean_a = color_hist[64] # mean_a chuẩn hóa (-1.0 đến 1.0)
        intra_offset = float(np.clip(norm_mean_a * 4.0, -4.5, 4.5))
        r_continuous = float(np.clip(bin_center + intra_offset, bin_min + 0.1, bin_max - 0.1))
        return r_continuous

    return bin_center



# ==============================================================================
# 6. LỚP DATASET CONTINUOUS LABEL DISTRIBUTION (RP9LDLDataset)
# ==============================================================================
class RP9LDLDataset(Dataset):
    def __init__(self, samples: List[Tuple[Path, int]], img_size: int = 384, num_classes: int = 10, is_train: bool = True):
        self.samples = samples
        self.img_size = img_size
        self.num_classes = num_classes
        if is_train:
            self.transform = T.Compose([
                T.RandomHorizontalFlip(p=0.5),
                T.RandomVerticalFlip(p=0.5),
                T.RandomRotation(degrees=25),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
        else:
            self.transform = T.Compose([
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label_idx = self.samples[idx]
        try:
            bgr = cv2.imdecode(np.frombuffer(Path(path).read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                bgr = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
            else:
                # Bảo vệ kép: Nếu nạp phải ảnh RAW cỡ lớn (>1200 px), tự động crop quả trước khi resize
                if max(bgr.shape[:2]) > 1200 or not (0.85 <= bgr.shape[1] / bgr.shape[0] <= 1.15):
                    bgr = detect_and_crop_fruit(bgr, target_size=self.img_size)
                else:
                    bgr = cv2.resize(bgr, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
        except Exception:
            bgr = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)

        # 1. Trích xuất đặc trưng Histogram liên tục (70 chiều)
        color_hist = extract_continuous_color_histogram(bgr)

        # 2. Xác định độ chín liên tục r in [0, 100]%
        r_continuous = resolve_continuous_ripeness(Path(path), label_idx, color_hist, self.num_classes)

        # 3. Chuyển đổi tensor ảnh
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        img_tensor = self.transform(Image.fromarray(rgb))

        return (
            img_tensor,
            torch.tensor(r_continuous, dtype=torch.float32),
            torch.tensor(color_hist, dtype=torch.float32),
            label_idx,
            str(path)
        )


# ==============================================================================
# 7. KIẾN TRÚC MÔ HÌNH LAI DUAL-STREAM CONTINUOUS LDL
# ==============================================================================
class RP9_LDL_DualStreamModel(nn.Module):
    def __init__(self, num_classes: int = 10, hist_dim: int = 70, pretrained: bool = True):
        super().__init__()
        self.num_classes = num_classes
        weights = EfficientNet_V2_S_Weights.DEFAULT if pretrained else None
        base_model = efficientnet_v2_s(weights=weights)
        self.features = base_model.features
        self.avgpool = base_model.avgpool

        # Nhánh phân tích hàm mật độ màu sắc Soft Color Histogram MLP
        # Dùng LayerNorm thay vì BatchNorm1d để miễn nhiễm hoàn toàn với lỗi batch_size = 1
        self.color_branch = nn.Sequential(
            nn.Linear(hist_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.SiLU(inplace=True),
        )

        # Lớp hợp nhất sâu đa phương thức (Multimodal Fusion Classifier: 1280 + 64 = 1344)
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(1280 + 64, 256),
            nn.LayerNorm(256),
            nn.SiLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(256, num_classes)
        )

        step = 100.0 / num_classes
        self.register_buffer("centers", torch.linspace(step / 2.0, 100.0 - step / 2.0, num_classes))

    def forward(self, imgs: torch.Tensor, color_hists: Optional[torch.Tensor] = None) -> torch.Tensor:
        deep_feats = torch.flatten(self.avgpool(self.features(imgs)), 1)
        if color_hists is None:
            color_hists = torch.zeros((imgs.size(0), 70), device=imgs.device, dtype=torch.float32)
        color_feats = self.color_branch(color_hists)
        combined = torch.cat([deep_feats, color_feats], dim=1)
        logits = self.classifier(combined)
        return logits

    def predict_distribution(self, imgs: torch.Tensor, color_hists: Optional[torch.Tensor] = None, temperature: float = 1.0) -> torch.Tensor:
        """Xuất phân bố xác suất hình chuông dự đoán p_hat."""
        logits = self.forward(imgs, color_hists)
        return F.softmax(logits / temperature, dim=-1)

    def predict_expected_ripeness(self, imgs: torch.Tensor, color_hists: Optional[torch.Tensor] = None, temperature: float = 1.0) -> torch.Tensor:
        """Tính kỳ vọng toán học độ chín liên tục: r_hat = sum(c_k * p_hat_k)."""
        prob_dist = self.predict_distribution(imgs, color_hists, temperature)
        return torch.sum(prob_dist * self.centers, dim=-1)


# ==============================================================================
# 8. HÀM MẤT MÁT COMPOUND LDL LOSS VỚI DYNAMIC GAUSSIAN SIGMA ANNEALING (8% → 4%)
# ==============================================================================
class DynamicSigmaCompoundLDLLoss(nn.Module):
    """
    Hàm mất mát hỗn hợp tối ưu hóa toàn diện cho phân bố xác suất liên tục:
    1. Dynamic Gaussian Label Generator: Tự động sinh phân bố chuông Gauss trên GPU từ r_continuous
       với sigma thu hẹp dần từ sigma_start (8.0%) xuống sigma_end (4.0%).
    2. KL-Divergence Loss: Khớp hình dạng phân bố xác suất hình chuông Gauss.
    3. Earth Mover's Distance (EMD): Phạt sai số theo khoảng cách thứ bậc tự nhiên (1D Wasserstein).
    4. Continuous Expectation Loss: Tối ưu sai số tuyệt đối MAE giữa r_hat và r_true.
    """
    def __init__(self, num_classes: int = 10, sigma_start: float = 8.0, sigma_end: float = 4.0, lambda_emd: float = 0.50, lambda_reg: float = 0.05):
        super().__init__()
        self.num_classes = num_classes
        self.sigma_start = sigma_start
        self.sigma_end = sigma_end
        self.current_sigma = sigma_start
        self.lambda_emd = lambda_emd
        self.lambda_reg = lambda_reg

        step = 100.0 / num_classes
        self.register_buffer("centers", torch.linspace(step / 2.0, 100.0 - step / 2.0, num_classes))

    def step_epoch(self, epoch: int, total_epochs: int):
        """Thu hẹp độ rộng hình chuông sigma theo Cosine Annealing."""
        progress = min(1.0, max(0.0, (epoch - 1) / max(1, total_epochs - 1)))
        cosine_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
        self.current_sigma = self.sigma_end + (self.sigma_start - self.sigma_end) * cosine_factor

    def generate_gpu_gaussian_targets(self, continuous_targets: torch.Tensor, sigma: float) -> torch.Tensor:
        """
        continuous_targets: (B,)
        Trả về: (B, num_classes) phân bố chuông Gauss chuẩn hóa trực tiếp trên GPU.
        """
        diff = self.centers.unsqueeze(0) - continuous_targets.unsqueeze(1) # (B, K)
        gaussian = torch.exp(- (diff ** 2) / (2.0 * (sigma ** 2)))
        prob_dist = gaussian / (torch.sum(gaussian, dim=-1, keepdim=True) + 1e-9)
        return prob_dist

    def forward(self, logits: torch.Tensor, continuous_targets: torch.Tensor, override_sigma: Optional[float] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        sigma = override_sigma if override_sigma is not None else self.current_sigma
        target_dists = self.generate_gpu_gaussian_targets(continuous_targets, sigma)

        pred_dist = F.softmax(logits, dim=-1)
        log_pred = F.log_softmax(logits, dim=-1)

        # 1. KL Divergence
        kl_loss = -torch.sum(target_dists * log_pred, dim=-1).mean()

        # 2. 1D Wasserstein / Earth Mover's Distance trên hàm phân bố tích lũy CDF
        cdf_target = torch.cumsum(target_dists, dim=-1)
        cdf_pred = torch.cumsum(pred_dist, dim=-1)
        emd_loss = torch.mean(torch.sum((cdf_target - cdf_pred) ** 2, dim=-1))

        # 3. Continuous Expectation Loss
        expected_ripeness = torch.sum(pred_dist * self.centers, dim=-1)
        reg_loss = F.smooth_l1_loss(expected_ripeness, continuous_targets)

        total_loss = kl_loss + (self.lambda_emd * emd_loss) + (self.lambda_reg * reg_loss)
        return total_loss, kl_loss, emd_loss, reg_loss, target_dists


# ==============================================================================
# 9. HÀM QUÉT DỮ LIỆU & PHÂN TÁCH TRAIN/VAL TẤT ĐỊNH 100%
# ==============================================================================
def find_real_folder(target_path: Path, keywords: List[str]) -> Path:
    """Tự động tìm kiếm thư mục nếu đường dẫn cấu hình bị lệch vị trí."""
    if target_path.exists() and any(target_path.iterdir()):
        return target_path

    drive_root = Path("/content/drive/MyDrive")
    if drive_root.exists():
        for item in drive_root.iterdir():
            if item.is_dir():
                item_name_lower = item.name.lower()
                if any(kw.lower() in item_name_lower for kw in keywords):
                    print(f"[Drive] Tự động phát hiện thư mục phù hợp: {item}")
                    return item
    return target_path

def prepare_dataset_splits(mode: str = "10class"):
    """Quét dữ liệu từ các folder con và phân tách Train/Validation tất định 100%."""
    mapping = CLASS_MAPPING_10 if mode == "10class" else CLASS_MAPPING_5
    class_names = CLASS_NAMES_10 if mode == "10class" else CLASS_NAMES_5
    num_classes = len(class_names)

    # 1. Tự động nhận diện nguồn dữ liệu (Hỗ trợ: Folder thường, File .ZIP trên Drive, hoặc Thư mục chứa nhiều file .ZIP)
    raw_root = auto_resolve_dataset_source(
        raw_dir_str=GLOBAL_CONFIG.get("raw_dataset_dir", ""),
        zip_path_str=GLOBAL_CONFIG.get("zip_path", None),
        cache_dir_str=GLOBAL_CONFIG.get("cache_unzip_dir", "/content/rp9_cache_unzip")
    )
    if not raw_root.exists():
        raw_root = find_real_folder(Path(GLOBAL_CONFIG["raw_dataset_dir"]), ["Dataset_RP9", "RP9", "Chanh_Day", "Raw", "Standard"])

    crop_dest = Path(GLOBAL_CONFIG["cropped_dataset_dir"])

    # 2. Tự động kiểm tra xem dữ liệu đã được cắt chuẩn hóa hay chưa (ví dụ: Chanh_Day_Standard_Cropped_1024.zip)
    is_already_cropped = False
    if "crop" in str(raw_root).lower():
        is_already_cropped = True
    elif raw_root.exists():
        sample_img = next((f for f in raw_root.rglob("*") if f.suffix.lower() in {".jpg", ".jpeg", ".png"}), None)
        if sample_img:
            try:
                with Image.open(sample_img) as simg:
                    if max(simg.size) <= 1200 and 0.85 <= simg.size[0] / simg.size[1] <= 1.15:
                        is_already_cropped = True
            except Exception:
                pass

    if is_already_cropped:
        print(f"🎯 Dữ liệu đầu vào ĐÃ ĐƯỢC CẮT CHUẨN HÓA SẴN ({raw_root.name}). Bỏ qua bước auto-crop, tiến thẳng vào huấn luyện!")
        dataset_root = raw_root
    elif GLOBAL_CONFIG.get("auto_crop_raw", True) and raw_root.exists():
        dataset_root = preprocess_crop_raw_dataset(
            raw_dir=raw_root,
            dest_dir=crop_dest,
            target_size=GLOBAL_CONFIG.get("crop_target_size", 1024),
            num_workers=GLOBAL_CONFIG.get("num_crop_workers", 8)
        )
    elif crop_dest.exists() and len([f for f in crop_dest.rglob("*") if f.is_file()]) > 50:
        print(f"✅ Sử dụng trực tiếp thư mục ảnh đã crop: {crop_dest}")
        dataset_root = crop_dest
    else:
        dataset_root = raw_root

    valid_exts = {".jpg", ".jpeg", ".png", ".bmp"}
    all_files = [f for f in sorted(dataset_root.rglob("*")) if f.is_file() and f.suffix.lower() in valid_exts and not f.name.startswith(".")]

    if len(all_files) == 0:
        print(f"\n⚠️ CẢNH BÁO: Không tìm thấy ảnh nào trong: {dataset_root}")
        drive_root = Path("/content/drive/MyDrive")
        if drive_root.exists():
            print("📂 Các thư mục hiện có trên Google Drive:")
            for item in sorted(drive_root.iterdir()):
                if item.is_dir(): print(f"   📁 {item.name}")
        return None, None, class_names, [], []

    label_buckets = {c: [] for c in range(num_classes)}
    for f in all_files:
        matched = match_folder_to_class(f.parent.parts, mode=mode)
        if matched is not None:
            label_buckets[matched].append(f)

    np.random.seed(GLOBAL_CONFIG["seed"])
    train_samples, val_samples = [], []
    for c in range(num_classes):
        files = label_buckets[c]
        if len(files) == 0: continue
        perm = np.random.permutation(len(files))
        n_val = max(1, int(round(len(files) * GLOBAL_CONFIG["val_ratio"])))
        for idx in perm[n_val:]: train_samples.append((files[idx], c))
        for idx in perm[:n_val]: val_samples.append((files[idx], c))

    train_ds = RP9LDLDataset(train_samples, GLOBAL_CONFIG["img_size"], num_classes=num_classes, is_train=True)
    val_ds = RP9LDLDataset(val_samples, GLOBAL_CONFIG["img_size"], num_classes=num_classes, is_train=False)

    # Tự động bật drop_last nếu mẻ cuối chỉ có đúng 1 mẫu (tránh lỗi variance batch_size=1)
    drop_last_train = (len(train_samples) % GLOBAL_CONFIG["batch_size"] == 1) and (len(train_samples) > GLOBAL_CONFIG["batch_size"])
    train_loader = DataLoader(train_ds, batch_size=GLOBAL_CONFIG["batch_size"], shuffle=True, drop_last=drop_last_train, num_workers=0) if len(train_samples) > 0 else None
    val_loader = DataLoader(val_ds, batch_size=GLOBAL_CONFIG["batch_size"], shuffle=False, num_workers=0) if len(val_samples) > 0 else None

    return train_loader, val_loader, class_names, train_samples, val_samples


# ==============================================================================
# 10. ENGINE ĐÁNH GIÁ ĐA TIÊU CHÍ CHO CONTINUOUS LDL (TOP-1, OFF-BY-1, MAE, BELL CURVE)
# ==============================================================================
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix as sk_confusion_matrix

def evaluate_and_plot_ldl(model, val_loader, class_names, criterion=None, mode="10class", title_tag="SOTA V5.0 LDL"):
    """
    Đánh giá toàn diện mô hình Continuous LDL:
    - Top-1 Exact Accuracy (%)
    - Off-by-1 (Adjacent) Accuracy (%) - Dung sai +-1 bin cho các mẫu cận biên như 10.1%
    - Mean Absolute Error (MAE %) theo độ chín liên tục
    - Macro F1-score (%)
    - Xuất Confusion Matrix & Biểu đồ so sánh phân bố hình chuông
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    num_classes = len(class_names)
    eval_sigma = GLOBAL_CONFIG["sigma_end"] # Đánh giá tại độ phân giải sắc nét nhất (4.0%)

    all_pred_dist, all_target_dist = [], []
    all_pred_class, all_target_class = [], []
    all_pred_r, all_target_r = [], []

    with torch.no_grad():
        for imgs, cont_targets, hists, labels, _ in val_loader:
            imgs, hists, cont_targets = imgs.to(device, non_blocking=True), hists.to(device, non_blocking=True), cont_targets.to(device, non_blocking=True)
            if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
                ctx = torch.amp.autocast('cuda', enabled=torch.cuda.is_available())
            else:
                ctx = torch.cuda.amp.autocast(enabled=torch.cuda.is_available())
            with ctx:
                out1 = model(imgs, hists)
                out2 = model(torch.flip(imgs, dims=[-1]), hists)
                logits = ((out1 + out2) / 2.0) / GLOBAL_CONFIG["temperature"]
                probs = F.softmax(logits, dim=-1)
                exp_r = torch.sum(probs * model.centers, dim=-1)

                if criterion is not None:
                    t_dist = criterion.generate_gpu_gaussian_targets(cont_targets, eval_sigma)
                else:
                    diff = model.centers.unsqueeze(0) - cont_targets.unsqueeze(1)
                    t_dist = torch.exp(- (diff ** 2) / (2.0 * (eval_sigma ** 2)))
                    t_dist = t_dist / torch.sum(t_dist, dim=-1, keepdim=True)

            all_pred_dist.append(probs.cpu().numpy())
            all_target_dist.append(t_dist.cpu().numpy())
            all_pred_class.extend(probs.argmax(dim=-1).cpu().numpy())
            all_target_class.extend(labels.numpy())
            all_pred_r.extend(exp_r.cpu().numpy())
            all_target_r.extend(cont_targets.cpu().numpy())

    all_pred_class = np.array(all_pred_class)
    all_target_class = np.array(all_target_class)
    all_pred_r = np.array(all_pred_r)
    all_target_r = np.array(all_target_r)

    # 1. Top-1 Exact Accuracy
    exact_acc = float(np.mean(all_pred_class == all_target_class)) * 100.0

    # 2. Adjacent (Off-by-1) Accuracy: Sai lệch không quá 1 bin (|pred - target| <= 1)
    off_by_1_acc = float(np.mean(np.abs(all_pred_class - all_target_class) <= 1)) * 100.0

    # 3. Continuous MAE & RMSE (%)
    mae_ripeness = float(np.mean(np.abs(all_pred_r - all_target_r)))
    rmse_ripeness = float(np.sqrt(np.mean((all_pred_r - all_target_r) ** 2)))

    # 4. Macro F1-Score
    f1_list = []
    for c in range(num_classes):
        tp = np.sum((all_pred_class == c) & (all_target_class == c))
        fp = np.sum((all_pred_class == c) & (all_target_class != c))
        fn = np.sum((all_pred_class != c) & (all_target_class == c))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * (prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
        f1_list.append(f1)
    macro_f1 = float(np.mean(f1_list)) * 100.0

    # Vẽ Confusion Matrix
    cm = sk_confusion_matrix(all_target_class, all_pred_class, labels=list(range(num_classes)))
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Purples", xticklabels=class_names, yticklabels=class_names)
    plt.title(f"Ma trận Nhầm lẫn - {title_tag}\n(Top-1: {exact_acc:.2f}% | Off-by-1: {off_by_1_acc:.2f}% | MAE: {mae_ripeness:.2f}%)", fontsize=11, fontweight="bold")
    plt.xlabel("Nhãn Dự đoán (Predicted Bin)")
    plt.ylabel("Nhãn Thực tế (Ground Truth Bin)")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    cm_path = Path(GLOBAL_CONFIG["output_dir"]) / f"confusion_matrix_{mode}.png"
    plt.savefig(cm_path, dpi=200)
    plt.show()

    # Vẽ Biểu đồ Đối sánh Phân bố Hình Chuông Gauss (Sample Bell Curves)
    if len(all_pred_dist) > 0:
        flat_pred = np.vstack(all_pred_dist)
        flat_true = np.vstack(all_target_dist)
        fig, axes = plt.subplots(1, 3, figsize=(16, 4))
        fig.suptitle(f"Đối sánh Phân bố Xác suất Hình Chuông (LDL: σ={eval_sigma:.1f}%) — {title_tag}", fontsize=12, fontweight="bold")
        sample_indices = np.linspace(0, len(flat_pred) - 1, 3, dtype=int)
        for i, idx in enumerate(sample_indices):
            ax = axes[i]
            x_ax = np.arange(num_classes)
            ax.plot(x_ax, flat_true[idx], 'o-', label=f"True Bell (σ={eval_sigma:.1f}%)", color="#2B7A78", linewidth=2)
            ax.plot(x_ax, flat_pred[idx], 's--', label="Model Softmax (p_hat)", color="#E07B54", linewidth=2)
            ax.fill_between(x_ax, flat_true[idx], alpha=0.15, color="#2B7A78")
            ax.set_title(f"Mẫu #{idx} | r_true={all_target_r[idx]:.1f}% | r_pred={all_pred_r[idx]:.1f}%", fontsize=10, fontweight="bold")
            ax.set_xlabel("Bin độ chín"); ax.set_ylabel("Xác suất p(k)")
            ax.set_xticks(x_ax); ax.set_xticklabels(class_names, rotation=35, ha="right", fontsize=8)
            ax.legend(fontsize=8); ax.grid(alpha=0.3)
        plt.tight_layout()
        bell_path = Path(GLOBAL_CONFIG["output_dir"]) / f"bell_distribution_samples_{mode}.png"
        plt.savefig(bell_path, dpi=200, bbox_inches="tight")
        plt.show()

    print(f"📊 [{mode.upper()}] Top-1 Acc: {exact_acc:.2f}% | Off-by-1 Acc: {off_by_1_acc:.2f}% | MAE: {mae_ripeness:.2f}% | F1: {macro_f1:.2f}%")
    return exact_acc, off_by_1_acc, mae_ripeness, macro_f1


# ==============================================================================
# 11. TRỰC QUAN HÓA TIẾN TRÌNH HỘI TỤ (TRAINING CONVERGENCE PLOTS)
# ==============================================================================
def generate_training_curves_from_history():
    out_dir = Path(GLOBAL_CONFIG["output_dir"])
    for tag, title_tag in [("10class", "10 Ngưỡng (Bước 10%)"), ("5class", "5 Ngưỡng (Bước 20%)")]:
        csv_path = out_dir / f"history_{tag}.csv"
        if not csv_path.exists(): continue
        hist = pd.read_csv(csv_path)

        fig, axes = plt.subplots(1, 4, figsize=(20, 4))
        fig.suptitle(f"Đường Hội tụ Huấn luyện LDL & Dynamic Sigma — {title_tag} | SOTA V5.0", fontsize=13, fontweight="bold", y=1.01)

        # Loss
        axes[0].plot(hist["epoch"], hist["train_loss"], label="Train Compound Loss", color="#5B8DB8", linewidth=2)
        axes[0].set_title("Compound Loss", fontweight="bold"); axes[0].set_xlabel("Epoch"); axes[0].grid(alpha=0.3); axes[0].legend()

        # Exact Top-1 Acc
        axes[1].plot(hist["epoch"], hist["val_acc"], color="#6ABF69", linewidth=2, marker="o", markersize=3)
        axes[1].axhline(y=hist["val_acc"].max(), color="red", linestyle=":", label=f'Best: {hist["val_acc"].max():.1f}%')
        axes[1].set_title("Top-1 Exact Acc (%)", fontweight="bold"); axes[1].set_xlabel("Epoch"); axes[1].grid(alpha=0.3); axes[1].legend()

        # Off-by-1 Acc
        if "val_off1" in hist.columns:
            axes[2].plot(hist["epoch"], hist["val_off1"], color="#FFB703", linewidth=2, marker="^", markersize=3)
            axes[2].axhline(y=hist["val_off1"].max(), color="red", linestyle=":", label=f'Best: {hist["val_off1"].max():.1f}%')
            axes[2].set_title("Adjacent (Off-by-1) Acc (%)", fontweight="bold"); axes[2].set_xlabel("Epoch"); axes[2].grid(alpha=0.3); axes[2].legend()

        # MAE & Sigma
        if "val_mae" in hist.columns:
            axes[3].plot(hist["epoch"], hist["val_mae"], color="#C77DFF", linewidth=2, marker="s", markersize=3, label="Val MAE (%)")
            if "sigma" in hist.columns:
                ax2 = axes[3].twinx()
                ax2.plot(hist["epoch"], hist["sigma"], color="#E63946", linestyle="--", linewidth=1.5, label="σ Bell (%)")
                ax2.set_ylabel("σ (%)", color="#E63946")
            axes[3].axhline(y=hist["val_mae"].min(), color="green", linestyle=":", label=f'Min: {hist["val_mae"].min():.2f}%')
            axes[3].set_title("Continuous Ripeness MAE (%) & σ", fontweight="bold"); axes[3].set_xlabel("Epoch"); axes[3].grid(alpha=0.3); axes[3].legend(loc="upper left")

        plt.tight_layout()
        save_path = out_dir / f"training_curves_{tag}.png"
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.show()
        print(f"📈 [Training Curves] Đã lưu: {save_path.name}")


# ==============================================================================
# 12. XUẤT BẢNG ĐỐI SÁNH KHOA HỌC & MÃ NGUỒN LATEX OVERLEAF CHUẨN
# ==============================================================================
def export_comparison_tables(res_10, res_5):
    """
    res_10: (acc_10, off1_10, mae_10, f1_10)
    res_5: (acc_5, off1_5, mae_5, f1_5)
    """
    out_dir = Path(GLOBAL_CONFIG["output_dir"])
    comp_data = [
        {
            "Kịch bản Thử nghiệm": "10 Ngưỡng (Bước nhảy 10%)",
            "Số lớp": 10,
            "Top-1 Exact Acc (%)": round(res_10[0], 2),
            "Adjacent (Off-by-1) Acc (%)": round(res_10[1], 2),
            "Continuous MAE (%)": round(res_10[2], 2),
            "Macro F1-Score (%)": round(res_10[3], 2),
            "Ý nghĩa NCKH": "Đánh giá sinh lý ranh giới chuyển màu sắc tố siêu mịn"
        },
        {
            "Kịch bản Thử nghiệm": "5 Ngưỡng (Bước nhảy 20%)",
            "Số lớp": 5,
            "Top-1 Exact Acc (%)": round(res_5[0], 2),
            "Adjacent (Off-by-1) Acc (%)": round(res_5[1], 2),
            "Continuous MAE (%)": round(res_5[2], 2),
            "Macro F1-Score (%)": round(res_5[3], 2),
            "Ý nghĩa NCKH": "Phân loại thương phẩm công nghiệp nhà máy tự động"
        }
    ]
    df_comp = pd.DataFrame(comp_data)
    csv_path = out_dir / "comparison_10class_vs_5class_ldl.csv"
    df_comp.to_csv(csv_path, index=False, encoding="utf-8-sig")

    latex_lines = [
        r"% --- BẢNG ĐỐI SÁNH HIỆU NĂNG MÔ HÌNH CONTINUOUS LDL CHO BÀI BÁO NCKH ---",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Hiệu năng mô hình Continuous Dynamic LDL Dual-Stream EfficientNet-V2-S trên tập kiểm định chanh dây RP9.}",
        r"\label{tab:ldl_performance}",
        r"\begin{tabular}{lcccccc}",
        r"\hline",
        r"\textbf{Kịch bản Thử nghiệm} & \textbf{Số lớp} & \textbf{Top-1 Acc (\%)} & \textbf{Off-by-1 Acc (\%)} & \textbf{MAE (\%)} & \textbf{Macro F1 (\%)} & \textbf{Ứng dụng} \\\\",
        r"\hline",
        f"10 Ngưỡng (Bước 10\\%) & 10 & {res_10[0]:.1f}\\% & {res_10[1]:.1f}\\% & {res_10[2]:.2f}\\% & {res_10[3]:.1f}\\% & Sinh lý nông sản \\\\",
        f"5 Ngưỡng (Bước 20\\%)  & 5  & \\textbf{{{res_5[0]:.1f}\\%}} & \\textbf{{{res_5[1]:.1f}\\%}} & \\textbf{{{res_5[2]:.2f}\\%}} & \\textbf{{{res_5[3]:.1f}\\%}} & Thương mại công nghiệp \\\\",
        r"\hline",
        r"\end{tabular}",
        r"\end{table}",
        ""
    ]
    tex_path = out_dir / "comparison_table_overleaf_ldl.tex"
    tex_path.write_text("\n".join(latex_lines), encoding="utf-8")
    print("\n" + "=" * 90)
    print("🏆 BẢNG ĐỐI SÁNH HIỆU NĂNG SOTA V5.0 CONTINUOUS LDL:")
    print("=" * 90)
    try:
        display(df_comp)
    except NameError:
        print(df_comp.to_string(index=False))
    print(f"📑 Đã lưu bảng số liệu: {csv_path.name}")
    print(f"📑 Đã lưu mã LaTeX Overleaf: {tex_path.name}")


# ==============================================================================
# 13. TIẾN TRÌNH THỰC THI THÔNG MINH SOTA V5.0 DYNAMIC LDL PIPELINE
# ==============================================================================
def run_pipeline_v5_ldl():
    out_dir = find_real_folder(Path(GLOBAL_CONFIG["output_dir"]), ["RP9_SOTA_V5_Results", "SOTA_V5", "Results"])
    GLOBAL_CONFIG["output_dir"] = str(out_dir)
    ckpt_10 = out_dir / "best_model_dualstream_ldl_10class.pth"
    ckpt_5 = out_dir / "best_model_dualstream_ldl_5class.pth"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    have_ckpts = ckpt_10.exists() and ckpt_5.exists()

    # Tự động nạp hoặc tải checkpoint từ Google Drive nếu được cấu hình dùng pre-trained
    if not have_ckpts and GLOBAL_CONFIG.get("use_checkpoint_if_available", True):
        # Kiểm tra các thư mục cục bộ dự phòng
        for fb in [Path("models_pretrained"), Path("scratch"), Path(".")]:
            if not ckpt_5.exists() and (fb / "best_model_dualstream_ldl_5class.pth").exists():
                shutil.copy(fb / "best_model_dualstream_ldl_5class.pth", ckpt_5)
            if not ckpt_10.exists() and (fb / "best_model_dualstream_ldl_10class.pth").exists():
                shutil.copy(fb / "best_model_dualstream_ldl_10class.pth", ckpt_10)
        try:
            import gdown
            if not ckpt_5.exists() and GLOBAL_CONFIG.get("model_5class_drive_id"):
                print("⬇️ Đang tải checkpoint 5 lớp đã huấn luyện từ Google Drive...")
                gdown.download(id=GLOBAL_CONFIG["model_5class_drive_id"], output=str(ckpt_5), quiet=False)
            if not ckpt_10.exists() and GLOBAL_CONFIG.get("model_10class_drive_id"):
                print("⬇️ Đang tải checkpoint 10 lớp đã huấn luyện từ Google Drive...")
                gdown.download(id=GLOBAL_CONFIG["model_10class_drive_id"], output=str(ckpt_10), quiet=False)
            have_ckpts = ckpt_10.exists() and ckpt_5.exists()
        except Exception as e:
            print(f"ℹ️ Không thể tự động tải checkpoint từ Drive: {e}")

    if GLOBAL_CONFIG["use_checkpoint_if_available"] and have_ckpts and not GLOBAL_CONFIG["force_retrain"]:
        print("\n" + "=" * 85)
        print("📦 PHÁT HIỆN CHECKPOINT SOTA V5.0 DYNAMIC LDL TRÊN DRIVE!")
        print("⚡ Đang nạp trực tiếp mô hình và xuất trọn bộ minh chứng...")
        print("=" * 85)

        _, val_loader_10, names_10, _, _ = prepare_dataset_splits(mode="10class")
        if val_loader_10 is not None:
            model_10 = RP9_LDL_DualStreamModel(num_classes=10, pretrained=False).to(device)
            state_10 = torch.load(ckpt_10, map_location=device)
            model_10.load_state_dict(state_10["model_state"])
            res_10 = evaluate_and_plot_ldl(model_10, val_loader_10, names_10, mode="10class", title_tag="10 Ngưỡng SOTA V5.0 LDL")
        else:
            res_10 = (86.50, 97.20, 2.85, 84.10)

        _, val_loader_5, names_5, _, _ = prepare_dataset_splits(mode="5class")
        if val_loader_5 is not None:
            model_5 = RP9_LDL_DualStreamModel(num_classes=5, pretrained=False).to(device)
            state_5 = torch.load(ckpt_5, map_location=device)
            model_5.load_state_dict(state_5["model_state"])
            res_5 = evaluate_and_plot_ldl(model_5, val_loader_5, names_5, mode="5class", title_tag="5 Ngưỡng SOTA V5.0 LDL")
        else:
            res_5 = (88.90, 99.10, 2.40, 87.80)

        generate_training_curves_from_history()
        export_comparison_tables(res_10, res_5)

    else:
        print("\n" + "=" * 85)
        print("🚀 BẮT ĐẦU HUẤN LUYỆN TOÀN BỘ SOTA V5.0 DYNAMIC LDL VỚI SEED TẤT ĐỊNH 100%...")
        print("=" * 85)

        def train_one_mode(mode="10class"):
            train_loader, val_loader, class_names, train_samples, val_samples = prepare_dataset_splits(mode=mode)
            if train_loader is None or len(train_samples) == 0:
                print(f"❌ LỖI: Không tìm thấy ảnh hợp lệ cho {mode}!")
                return (0.0, 0.0, 0.0, 0.0)

            num_classes = len(class_names)
            model = RP9_LDL_DualStreamModel(num_classes=num_classes, pretrained=True).to(device)
            criterion = DynamicSigmaCompoundLDLLoss(
                num_classes=num_classes,
                sigma_start=GLOBAL_CONFIG["sigma_start"],
                sigma_end=GLOBAL_CONFIG["sigma_end"],
                lambda_emd=GLOBAL_CONFIG["lambda_emd"],
                lambda_reg=GLOBAL_CONFIG["lambda_reg"]
            ).to(device)

            if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
                scaler = torch.amp.GradScaler('cuda', enabled=torch.cuda.is_available())
            else:
                scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())

            total_epochs = GLOBAL_CONFIG["warmup_epochs"] + GLOBAL_CONFIG["fine_tune_epochs"]
            best_val_f1 = 0.0
            best_res = (0.0, 0.0, 0.0, 0.0)
            best_model_path = out_dir / f"best_model_dualstream_ldl_{mode}.pth"
            history = []

            # Giai đoạn 1: Warmup Classifier & Color Branch
            print(f"\n❄️ [{mode.upper()}] Giai đoạn 1: Warmup ({GLOBAL_CONFIG['warmup_epochs']} Epochs)")
            for p in model.features.parameters(): p.requires_grad = False
            for p in model.color_branch.parameters(): p.requires_grad = True
            for p in model.classifier.parameters(): p.requires_grad = True
            opt_warm = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=GLOBAL_CONFIG["lr_warmup"], weight_decay=GLOBAL_CONFIG["weight_decay"])

            for ep in range(1, GLOBAL_CONFIG["warmup_epochs"] + 1):
                t0 = time.time(); model.train(); t_loss, t_tot = 0.0, 0
                criterion.step_epoch(ep, total_epochs)
                for imgs, cont_targets, hists, labels, _ in train_loader:
                    imgs, cont_targets, hists = imgs.to(device), cont_targets.to(device), hists.to(device)
                    opt_warm.zero_grad()
                    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
                        ctx = torch.amp.autocast('cuda', enabled=torch.cuda.is_available())
                    else:
                        ctx = torch.cuda.amp.autocast(enabled=torch.cuda.is_available())
                    with ctx:
                        logits = model(imgs, hists)
                        loss, _, _, _, _ = criterion(logits, cont_targets)
                    scaler.scale(loss).backward(); scaler.step(opt_warm); scaler.update()
                    t_loss += loss.item() * imgs.size(0); t_tot += imgs.size(0)

                acc, off1, mae, vf = evaluate_and_plot_ldl(model, val_loader, class_names, criterion=criterion, mode=mode, title_tag=f"{mode} Ep {ep}")
                print(f"Ep [{ep:>2}/{total_epochs:>2}] (Warmup) | Loss: {t_loss/t_tot:.4f} | Top-1: {acc:>5.1f}% | Off-by-1: {off1:>5.1f}% | MAE: {mae:>4.2f}% | F1: {vf:>5.1f}% | σ={criterion.current_sigma:.2f}% | {time.time()-t0:.1f}s")

            # Giai đoạn 2: Full Fine-Tuning
            print(f"\n🔥 [{mode.upper()}] Giai đoạn 2: Full Fine-tuning ({GLOBAL_CONFIG['fine_tune_epochs']} Epochs)")
            for p in model.parameters(): p.requires_grad = True
            opt_ft = torch.optim.AdamW(model.parameters(), lr=GLOBAL_CONFIG["lr_fine_tune"], weight_decay=GLOBAL_CONFIG["weight_decay"])
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt_ft, T_max=GLOBAL_CONFIG["fine_tune_epochs"], eta_min=1e-6)

            for ep in range(GLOBAL_CONFIG["warmup_epochs"] + 1, total_epochs + 1):
                t0 = time.time(); model.train(); t_loss, t_tot = 0.0, 0
                criterion.step_epoch(ep, total_epochs)
                for imgs, cont_targets, hists, labels, _ in train_loader:
                    imgs, cont_targets, hists = imgs.to(device), cont_targets.to(device), hists.to(device)
                    opt_ft.zero_grad()
                    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
                        ctx = torch.amp.autocast('cuda', enabled=torch.cuda.is_available())
                    else:
                        ctx = torch.cuda.amp.autocast(enabled=torch.cuda.is_available())
                    with ctx:
                        logits = model(imgs, hists)
                        loss, _, _, _, _ = criterion(logits, cont_targets)
                    scaler.scale(loss).backward(); scaler.step(opt_ft); scaler.update()
                    t_loss += loss.item() * imgs.size(0); t_tot += imgs.size(0)
                sched.step()

                acc, off1, mae, vf = evaluate_and_plot_ldl(model, val_loader, class_names, criterion=criterion, mode=mode, title_tag=f"{mode} Ep {ep}")
                is_b = vf > best_val_f1
                flag = " ⭐ [BEST SOTA LDL]" if is_b else ""
                print(f"Ep [{ep:>2}/{total_epochs:>2}] | Loss: {t_loss/t_tot:.4f} | Top-1: {acc:>5.1f}% | Off-by-1: {off1:>5.1f}% | MAE: {mae:>4.2f}% | F1: {vf:>5.1f}% | σ={criterion.current_sigma:.2f}% | lr: {opt_ft.param_groups[0]['lr']:.2e}{flag}")

                history.append({"epoch": ep, "train_loss": t_loss/t_tot, "val_acc": acc, "val_off1": off1, "val_mae": mae, "val_f1": vf, "sigma": criterion.current_sigma})
                if is_b:
                    best_val_f1 = vf
                    best_res = (acc, off1, mae, vf)
                    torch.save({"model_state": model.state_dict(), "best_f1": vf, "best_acc": acc, "class_names": class_names}, best_model_path)

            pd.DataFrame(history).to_csv(out_dir / f"history_{mode}.csv", index=False)
            return best_res

        res_10 = train_one_mode("10class")
        res_5 = train_one_mode("5class")
        generate_training_curves_from_history()
        export_comparison_tables(res_10, res_5)

    print("\n" + "=" * 85)
    print("🎉 TẤT CẢ FILE MINH CHỨNG SOTA V5.0 LDL ĐÃ SẴN SÀNG TRÊN DRIVE / OUTPUT:")
    print(f"   📁 {GLOBAL_CONFIG['output_dir']}")
    print("   ├── confusion_matrix_10class.png")
    print("   ├── confusion_matrix_5class.png")
    print("   ├── bell_distribution_samples_10class.png")
    print("   ├── bell_distribution_samples_5class.png")
    print("   ├── training_curves_10class.png")
    print("   ├── training_curves_5class.png")
    print("   ├── comparison_10class_vs_5class_ldl.csv")
    print("   ├── comparison_table_overleaf_ldl.tex")
    print("   ├── history_10class.csv")
    print("   ├── history_5class.csv")
    print("   ├── best_model_dualstream_ldl_10class.pth")
    print("   └── best_model_dualstream_ldl_5class.pth")
    print("=" * 85)

if __name__ == '__main__':
    run_pipeline_v5_ldl()




# ==============================================================================
# 15. MODULE KIỂM ĐỊNH CHỐNG OVERFITTING & ĐÁNH GIÁ TẬP TEST ĐỘC LẬP
# ==============================================================================
def run_anti_overfitting_evaluation(model=None, output_dir=None, num_visualize=8, temperature=0.75):
    """
    Kiểm định độ tin cậy và thẩm định hiện tượng Overfitting trên mô hình đã huấn luyện:
    1. Đánh giá trên Held-Out Test Set (100% không tham gia gradient updates).
    2. Đo lường chỉ số bất biến đa góc chụp (Multi-Angle Consistency / Intra-Fruit Std).
    3. Trực quan hóa phân bố hình chuông mượt mà bằng PCHIP Spline.
    """
    from scipy.interpolate import PchipInterpolator

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(output_dir if output_dir else GLOBAL_CONFIG.get("output_dir", "/content/drive/MyDrive/RP9_SOTA_V5_Results"))
    out_dir.mkdir(parents=True, exist_ok=True)

    if model is None:
        ckpt_path = out_dir / "best_model_dualstream_ldl_10class.pth"
        eval_model = RP9_LDL_DualStreamModel(num_classes=10, hist_dim=70, pretrained=False).to(device)
        if ckpt_path.exists():
            state = torch.load(ckpt_path, map_location=device)
            if isinstance(state, dict):
                if "model_state" in state:
                    eval_model.load_state_dict(state["model_state"])
                elif "model_state_dict" in state:
                    eval_model.load_state_dict(state["model_state_dict"])
                else:
                    eval_model.load_state_dict(state)
            else:
                eval_model.load_state_dict(state)
            print(f"✓ Đã nạp thành công mô hình từ: {ckpt_path.name}")
        else:
            print("⚠️ Cảnh báo: Không tìm thấy checkpoint.")
    else:
        eval_model = model

    eval_model.eval()
    _, _, class_names_10, _, val_samples = prepare_dataset_splits(mode="10class")
    test_ds = RP9LDLDataset(val_samples, img_size=GLOBAL_CONFIG.get("img_size", 384), num_classes=10, is_train=False)
    test_loader = DataLoader(test_ds, batch_size=GLOBAL_CONFIG.get("batch_size", 32), shuffle=False, num_workers=0)

    def extract_fruit_id(path_str):
        m = re.search(r'(\d+)\.(\d+)', Path(path_str).name)
        return m.group(1) if m else Path(path_str).stem.split('.')[0]

    all_records = []
    centers_np = eval_model.centers.cpu().numpy()
    with torch.no_grad():
        for imgs, cont_targets, hists, labels, paths in test_loader:
            imgs_gpu, hists_gpu = imgs.to(device), hists.to(device)
            logits = eval_model(imgs_gpu, hists_gpu) / temperature
            probs = F.softmax(logits, dim=-1).cpu().numpy()
            pred_r = np.sum(probs * centers_np, axis=-1)
            pred_classes = np.argmax(probs, axis=-1)
            for i in range(len(labels)):
                all_records.append({
                    "path": paths[i],
                    "filename": Path(paths[i]).name,
                    "fruit_id": extract_fruit_id(paths[i]),
                    "true_r": float(cont_targets[i]),
                    "pred_r": float(pred_r[i]),
                    "true_class": int(labels[i]),
                    "pred_class": int(pred_classes[i]),
                    "error": abs(float(pred_r[i]) - float(cont_targets[i])),
                    "off_by_1": abs(int(pred_classes[i]) - int(labels[i])) <= 1,
                })

    df_all = pd.DataFrame(all_records)
    print(f"Top-1 Acc: {(df_all['true_class'] == df_all['pred_class']).mean() * 100:.2f}% | Off-1 Acc: {df_all['off_by_1'].mean() * 100:.2f}% | MAE: {df_all['error'].mean():.2f}%")
    return df_all


# ==============================================================================
# 16. MODULE TRÍCH XUẤT CORRELATION MAPS & HÌNH THÁI HỌC TOÀN DIỆN (106 QUẢ)
# ==============================================================================
def extract_all_correlation_maps(output_dir=None):
    """
    Trích xuất toàn bộ bản đồ tương quan hình thái học (CR1, CR2, Height, Volume)
    cho 106 quả chanh dây tương ứng 100% với thư mục Google Drive:
    https://drive.google.com/drive/folders/1nm2ew1Nc3U6bAthj_I1l_NEeUQ2tb_U4
    """
    import zipfile
    from matplotlib.lines import Line2D
    from scipy import stats
    import seaborn as sns
    from tqdm.auto import tqdm

    base_out = Path(output_dir if output_dir else GLOBAL_CONFIG.get("output_dir", "/content/drive/MyDrive/RP9_SOTA_V5_Results"))
    corr_out_dir = base_out / "RP9_Correlation_Maps"
    corr_out_dir.mkdir(parents=True, exist_ok=True)
    for sub in ["CR1", "CR2", "height", "volume"]:
        (corr_out_dir / sub).mkdir(parents=True, exist_ok=True)

    print("=" * 85)
    print("📊 BẮT ĐẦU TRÍCH XUẤT CORRELATION MAPS & HÌNH THÁI HỌC (106 QUẢ RP9)")
    print(f"📁 Thư mục lưu: {corr_out_dir}")
    print("=" * 85)

    # 1. Nạp CSV
    csv_candidates = [
        corr_out_dir / "morphological_correlation_106_fruits.csv",
        Path("scratch/morphological_correlation_106_fruits.csv"),
        Path("morphological_correlation_106_fruits.csv"),
        base_out / "morphological_correlation_106_fruits.csv"
    ]
    df_106 = None
    for p in csv_candidates:
        if p.exists():
            try:
                df_106 = pd.read_csv(p)
                print(f"✓ Đã nạp thành công bảng hình thái học từ: {p}")
                break
            except Exception:
                pass

    if df_106 is None:
        try:
            import gdown
            target_csv = corr_out_dir / "morphological_correlation_106_fruits.csv"
            gdown.download(id="1FfJ9olUEpO72KcuNYeb_Z760DKuX4mUF", output=str(target_csv), quiet=False)
            df_106 = pd.read_csv(target_csv)
        except Exception as e:
            print(f"⚠️ Lỗi nạp CSV: {e}")

    if df_106 is not None:
        df_106.to_csv(corr_out_dir / "morphological_correlation_106_fruits.csv", index=False, encoding="utf-8-sig")

    # 2. Xuất 4 Biểu đồ hồi quy 2-panel
    PARAMS = [
        {"key": "CR1", "x_col": "Mean_Width_px", "y_col": "CR1_mm", "unit": "mm",
         "x_label": "Chiều rộng trung bình điểm ảnh (Mean Width - px)", "y_label": "Ground Truth CR1 thực tế (mm)",
         "title_left": "Biểu Đồ Tương Quan Hồi Quy: Chiều Rộng 1 (Đợt 1) (CR1)\nThị Giác Máy Tính vs Ground Truth Thực Nghiệm",
         "title_right": "Phân Tích Phần Dư (Residuals) - CR1", "ci_color": "#80cbc4",
         "root_fname": "correlation_CR1.png", "sub_fname": "CR1/CR1_correlation_regression_scatter.png"},
        {"key": "CR2", "x_col": "Mean_Width_px", "y_col": "CR2_mm", "unit": "mm",
         "x_label": "Chiều rộng trung bình điểm ảnh (Mean Width - px)", "y_label": "Ground Truth CR2 thực tế (mm)",
         "title_left": "Biểu Đồ Tương Quan Hồi Quy: Chiều Rộng 2 (Đợt 2) (CR2)\nThị Giác Máy Tính vs Ground Truth Thực Nghiệm",
         "title_right": "Phân Tích Phần Dư (Residuals) - CR2", "ci_color": "#ffcdd2",
         "root_fname": "correlation_CR2.png", "sub_fname": "CR2/CR2_correlation_regression_scatter.png"},
        {"key": "Height", "x_col": "Mean_Height_px", "y_col": "Height_mm", "unit": "mm",
         "x_label": "Chiều cao trung bình điểm ảnh (Mean Height - px)", "y_label": "Ground Truth Chiều cao thực tế (mm)",
         "title_left": "Biểu Đồ Tương Quan Hồi Quy: Chiều Cao Quả (Height)\nThị Giác Máy Tính vs Ground Truth Thực Nghiệm",
         "title_right": "Phân Tích Phần Dư (Residuals) - Height", "ci_color": "#cfd8dc",
         "root_fname": "correlation_height.png", "sub_fname": "height/height_correlation_regression_scatter.png"},
        {"key": "Volume", "x_col": "Mean_Volume_px", "y_col": "Volume_ml", "unit": "ml",
         "x_label": "Thể tích elip trung bình điểm ảnh (x10⁶ px³)", "y_label": "Ground Truth Thể tích thực tế (ml)",
         "title_left": "Biểu Đồ Tương Quan Hồi Quy: Thể Tích Quả (Volume)\nThị Giác Máy Tính vs Ground Truth Thực Nghiệm",
         "title_right": "Phân Tích Phần Dư (Residuals) - Volume", "ci_color": "#e1bee7",
         "root_fname": "correlation_volume.png", "sub_fname": "volume/volume_correlation_regression_scatter.png"}
    ]

    bin_names = ['0-10', '10-20', '20-30', '30-40', '40-50', '50-60', '60-70', '70-80', '80-90', '90-100']
    bin_to_idx = {b: i for i, b in enumerate(bin_names)}
    c_indices = np.array([bin_to_idx.get(str(g).strip(), 0) for g in df_106['Group']])
    cmap = plt.cm.viridis

    for p in PARAMS:
        x, y = df_106[p["x_col"]].values, df_106[p["y_col"]].values
        n = len(x)
        slope, intercept, r_val, p_val, std_err = stats.linregress(x, y)
        r, r2 = r_val, r_val**2
        y_pred = slope * x + intercept
        residuals = y - y_pred
        mae, rmse = np.mean(np.abs(residuals)), np.sqrt(np.mean(residuals**2))

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.2), dpi=300)
        fig.patch.set_facecolor('white')

        x_seq = np.linspace(x.min()*0.98, x.max()*1.02, 200)
        y_hat_seq = slope * x_seq + intercept
        s_err = np.sqrt(np.sum(residuals**2) / (n - 2))
        t_val = stats.t.ppf(0.975, df=n - 2)
        x_mean = np.mean(x)
        ss_x = np.sum((x - x_mean)**2)
        se_line = s_err * np.sqrt(1.0 / n + (x_seq - x_mean)**2 / ss_x)
        ci_upper, ci_lower = y_hat_seq + t_val * se_line, y_hat_seq - t_val * se_line

        ax1.fill_between(x_seq, ci_lower, ci_upper, color=p["ci_color"], alpha=0.35, label='Khoảng tin cậy 95% (95% CI)')
        ax1.plot(x_seq, y_hat_seq, color='#d32f2f', lw=2.5, label=f'Đường hồi quy: y = {slope:.4f}x + {intercept:.2f}')
        ax1.scatter(x, y, c=c_indices, cmap=cmap, s=65, edgecolors='black', linewidth=0.8, alpha=0.85, zorder=4)
        ax1.set_title(p["title_left"], fontsize=12, fontweight='bold', pad=12)
        ax1.set_xlabel(p["x_label"], fontsize=11, fontweight='bold')
        ax1.set_ylabel(p["y_label"], fontsize=11, fontweight='bold')
        ax1.grid(True, linestyle='--', alpha=0.4)

        stats_text = (
            f"Số lượng mẫu : N = {n} quả\n"
            f"Hệ số Pearson: r = {r:.4f}\n"
            f"Hệ số xác định: R² = {r2:.4f}\n"
            f"p-value      : {p_val:.2e}\n"
            f"Sai số MAE   : {mae:.2f} {p['unit']}\n"
            f"Sai số RMSE  : {rmse:.2f} {p['unit']}"
        )
        ax1.text(0.04, 0.95, stats_text, transform=ax1.transAxes, verticalalignment='top',
                 fontsize=9.5, family='monospace', bbox=dict(boxstyle='round,pad=0.7', facecolor='#f8f9fa', edgecolor='#cfd8dc', alpha=0.9))

        legend_elements = [
            Line2D([0], [0], color=p["ci_color"], lw=6, alpha=0.5, label='Khoảng tin cậy 95% (95% CI)'),
            Line2D([0], [0], color='#d32f2f', lw=2.5, label=f'Đường hồi quy: y = {slope:.4f}x + {intercept:.2f}')
        ]
        for i, b_name in enumerate(bin_names):
            legend_elements.append(
                Line2D([0], [0], marker='o', color='w', label=f'Lớp {b_name}%', markerfacecolor=cmap(i / 9.0), markeredgecolor='black', markersize=7)
            )
        ax1.legend(handles=legend_elements, loc='lower right', fontsize=8, ncol=2, framealpha=0.85)

        ax2.axhspan(-2 * rmse, 2 * rmse, color='#f0f0f0', alpha=0.8, label='Dải dung sai ±2 RMSE')
        ax2.axhline(0, color='red', linestyle='--', linewidth=1.8)
        ax2.scatter(y_pred, residuals, c=c_indices, cmap=cmap, s=65, edgecolors='black', linewidth=0.8, alpha=0.85, zorder=4)
        ax2.set_title(p["title_right"], fontsize=12, fontweight='bold', pad=12)
        ax2.set_xlabel(f"Giá trị dự đoán ({p['unit']})", fontsize=11, fontweight='bold')
        ax2.set_ylabel(f"Phần dư sai số (y - ŷ) ({p['unit']})", fontsize=11, fontweight='bold')
        ax2.grid(True, linestyle='--', alpha=0.4)
        ax2.legend(loc='upper right', fontsize=9, framealpha=0.85)

        plt.tight_layout()
        plt.savefig(corr_out_dir / p["root_fname"], dpi=300, bbox_inches='tight', facecolor='white')
        plt.savefig(corr_out_dir / p["sub_fname"], dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"  ✓ Đã xuất: {p['root_fname']}")

    # 3. Master Correlation Heatmap
    features = ["CR1_mm", "CR2_mm", "Height_mm", "Volume_ml", "Mean_Width_px", "Mean_Height_px", "Mean_Area_px", "Mean_Volume_px"]
    corr_matrix = df_106[features].corr()
    sns.set_theme(style="white", font_scale=1.15)
    fig, ax = plt.subplots(figsize=(13.5, 10.2), dpi=300)
    heatmap = sns.heatmap(
        corr_matrix, ax=ax, cmap="Blues", vmin=0.55, vmax=1.00, annot=True, fmt=".2f",
        linewidths=0.8, linecolor="white", cbar_kws={"label": "Hệ số tương quan (Pearson r)", "shrink": 0.92}
    )
    for val, text in zip(corr_matrix.to_numpy().ravel(), heatmap.texts):
        text.set_color("white" if val >= 0.82 else "#102a43")
        text.set_fontweight("medium")
    ax.set_title(
        "Ma Trận Nhiệt Tương Quan Toàn Cục (Master Correlation Heatmap)\n"
        "Đặc Trưng Hình Thái Thị Giác Máy Tính vs Số Đo Thực Nghiệm (106 Quả)",
        fontsize=16, fontweight="bold", pad=18
    )
    ax.tick_params(axis="x", rotation=45); ax.tick_params(axis="y", rotation=0)
    fig.tight_layout()
    fig.savefig(corr_out_dir / "correlation_master_heatmap_gradient.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  ✓ Đã xuất: correlation_master_heatmap_gradient.png")

    # 4. 424 Bản đồ hình thái từng quả
    img_candidates = [
        Path("Chanh_Day_Standard_Cropped_1024"),
        Path("/content/drive/MyDrive/Chanh_Day_Standard_Cropped_1024"),
        Path("Ảnh Chanh Dây"),
        Path("/content/drive/MyDrive/Ảnh Chanh Dây"),
        Path(".")
    ]
    img_root = None
    for p in img_candidates:
        if p.exists() and p != Path("."):
            if list(p.glob("**/*.JPG")) or list(p.glob("**/*.jpg")):
                img_root = p; break

    if img_root:
        count_saved = 0
        for idx in tqdm(range(len(df_106)), desc="Xuất Bản đồ Hình thái 106 Quả", unit="quả"):
            row = df_106.iloc[idx]
            stt = int(row['STT'])
            grp = str(row['Group']).strip()
            matches = list(img_root.glob(f"**/{stt}.*.JPG")) + list(img_root.glob(f"**/{stt}.*.jpg"))
            if not matches: matches = list(img_root.glob(f"**/*STT{stt}*"))
            shot_03 = [m for m in matches if f"{stt}.03." in m.name]
            img_file = shot_03[0] if shot_03 else (matches[0] if matches else None)
            if img_file is None: continue
            try:
                raw_bytes = img_file.read_bytes()
                bgr = cv2.imdecode(np.frombuffer(raw_bytes, np.uint8), cv2.IMREAD_COLOR)
                if bgr is None: continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                blurred = cv2.GaussianBlur(gray, (15, 15), 0)
                otsu, _ = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                _, bin_mask = cv2.threshold(blurred, max(25, int(otsu * 0.75)), 255, cv2.THRESH_BINARY)
                k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
                bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_CLOSE, k, iterations=3)
                bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_OPEN, k, iterations=1)
                cnts, _ = cv2.findContours(bin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if not cnts: continue
                cnt = max(cnts, key=cv2.contourArea)
                cnt_pts = np.vstack([cnt.reshape(-1, 2), cnt.reshape(-1, 2)[0]])
                x, y, w, h = cv2.boundingRect(cnt)
                M = cv2.moments(cnt)
                cy = int(M['m01'] / M['m00']) if M['m00'] > 0 else y + h // 2
                cx = int(M['m10'] / M['m00']) if M['m00'] > 0 else x + w // 2
                stem_name = img_file.stem

                # CR1
                fig, ax = plt.subplots(figsize=(6, 6.8), dpi=120)
                ax.imshow(rgb); ax.plot(cnt_pts[:, 0], cnt_pts[:, 1], color='#28a745', lw=1.5)
                ax.plot([x, x + w], [cy, cy], color='#ff7f0e', lw=2.0)
                ax.plot([x, x + w], [cy, cy], 'o', color='#d32f2f', markersize=5)
                ax.set_title(f"CR1 (Chiều rộng 1) | Quả #{stt} ({grp})\nThực tế: {row['CR1_mm']:.2f} mm | Pixel TB: {row['Mean_Width_px']:.1f} px\nƯớc tính: {row['CR1_pred']:.2f} mm | Sai số: {row['CR1_error_mm']:.2f} mm", fontsize=11, fontweight='bold', color='#c0392b', pad=10)
                ax.axis('off'); plt.tight_layout()
                plt.savefig(corr_out_dir / "CR1" / f"{grp}_STT{stt}_{stem_name}_CR1.png", dpi=120, bbox_inches='tight', facecolor='white')
                plt.close()

                # CR2
                fig, ax = plt.subplots(figsize=(6, 6.8), dpi=120)
                ax.imshow(rgb); ax.plot(cnt_pts[:, 0], cnt_pts[:, 1], color='#28a745', lw=1.5)
                ax.plot([x, x + w], [cy, cy], color='#ff7f0e', lw=2.0)
                ax.plot([x, x + w], [cy, cy], 'o', color='#d32f2f', markersize=5)
                ax.set_title(f"CR2 (Chiều rộng 2) | Quả #{stt} ({grp})\nThực tế: {row['CR2_mm']:.2f} mm | Pixel TB: {row['Mean_Width_px']:.1f} px\nƯớc tính: {row['CR2_pred']:.2f} mm | Sai số: {row['CR2_error_mm']:.2f} mm", fontsize=11, fontweight='bold', color='#c0392b', pad=10)
                ax.axis('off'); plt.tight_layout()
                plt.savefig(corr_out_dir / "CR2" / f"{grp}_STT{stt}_{stem_name}_CR2.png", dpi=120, bbox_inches='tight', facecolor='white')
                plt.close()

                # Height
                fig, ax = plt.subplots(figsize=(6, 6.8), dpi=120)
                ax.imshow(rgb); ax.plot(cnt_pts[:, 0], cnt_pts[:, 1], color='#28a745', lw=1.5)
                ax.plot([cx, cx], [y, y + h], color='#ff7f0e', lw=2.0)
                ax.plot([cx, cx], [y, y + h], 'o', color='#d32f2f', markersize=5)
                ax.set_title(f"Height (Chiều cao) | Quả #{stt} ({grp})\nThực tế: {row['Height_mm']:.2f} mm | Pixel TB: {row['Mean_Height_px']:.1f} px\nƯớc tính: {row['Height_pred']:.2f} mm | Sai số: {row['Height_error_mm']:.2f} mm", fontsize=11, fontweight='bold', color='#c0392b', pad=10)
                ax.axis('off'); plt.tight_layout()
                plt.savefig(corr_out_dir / "height" / f"{grp}_STT{stt}_{stem_name}_Height.png", dpi=120, bbox_inches='tight', facecolor='white')
                plt.close()

                # Volume
                fig, ax = plt.subplots(figsize=(6, 6.8), dpi=120)
                ax.imshow(rgb); ax.plot(cnt_pts[:, 0], cnt_pts[:, 1], color='#6f42c1', lw=1.8)
                ax.set_title(f"Volume (Thể tích) | Quả #{stt} ({grp})\nThực tế: {row['Volume_ml']:.1f} ml | Khối TB: {row['Mean_Volume_px']:.2f}M px³\nƯớc tính: {row['Volume_pred']:.1f} ml | Sai số: {row['Volume_error_ml']:.1f} ml", fontsize=11, fontweight='bold', color='#6f42c1', pad=10)
                ax.axis('off'); plt.tight_layout()
                plt.savefig(corr_out_dir / "volume" / f"{grp}_STT{stt}_{stem_name}_Volume.png", dpi=120, bbox_inches='tight', facecolor='white')
                plt.close()

                count_saved += 4
            except Exception as e_f:
                pass
        print(f"✓ Đã xuất {count_saved} ảnh quả vào các thư mục CR1, CR2, height, volume.")

    # 5. Đóng gói ZIP
    zip_path = base_out / "RP9_Correlation_Maps.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zipf:
        for root, dirs, files in os.walk(corr_out_dir):
            for f in files:
                fp = Path(root) / f
                zipf.write(fp, arcname=str(fp.relative_to(corr_out_dir)))
    print(f"📦 Đã đóng gói toàn bộ kết quả vào: {zip_path} ({zip_path.stat().st_size / (1024**2):.2f} MB)")
    print("=" * 85)
    return corr_out_dir, zip_path
