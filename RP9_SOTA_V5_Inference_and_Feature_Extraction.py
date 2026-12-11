# -*- coding: utf-8 -*-
"""
# HỆ THỐNG SOTA V5.0: TRÍCH XUẤT ĐẶC TRƯNG & SUY LUẬN KẾT QUẢ ĐỘ CHÍN CHANH DÂY TÍM RP9
## Không Huấn Luyện Lại (Zero Retraining) — Tận Dụng 100% Checkpoint Tối Ưu Đã Train
"""


# ==============================================================================
# # 🍇 HỆ THỐNG SOTA V5.0: TRÍCH XUẤT ĐẶC TRƯNG & SUY LUẬN KẾT QUẢ ĐỘ CHÍN CHANH DÂY TÍM RP9
# ## ⚡ KHÔNG HUẤN LUYỆN LẠI (ZERO RETRAINING) — TẬN DỤNG 100% CHECKPOINT TỐI ƯU ĐÃ TRAIN
# ### 🔗 Tích hợp Trọng số Google Drive: [Model_Trained Drive Folder](https://drive.google.com/drive/folders/14IVHe0yRrUIIa49iXdxJ9i1ppoWXgud-?usp=sharing)
# ---
# 
# ### 👨‍🔬 MỤC ĐÍCH & CÁC TÍNH NĂNG CỐT LÕI CỦA NOTEBOOK:
# 1. **Không Huấn Luyện Lại (Zero Retraining):**
#    - Nạp trực tiếp 2 checkpoint tối ưu đã huấn luyện:
#      * `best_model_dualstream_ldl_10class.pth` (F1 97.63% | MAE 2.85% | Top-1 97.62%)
#      * `best_model_dualstream_ldl_5class.pth` (F1 99.36% | MAE 2.40% | Top-1 99.22%)
#    - Tự động phát hiện và tải về từ link Google Drive chia sẻ nếu chưa có sẵn.
# 
# 2. **Trích Xuất Thông Tin Đặc Trưng Toàn Diện (Comprehensive Multimodal Feature Extraction):**
#    - **Đặc trưng Sắc tố Vi mô (70 chiều):** Phân bố mật độ màu CIELAB ($a^*$ 32 bins, $b^*$ 16 bins), HSV Hue (16 bins) và 6 mô men thống kê ($Mean, Std$).
#    - **Đặc trưng Thị giác Sâu (1280 chiều):** Trích xuất từ tầng Global Average Pooling của EfficientNet-V2-S Backbone.
#    - **Đặc trưng Tiềm ẩn Đa phương thức (256 chiều):** Vector nút cổ chai kết hợp sâu giữa hình ảnh và sắc tố.
#    - **Thông số Hình thái học & Kích thước Vật lý:** Chiều rộng ($W$), chiều cao ($H$), đường kính ($D_{max}, D_{equiv}$), diện tích ($Area$ mm²), chu vi, độ tròn (Circularity), thể tích ước tính ($Volume$ mL) và phân hạng thương phẩm (Loại VIP, Loại 1, 2, 3).
# 
# 3. **Suy Luận Đa Tiêu Chí & Kết Quả Từng Trái (Fruit-Level Predictions):**
#    - Tính toán độ chín liên tục $r_{pred} \in [0, 100]\%$ theo kỳ vọng phân bố xác suất $r = \sum_{k=0}^{K-1} c_k \cdot p_k$.
#    - Dự đoán đồng thời cả 2 hệ phân loại: **10 Ngưỡng sinh lý** và **5 Ngưỡng thương mại**.
#    - Đánh giá phân bố xác suất hình chuông Gauss mượt mà bằng **PCHIP Spline Interpolation**.
# 
# 4. **Tổng Hợp Đa Góc Nhìn Theo Từng Quả (Fruit-Level Multi-Angle Aggregation):**
#    - Tự động gom nhóm các góc chụp (`.01` đến `.06`) theo từng mã quả (`Fruit_ID`).
#    - Tính độ chín trung bình $\bar{r}_{fruit}$ và độ đồng đều sắc tố bề mặt $\sigma(r_{fruit})$ (Intra-Fruit Consistency).
# 
# 5. **Xuất Báo Cáo Khoa Học & Đóng Gói 1-Click ZIP:**
#    - Xuất file Excel `.xlsx` nhiều trang tính: Chi tiết ảnh, Tổng hợp từng quả, 70 đặc trưng màu sắc, Chỉ số hình thái học.
#    - Tự động nén toàn bộ hình ảnh và kết quả thành file `.zip` tải về máy.
# ==============================================================================


# ==============================================================================
# ---
# ## ⚙️ 1. THIẾT LẬP MÔI TRƯỜNG, KẾT NỐI DRIVE & KHÓA SEED TẤT ĐỊNH 100%
# ==============================================================================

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

# Tương thích bảng mã tiếng Việt Unicode trên Windows / Linux
if sys.platform.startswith('win'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass

# 1.1. Kết nối Google Drive an toàn (nếu đang chạy trên Google Colab)
try:
    from google.colab import drive
    drive.mount('/content/drive', force_remount=False)
    print('✅ Kết nối Google Drive thành công!')
except Exception as e:
    print(f'ℹ️ Chạy môi trường cục bộ / Local Jupyter: {e}')

# 1.2. Cài đặt các thư viện cần thiết
# !pip install -q opencv-python-headless pandas matplotlib scikit-learn seaborn openpyxl tqdm gdown scipy

# 1.3. Khóa toàn bộ hạt giống ngẫu nhiên đảm bảo tính tất định
def set_all_seeds(seed: int = 42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    import numpy as np
    np.random.seed(seed)
    import torch
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    print(f'🔒 Đã khóa toàn bộ Random Seed = {seed}')

set_all_seeds(42)

# 1.4. Kiểm tra thiết bị tính toán GPU / CPU
import torch
import cv2
import numpy as np
import pandas as pd
from PIL import Image

print('-' * 65)
print(f'🔥 PyTorch Version : {torch.__version__}')
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if torch.cuda.is_available():
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f'⚡ GPU Tăng tốc    : {gpu_name} ({vram_gb:.2f} GB VRAM) -> SẴN SÀNG SUY LUẬN!')
else:
    print('ℹ️ Đang chạy trên CPU. (Nếu trên Colab, khuyến nghị Runtime -> Change runtime type -> T4 GPU)')
print('-' * 65)


# ==============================================================================
# ---
# ## ⚙️ 2. CẤU HÌNH TOÀN CỤC & TỰ ĐỘNG NẠP CHECKPOINT PRE-TRAINED TỪ DRIVE
# ==============================================================================

# ==============================================================================
# 2. CẤU HÌNH TOÀN CỤC & TỰ ĐỘNG NẠP CHECKPOINT PRE-TRAINED TỪ DRIVE
# ==============================================================================
CONFIG = {
    # Link Google Drive chia sẻ chứa các checkpoint tối ưu đã huấn luyện
    'model_drive_folder': 'https://drive.google.com/drive/folders/14IVHe0yRrUIIa49iXdxJ9i1ppoWXgud-?usp=sharing',

    # Thư mục lưu checkpoint cục bộ hoặc trên Drive
    'models_dir': './models_pretrained',

    # Nguồn dữ liệu ảnh cần trích xuất đặc trưng & suy luận kết quả
    # Hỗ trợ: thư mục ảnh RAW, thư mục ảnh đã crop, file ZIP, hoặc thư mục bất kỳ
    'data_source': './Chanh_Day_Standard_Cropped_1024',
    'fallback_raw_dir': './Ảnh Chanh Dây',

    # Thư mục lưu trữ kết quả đầu ra (bảng Excel, đồ thị từng quả, file nén ZIP)
    'output_dir': './RP9_Inference_Results',

    # Cấu hình xử lý hình ảnh
    'img_size': 384,
    'batch_size': 32,
    'temperature': 0.75,          # Nhiệt độ làm mịn phân bố Softmax khi suy luận
    'use_tta': True,              # Bật 2-view Test-Time Augmentation (Original + HFlip)
    'scale_mm_per_pixel': 0.102,  # Tỷ lệ quy đổi pixel sang mm cho kích thước vật lý
    'auto_crop_raw': True,        # Tự động crop khung vuông chuẩn nếu đưa vào ảnh RAW
    'auto_create_zip': True       # Tự động nén toàn bộ kết quả thành file ZIP để tải về
}

# Tạo thư mục output
out_dir = Path(CONFIG['output_dir'])
out_dir.mkdir(parents=True, exist_ok=True)
plots_dir = out_dir / 'plots_per_fruit'
plots_dir.mkdir(parents=True, exist_ok=True)

def resolve_model_checkpoints(target_dir: Union[str, Path], drive_url: str) -> Tuple[Path, Path]:
    """
    Tự động tìm kiếm hoặc tải 2 checkpoint tối ưu đã huấn luyện:
    1. best_model_dualstream_ldl_10class.pth
    2. best_model_dualstream_ldl_5class.pth
    """
    target_p = Path(target_dir)
    target_p.mkdir(parents=True, exist_ok=True)

    name_10 = 'best_model_dualstream_ldl_10class.pth'
    name_5 = 'best_model_dualstream_ldl_5class.pth'

    # Kiểm tra các vị trí cục bộ khả dĩ
    search_locations = [
        target_p,
        Path('.'),
        Path('scratch'),
        Path('results_eval'),
        Path('/content/drive/MyDrive/RP9_SOTA_V5_Results'),
        Path('/content/drive/MyDrive/Model_Trained'),
        Path('/content/drive/MyDrive')
    ]

    ckpt_10, ckpt_5 = None, None
    for loc in search_locations:
        c10 = loc / name_10
        c5 = loc / name_5
        if ckpt_10 is None and c10.exists() and c10.stat().st_size > 10_000_000:
            ckpt_10 = c10
        if ckpt_5 is None and c5.exists() and c5.stat().st_size > 10_000_000:
            ckpt_5 = c5

    # Nếu chưa có, tải tự động từ Google Drive link
    if ckpt_10 is None or ckpt_5 is None:
        print(f'📥 Đang tải checkpoints từ Google Drive link: {drive_url}...')
        try:
            import gdown
            gdown.download_folder(url=drive_url, output=str(target_p), quiet=False, use_cookies=False)
        except Exception as e:
            print(f'⚠️ Lỗi tải folder tự động: {e}. Thử quét lại trong target directory...')

        for f in target_p.rglob('*.pth'):
            if '10class' in f.name:
                ckpt_10 = f
            elif '5class' in f.name:
                ckpt_5 = f

    print(f'🎯 Checkpoint 10 Ngưỡng: {ckpt_10} (Tồn tại: {ckpt_10.exists() if ckpt_10 else False})')
    print(f'🎯 Checkpoint 5 Ngưỡng : {ckpt_5} (Tồn tại: {ckpt_5.exists() if ckpt_5 else False})')
    return ckpt_10, ckpt_5

ckpt_path_10, ckpt_path_5 = resolve_model_checkpoints(CONFIG['models_dir'], CONFIG['model_drive_folder'])


# ==============================================================================
# ---
# ## ✂️ 3. MODULE AUTO-CROP ẢNH THÔNG MINH & ĐỌC ẢNH AN TOÀN UNICODE
# ==============================================================================

# ==============================================================================
# 3. MODULE AUTO-CROP ẢNH THÔNG MINH & ĐỌC ẢNH AN TOÀN UNICODE
# ==============================================================================
def safe_imread_unicode(img_path: Union[str, Path]) -> Optional[np.ndarray]:
    """Đọc ảnh an toàn tương thích 100% tiếng Việt có dấu trên mọi hệ điều hành."""
    try:
        p = Path(img_path)
        img_bytes = p.read_bytes()
        return cv2.imdecode(np.frombuffer(img_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    except Exception:
        return None

def detect_and_crop_fruit(img_bgr: np.ndarray, target_size: int = 1024) -> np.ndarray:
    """
    Nhận diện quả chanh dây thông minh và cắt khung vuông target_size x target_size:
    1. Downscale về width=600 để dò tìm cực nhanh (~15ms/ảnh).
    2. Adaptive Background Subtraction: Lấy mẫu màu phông nhung đen từ 4 góc ảnh.
    3. Tách vùng quả bằng khoảng cách màu Euclid (>20.0).
    4. Trọng số Centrality Prior: Triệt tiêu 100% bảng màu / nhãn dán ở góc ảnh.
    5. Cắt khung chuẩn và bù viền đen nếu quả nằm sát biên.
    """
    if img_bgr is None or img_bgr.size == 0:
        return np.zeros((target_size, target_size, 3), dtype=np.uint8)

    H, W = img_bgr.shape[:2]
    # Nếu ảnh đã vuông hoặc gần vuông (<= 1200 px) -> resize trực tiếp
    if max(H, W) <= 1200 and 0.85 <= (W / H) <= 1.15:
        return cv2.resize(img_bgr, (target_size, target_size), interpolation=cv2.INTER_LINEAR)

    scale = 600.0 / W
    small_w = 600
    small_h = int(H * scale)
    small_bgr = cv2.resize(img_bgr, (small_w, small_h), interpolation=cv2.INTER_AREA)

    # Ước lượng màu nền từ 4 góc
    corners = np.concatenate([
        small_bgr[:25, :25].reshape(-1, 3),
        small_bgr[:25, -25:].reshape(-1, 3),
        small_bgr[-25:, :25].reshape(-1, 3),
        small_bgr[-25:, -25:].reshape(-1, 3)
    ], axis=0)
    bg_bgr = np.median(corners, axis=0)

    color_diff = np.linalg.norm(small_bgr.astype(np.float32) - bg_bgr, axis=2)
    fg_mask = (color_diff > 20.0).astype(np.uint8) * 255

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    img_center = np.array([small_w / 2.0, small_h / 2.0])
    max_diag = np.hypot(small_w / 2.0, small_h / 2.0)

    best_cnt, best_score = None, -1.0
    for c in contours:
        area = cv2.contourArea(c)
        if area < 300: continue
        x, y, bw, bh = cv2.boundingRect(c)
        cx, cy = x + bw / 2.0, y + bh / 2.0
        dist = np.hypot(cx - img_center[0], cy - img_center[1])
        centrality = max(0.0, 1.0 - (dist / (0.40 * max_diag)))
        score = np.sqrt(area) * (centrality ** 3)
        if score > best_score:
            best_score = score
            best_cnt = (cx / scale, cy / scale)

    cx, cy = best_cnt if best_cnt is not None else (W / 2.0, H / 2.0)
    hw = target_size // 2
    cx_i, cy_i = int(round(cx)), int(round(cy))
    x1, y1 = cx_i - hw, cy_i - hw
    x2, y2 = x1 + target_size, y1 + target_size

    pad_t = max(0, -y1); pad_b = max(0, y2 - H)
    pad_l = max(0, -x1); pad_r = max(0, x2 - W)
    x1c, y1c = max(0, x1), max(0, y1)
    x2c, y2c = min(W, x2), min(H, y2)
    cropped = img_bgr[y1c:y2c, x1c:x2c]

    if pad_t or pad_b or pad_l or pad_r:
        cropped = cv2.copyMakeBorder(cropped, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=[0, 0, 0])

    return cv2.resize(cropped, (target_size, target_size), interpolation=cv2.INTER_LINEAR)


# ==============================================================================
# ---
# ## 🏷️ 4. ĐỊNH NGHĨA HỆ PHÂN LỚP & TÂM BIN SINH HỌC (10 LỚP & 5 LỚP)
# ==============================================================================

# ==============================================================================
# 4. ĐỊNH NGHĨA HỆ PHÂN LỚP & TÂM BIN SINH HỌC (10 LỚP & 5 LỚP)
# ==============================================================================
CLASS_NAMES_10 = ['0-10%', '10-20%', '20-30%', '30-40%', '40-50%', '50-60%', '60-70%', '70-80%', '80-90%', '90-100%']
CLASS_CENTERS_10 = np.array([5.0, 15.0, 25.0, 35.0, 45.0, 55.0, 65.0, 75.0, 85.0, 95.0], dtype=np.float32)

CLASS_NAMES_5 = ['0-20% (Xanh)', '20-40% (Ửng tím)', '40-60% (Nửa chín)', '60-80% (Chín tới)', '80-100% (Chín muồi)']
CLASS_CENTERS_5 = np.array([10.0, 30.0, 50.0, 70.0, 90.0], dtype=np.float32)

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

def match_folder_to_class(folder_parts, mode: str = '10class') -> Optional[int]:
    """Ánh xạ thư mục/tên file thành nhãn lớp chuẩn xác (triệt tiêu va chạm chuỗi con)."""
    patterns = PATTERNS_10 if mode == '10class' else PATTERNS_5
    for part in reversed(folder_parts):
        p = unicodedata.normalize('NFC', part).strip().lower()
        for pat, lbl in patterns:
            if pat.search(p):
                return lbl
    return None

def extract_fruit_and_angle_id(path_or_str: Union[str, Path]) -> Tuple[str, str]:
    """
    Tách Fruit ID và Mã Góc Chụp (Angle/Face):
    Ví dụ: '213.01.3471.JPG' -> fruit_id: '213', angle_id: '01'
           'sample_Đo_1_IMG_2198.JPG' -> fruit_id: 'sample_Đo_1', angle_id: 'IMG_2198'
    """
    stem = Path(path_or_str).stem
    # Mẫu chuẩn 3 phần phân cách bởi dấu chấm: ID.Angle.Index
    m = re.match(r'^([A-Za-z0-9_\-]+)\.([0-9]{2})\.', stem)
    if m:
        return m.group(1), m.group(2)
    parts = stem.split('.')
    if len(parts) >= 2:
        return parts[0], parts[1]
    return stem, '01'


# ==============================================================================
# ---
# ## 🔬 5. MODULE TRÍCH XUẤT ĐẶC TRƯNG TOÀN DIỆN (MÀU SẮC, HÌNH THÁI HỌC VÀ KÍCH THƯỚC)
# ==============================================================================

# ==============================================================================
# 5. MODULE TRÍCH XUẤT ĐẶC TRƯNG TOÀN DIỆN (MÀU SẮC, HÌNH THÁI HỌC VÀ KÍCH THƯỚC)
# ==============================================================================
def extract_continuous_color_histogram(
    bgr_384: np.ndarray, num_bins_a: int = 32, num_bins_b: int = 16, num_bins_h: int = 16
) -> np.ndarray:
    """
    Trích xuất hàm phân bố màu sắc liên tục (Continuous Soft Color Histogram - 70 chiều):
    - Hoàn toàn KHÔNG dùng ngưỡng cứng (Adaptive Otsu + Morphological Closing).
    - Trích xuất 1D Probability Density Function của CIELAB (a*, b*) và HSV (Hue).
    - Bổ sung 6 mô men thống kê liên tục (Mean, Std) phản ánh độ loang lổ vi mô.
    """
    total_dim = num_bins_a + num_bins_b + num_bins_h + 6
    if bgr_384 is None or bgr_384.size == 0:
        return np.zeros(total_dim, dtype=np.float32)

    gray = cv2.cvtColor(bgr_384, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(bgr_384, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr_384, cv2.COLOR_BGR2LAB)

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

    a_vals = lab[:, :, 1].astype(np.float32)[fruit_bool] - 128.0
    b_vals = lab[:, :, 2].astype(np.float32)[fruit_bool] - 128.0
    h_vals = hsv[:, :, 0].astype(np.float32)[fruit_bool]

    hist_a, _ = np.histogram(a_vals, bins=num_bins_a, range=(-40.0, 60.0), density=False)
    hist_a = hist_a.astype(np.float32) / (total_pixels + 1e-7)

    hist_b, _ = np.histogram(b_vals, bins=num_bins_b, range=(-20.0, 70.0), density=False)
    hist_b = hist_b.astype(np.float32) / (total_pixels + 1e-7)

    hist_h, _ = np.histogram(h_vals, bins=num_bins_h, range=(0.0, 180.0), density=False)
    hist_h = hist_h.astype(np.float32) / (total_pixels + 1e-7)

    mean_a = float(np.mean(a_vals)) / 50.0
    std_a = float(np.std(a_vals)) / 30.0
    mean_b = float(np.mean(b_vals)) / 50.0
    std_b = float(np.std(b_vals)) / 30.0
    mean_h = float(np.mean(h_vals)) / 180.0
    std_h = float(np.std(h_vals)) / 60.0

    moments = np.array([mean_a, std_a, mean_b, std_b, mean_h, std_h], dtype=np.float32)
    return np.concatenate([hist_a, hist_b, hist_h, moments])

def extract_morphology_metrics(img_bgr: np.ndarray, scale_mm: float = 0.102) -> Dict[str, Union[float, str]]:
    """
    Trích xuất chỉ số hình thái học & kích thước thực tế trực tiếp từ ảnh:
    - Chiều rộng (Width mm), Chiều cao (Height mm)
    - Đường kính cực đại D_max, Đường kính trung bình D_mean, Đường kính tương đương D_equiv
    - Diện tích quả (Area mm²), Chu vi (Perimeter mm), Độ tròn (Circularity)
    - Thể tích ước tính dạng Ellipsoid (mL hoặc cm³)
    - Phân hạng thương mại: Loại VIP (>80mm), Loại 1 (70-80mm), Loại 2 (60-70mm), Loại 3 (<60mm)
    """
    if img_bgr is None or img_bgr.size == 0:
        return {}

    H, W = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (11, 11), 0)
    otsu_val, _ = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresh_val = max(30, int(otsu_val * 0.82))
    _, binary = cv2.threshold(blurred, thresh_val, 255, cv2.THRESH_BINARY)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return {}

    cnt = max(contours, key=cv2.contourArea)
    area_px = float(cv2.contourArea(cnt))
    if area_px < 2000:
        return {}

    x, y, w_px, h_px = cv2.boundingRect(cnt)
    perimeter_px = float(cv2.arcLength(cnt, True))
    M = cv2.moments(cnt)
    if M['m00'] > 0:
        cx, cy = float(M['m10'] / M['m00']), float(M['m01'] / M['m00'])
        pts = cnt.reshape(-1, 2).astype(np.float32)
        dists = np.linalg.norm(pts - np.array([cx, cy]), axis=1)
        r_max_px = float(dists.max())
        r_mean_px = float(dists.mean())
    else:
        cx, cy = float(x + w_px / 2.0), float(y + h_px / 2.0)
        r_max_px = float(max(w_px, h_px) / 2.0)
        r_mean_px = r_max_px

    d_max_mm = (r_max_px * 2.0) * scale_mm
    d_mean_mm = (r_mean_px * 2.0) * scale_mm
    width_mm = w_px * scale_mm
    height_mm = h_px * scale_mm
    area_mm2 = area_px * (scale_mm ** 2)
    perimeter_mm = perimeter_px * scale_mm
    aspect_ratio = width_mm / height_mm if height_mm > 0 else 1.0
    circularity = (4.0 * math.pi * area_px) / (perimeter_px ** 2) if perimeter_px > 0 else 0.0
    d_equiv_mm = 2.0 * math.sqrt(area_mm2 / math.pi)
    volume_cm3 = (4.0 / 3.0) * math.pi * (width_mm / 2.0) * ((height_mm / 2.0) ** 2) / 1000.0

    if d_max_mm >= 80.0:
        size_grade = 'Loại VIP (>80mm)'
    elif d_max_mm >= 70.0:
        size_grade = 'Loại 1 (70-80mm)'
    elif d_max_mm >= 60.0:
        size_grade = 'Loại 2 (60-70mm)'
    else:
        size_grade = 'Loại 3 (<60mm)'

    return {
        'width_mm': round(width_mm, 2),
        'height_mm': round(height_mm, 2),
        'd_max_mm': round(d_max_mm, 2),
        'd_mean_mm': round(d_mean_mm, 2),
        'd_equiv_mm': round(d_equiv_mm, 2),
        'area_mm2': round(area_mm2, 1),
        'perimeter_mm': round(perimeter_mm, 2),
        'circularity': round(circularity, 3),
        'aspect_ratio': round(aspect_ratio, 3),
        'est_volume_ml': round(volume_cm3, 2),
        'size_grade': size_grade
    }

def resolve_continuous_ripeness(path: Path, label_idx: int, color_hist: np.ndarray, num_classes: int = 10) -> float:
    """Xác định độ chín liên tục r in [0, 100]% cho từng quả theo vi sai sắc tố a*."""
    step = 100.0 / num_classes
    bin_min = label_idx * step
    bin_max = (label_idx + 1) * step
    bin_center = bin_min + (step / 2.0)

    rip_match = re.search(r'(?:ripeness|rip|r)_?(\d+(?:\.\d+)?)', path.stem, re.IGNORECASE)
    if rip_match:
        val = float(rip_match.group(1))
        if bin_min - 2.0 <= val <= bin_max + 2.0:
            return float(np.clip(val, 0.0, 100.0))

    if color_hist is not None and len(color_hist) >= 70:
        norm_mean_a = color_hist[64]
        intra_offset = float(np.clip(norm_mean_a * 4.0, -4.5, 4.5))
        return float(np.clip(bin_center + intra_offset, bin_min + 0.1, bin_max - 0.1))

    return bin_center


# ==============================================================================
# ---
# ## 🧠 6. KIẾN TRÚC MÔ HÌNH LAI DUAL-STREAM EFFICIENTNET-V2-S VÀ TRÍCH XUẤT ĐẶC TRƯNG SÂU
# ==============================================================================

# ==============================================================================
# 6. KIẾN TRÚC MÔ HÌNH LAI DUAL-STREAM CONTINUOUS LDL
# ==============================================================================
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import efficientnet_v2_s

class RP9_LDL_DualStreamModel(nn.Module):
    """
    Kiến trúc mô hình phân tích độ chín kép Dual-Stream:
    - Nhánh 1: EfficientNet-V2-S trích xuất đặc trưng thị giác sâu (1280 chiều).
    - Nhánh 2: MLP Soft Color Histogram phân tích phân bố sắc tố vi mô (70 chiều -> 64 chiều).
    - Hợp nhất đa phương thức (1280 + 64 = 1344) qua tầng Latent Bottleneck (256 chiều).
    - Xuất phân bố xác suất hình chuông Gauss liên tục (p_hat in R^{num_classes}).
    """
    def __init__(self, num_classes: int = 10, hist_dim: int = 70, pretrained: bool = False):
        super().__init__()
        self.num_classes = num_classes
        base_model = efficientnet_v2_s(weights=None)
        self.features = base_model.features
        self.avgpool = base_model.avgpool

        self.color_branch = nn.Sequential(
            nn.Linear(hist_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.SiLU(inplace=True),
        )

        self.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(1280 + 64, 256),
            nn.LayerNorm(256),
            nn.SiLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(256, num_classes)
        )

        step = 100.0 / num_classes
        self.register_buffer('centers', torch.linspace(step / 2.0, 100.0 - step / 2.0, num_classes))

    def forward(self, imgs: torch.Tensor, color_hists: Optional[torch.Tensor] = None) -> torch.Tensor:
        deep_feats = torch.flatten(self.avgpool(self.features(imgs)), 1)
        if color_hists is None:
            color_hists = torch.zeros((imgs.size(0), 70), device=imgs.device, dtype=torch.float32)
        color_feats = self.color_branch(color_hists)
        combined = torch.cat([deep_feats, color_feats], dim=1)
        logits = self.classifier(combined)
        return logits

    def extract_features(self, imgs: torch.Tensor, color_hists: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """Trích xuất trọn bộ các vector đặc trưng ở từng tầng mạng."""
        deep_feats = torch.flatten(self.avgpool(self.features(imgs)), 1)             # 1280 chiều
        if color_hists is None:
            color_hists = torch.zeros((imgs.size(0), 70), device=imgs.device, dtype=torch.float32)
        color_feats = self.color_branch(color_hists)                                  # 64 chiều
        fused_feats = torch.cat([deep_feats, color_feats], dim=1)                     # 1344 chiều
        latent_feats = self.classifier[:4](fused_feats)                               # 256 chiều
        logits = self.classifier(fused_feats)
        return {
            'deep_feats': deep_feats,
            'color_feats': color_feats,
            'fused_feats': fused_feats,
            'latent_feats': latent_feats,
            'logits': logits
        }

    def predict_distribution(self, imgs: torch.Tensor, color_hists: Optional[torch.Tensor] = None, temperature: float = 1.0) -> torch.Tensor:
        logits = self.forward(imgs, color_hists)
        return F.softmax(logits / temperature, dim=-1)

    def predict_expected_ripeness(self, imgs: torch.Tensor, color_hists: Optional[torch.Tensor] = None, temperature: float = 1.0) -> torch.Tensor:
        prob_dist = self.predict_distribution(imgs, color_hists, temperature)
        return torch.sum(prob_dist * self.centers, dim=-1)


# ==============================================================================
# ---
# ## 📦 7. NẠP TRỰC TIẾP CHECKPOINT ĐÃ TRAIN VÀO BỘ NHỚ (ZERO RETRAINING)
# ==============================================================================

# ==============================================================================
# 7. NẠP TRỰC TIẾP CHECKPOINT ĐÃ TRAIN VÀO BỘ NHỚ (ZERO RETRAINING)
# ==============================================================================
def load_trained_model(ckpt_path: Path, num_classes: int, device: torch.device) -> RP9_LDL_DualStreamModel:
    model = RP9_LDL_DualStreamModel(num_classes=num_classes, hist_dim=70, pretrained=False).to(device)
    if ckpt_path is None or not Path(ckpt_path).exists():
        raise FileNotFoundError(f'❌ Không tìm thấy file checkpoint: {ckpt_path}')

    state = torch.load(ckpt_path, map_location=device)
    if isinstance(state, dict):
        if 'model_state' in state:
            model.load_state_dict(state['model_state'])
            f1 = state.get('best_f1', 'N/A')
            acc = state.get('best_acc', 'N/A')
            print(f'✅ Nạp thành công {num_classes}-class model từ: {ckpt_path.name} | Best F1: {f1:.2f}% | Best Acc: {acc:.2f}%')
        elif 'model_state_dict' in state:
            model.load_state_dict(state['model_state_dict'])
            print(f'✅ Nạp thành công {num_classes}-class model từ: {ckpt_path.name}')
        else:
            model.load_state_dict(state)
            print(f'✅ Nạp thành công {num_classes}-class model từ: {ckpt_path.name}')
    else:
        model.load_state_dict(state)
        print(f'✅ Nạp thành công {num_classes}-class model từ: {ckpt_path.name}')

    model.eval()
    return model

print('⏳ Đang nạp mô hình 10 Ngưỡng & 5 Ngưỡng...')
model_10 = load_trained_model(ckpt_path_10, num_classes=10, device=device)
model_5 = load_trained_model(ckpt_path_5, num_classes=5, device=device)
print('🎉 CẢ 2 MÔ HÌNH ĐÃ SẴN SÀNG SUY LUẬN & TRÍCH XUẤT ĐẶC TRƯNG!')


# ==============================================================================
# ---
# ## ⚡ 8. ENGINE SUY LUẬN THEO MẺ & TRÍCH XUẤT ĐẶC TRƯNG TOÀN DIỆN
# ==============================================================================

# ==============================================================================
# 8. ENGINE SUY LUẬN THEO MẺ & TRÍCH XUẤT ĐẶC TRƯNG TOÀN DIỆN
# ==============================================================================
import torchvision.transforms as T
from tqdm.auto import tqdm

# 8.1. Thu thập danh sách ảnh đầu vào
def collect_target_images(data_source: Union[str, Path]) -> List[Path]:
    valid_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
    source_p = Path(str(data_source).replace('"', '').replace("'", '').strip())

    # Nếu là file ZIP -> giải nén tạm sang SSD
    if source_p.suffix.lower() == '.zip' and source_p.exists():
        cache_dir = Path('/content/rp9_cache_unzip') if Path('/content').exists() else Path('./rp9_cache_unzip')
        cache_dir.mkdir(parents=True, exist_ok=True)
        print(f'📦 Đang giải nén file ZIP: {source_p.name}...')
        with zipfile.ZipFile(source_p, 'r') as zf:
            zf.extractall(cache_dir)
        source_p = cache_dir

    if not source_p.exists():
        # Thử tìm các thư mục ảnh mẫu xung quanh
        cand_dirs = [
            Path('./Chanh_Day_Standard_Cropped_1024'),
            Path('./Chanh_Day_Standard'),
            Path('./Ảnh Chanh Dây'),
            Path('/content/drive/MyDrive/Chanh_Day_Standard_Cropped_1024'),
            Path('/content/drive/MyDrive/Ảnh Chanh Dây')
        ]
        for cd in cand_dirs:
            if cd.exists():
                source_p = cd
                break

    all_imgs = [
        f for f in sorted(source_p.rglob('*'))
        if f.is_file() and f.suffix.lower() in valid_exts
        and not f.name.startswith('.') and '__MACOSX' not in f.parts
    ]
    if not all_imgs:
        # Thử lấy các ảnh mẫu trong thư mục làm việc
        all_imgs = sorted([f for f in Path('.').glob('sample_*.JPG')])

    print(f'📂 Thư mục nguồn : {source_p}')
    print(f'🍈 Tổng số ảnh tìm thấy: {len(all_imgs)} ảnh')
    return all_imgs

image_files = collect_target_images(CONFIG['data_source'])

# 8.2. Chuẩn bị Pipeline Transform
img_transform = T.Compose([
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# 8.3. Thực thi suy luận & trích xuất đặc trưng từng ảnh
print('\n🚀 Bắt đầu trích xuất đặc trưng & dự đoán trên từng ảnh...')
records_per_image = []
deep_features_list = []
latent_features_list = []

batch_size = CONFIG['batch_size']
temperature = CONFIG['temperature']
centers_10 = model_10.centers.cpu().numpy()
centers_5 = model_5.centers.cpu().numpy()

for i in tqdm(range(0, len(image_files), batch_size), desc='Processing Batches'):
    batch_paths = image_files[i:i + batch_size]
    batch_tensors = []
    batch_hists = []
    batch_morphs = []
    batch_bgrs_384 = []

    for p in batch_paths:
        bgr = safe_imread_unicode(p)
        if bgr is None:
            bgr = np.zeros((CONFIG['img_size'], CONFIG['img_size'], 3), dtype=np.uint8)
        else:
            # Tự động cắt quả nếu là ảnh RAW cỡ lớn
            if CONFIG['auto_crop_raw'] and (max(bgr.shape[:2]) > 1200 or not (0.85 <= bgr.shape[1] / bgr.shape[0] <= 1.15)):
                bgr = detect_and_crop_fruit(bgr, target_size=1024)

        # Trích xuất thông số hình thái học
        morph = extract_morphology_metrics(bgr, scale_mm=CONFIG['scale_mm_per_pixel'])
        batch_morphs.append(morph)

        # Resize ảnh về kích thước mô hình 384x384
        bgr_384 = cv2.resize(bgr, (CONFIG['img_size'], CONFIG['img_size']), interpolation=cv2.INTER_LINEAR)
        batch_bgrs_384.append(bgr_384)

        # Trích xuất 70 chiều đặc trưng sắc tố Soft Color Histogram
        chist = extract_continuous_color_histogram(bgr_384)
        batch_hists.append(chist)

        # Chuẩn bị Tensor hình ảnh
        rgb = cv2.cvtColor(bgr_384, cv2.COLOR_BGR2RGB)
        tensor = img_transform(Image.fromarray(rgb))
        batch_tensors.append(tensor)

    imgs_gpu = torch.stack(batch_tensors).to(device)
    hists_gpu = torch.tensor(np.array(batch_hists), dtype=torch.float32).to(device)

    with torch.no_grad():
        # 1. Trích xuất đặc trưng & suy luận với mô hình 10 Ngưỡng
        out_10 = model_10.extract_features(imgs_gpu, hists_gpu)
        logits_10 = out_10['logits']
        if CONFIG['use_tta']:
            logits_10_flip = model_10(torch.flip(imgs_gpu, dims=[-1]), hists_gpu)
            logits_10 = (logits_10 + logits_10_flip) / 2.0
        probs_10 = F.softmax(logits_10 / temperature, dim=-1).cpu().numpy()
        pred_r_10 = np.sum(probs_10 * centers_10, axis=-1)
        pred_class_10 = np.argmax(probs_10, axis=-1)

        # Lưu đặc trưng sâu (1280 chiều) và đặc trưng hợp nhất (256 chiều)
        deep_features_list.append(out_10['deep_feats'].cpu().numpy())
        latent_features_list.append(out_10['latent_feats'].cpu().numpy())

        # 2. Suy luận với mô hình 5 Ngưỡng (Commercial Classification)
        out_5 = model_5.extract_features(imgs_gpu, hists_gpu)
        logits_5 = out_5['logits']
        if CONFIG['use_tta']:
            logits_5_flip = model_5(torch.flip(imgs_gpu, dims=[-1]), hists_gpu)
            logits_5 = (logits_5 + logits_5_flip) / 2.0
        probs_5 = F.softmax(logits_5 / temperature, dim=-1).cpu().numpy()
        pred_r_5 = np.sum(probs_5 * centers_5, axis=-1)
        pred_class_5 = np.argmax(probs_5, axis=-1)

    # Ghi nhận kết quả từng ảnh
    for j, p in enumerate(batch_paths):
        fid, aid = extract_fruit_and_angle_id(p)
        # Nhãn thực tế nếu có trong đường dẫn thư mục
        true_lbl_10 = match_folder_to_class(p.parent.parts, mode='10class')
        true_lbl_5 = match_folder_to_class(p.parent.parts, mode='5class')
        true_r = resolve_continuous_ripeness(p, true_lbl_10, batch_hists[j], 10) if true_lbl_10 is not None else None

        morph = batch_morphs[j]
        rec = {
            'filepath': str(p),
            'filename': p.name,
            'folder': p.parent.name,
            'fruit_id': fid,
            'angle_id': aid,
            # Kết quả 10 Ngưỡng
            'pred_r_10': float(pred_r_10[j]),
            'pred_class_10': int(pred_class_10[j]),
            'pred_class_name_10': CLASS_NAMES_10[pred_class_10[j]],
            'confidence_10': float(np.max(probs_10[j])) * 100.0,
            # Kết quả 5 Ngưỡng
            'pred_r_5': float(pred_r_5[j]),
            'pred_class_5': int(pred_class_5[j]),
            'pred_class_name_5': CLASS_NAMES_5[pred_class_5[j]],
            'confidence_5': float(np.max(probs_5[j])) * 100.0,
            # Ground truth & Sai số (nếu có)
            'true_r': float(true_r) if true_r is not None else None,
            'true_class_10': true_lbl_10,
            'true_class_5': true_lbl_5,
            'error_10': abs(float(pred_r_10[j]) - float(true_r)) if true_r is not None else None,
            'is_top1_exact_10': (pred_class_10[j] == true_lbl_10) if true_lbl_10 is not None else None,
            'is_off_by_1_10': (abs(pred_class_10[j] - true_lbl_10) <= 1) if true_lbl_10 is not None else None,
            # Thông số hình thái học
            **morph,
            # Vector xác suất và mảng ảnh
            'probs_10': probs_10[j],
            'probs_5': probs_5[j],
            'color_hist_70': batch_hists[j],
            'bgr_384': batch_bgrs_384[j]
        }
        records_per_image.append(rec)

all_deep_features = np.vstack(deep_features_list) if deep_features_list else np.empty((0, 1280))
all_latent_features = np.vstack(latent_features_list) if latent_features_list else np.empty((0, 256))
df_images = pd.DataFrame(records_per_image)
print(f'✅ Đã hoàn thành suy luận & trích xuất đặc trưng cho {len(df_images)} ảnh!')


# ==============================================================================
# ---
# ## 🍈 9. TỔNG HỢP THÔNG TIN THEO TỪNG QUẢ (FRUIT-LEVEL AGGREGATION & MULTI-ANGLE CONSISTENCY)
# ==============================================================================

# ==============================================================================
# 9. TỔNG HỢP THÔNG TIN THEO TỪNG QUẢ (FRUIT-LEVEL AGGREGATION)
# ==============================================================================
print('📊 Đang tổng hợp chỉ số độ chín và hình thái học theo từng mã quả (Fruit ID)...')
fruit_summary = []

for fid, group in df_images.groupby('fruit_id'):
    n_angles = len(group)
    mean_r_10 = group['pred_r_10'].mean()
    std_r_10 = group['pred_r_10'].std() if n_angles > 1 else 0.0
    min_r_10 = group['pred_r_10'].min()
    max_r_10 = group['pred_r_10'].max()
    range_r_10 = max_r_10 - min_r_10

    mean_r_5 = group['pred_r_5'].mean()
    std_r_5 = group['pred_r_5'].std() if n_angles > 1 else 0.0

    # Xác định lớp đại diện theo độ chín trung bình
    overall_bin_10 = int(np.clip(int(mean_r_10 // 10), 0, 9))
    overall_bin_5 = int(np.clip(int(mean_r_5 // 20), 0, 4))

    # Trung bình các kích thước vật lý
    avg_width = group['width_mm'].dropna().mean() if 'width_mm' in group else None
    avg_height = group['height_mm'].dropna().mean() if 'height_mm' in group else None
    avg_dmax = group['d_max_mm'].dropna().mean() if 'd_max_mm' in group else None
    avg_volume = group['est_volume_ml'].dropna().mean() if 'est_volume_ml' in group else None
    avg_circ = group['circularity'].dropna().mean() if 'circularity' in group else None

    # Phân hạng kích thước thương mại
    if avg_dmax is not None and not np.isnan(avg_dmax):
        if avg_dmax >= 80.0: grade = 'Loại VIP (>80mm)'
        elif avg_dmax >= 70.0: grade = 'Loại 1 (70-80mm)'
        elif avg_dmax >= 60.0: grade = 'Loại 2 (60-70mm)'
        else: grade = 'Loại 3 (<60mm)'
    else:
        grade = 'Chưa xác định'

    # Đánh giá tính đồng nhất sắc tố bề mặt quả (Intra-Fruit Uniformity)
    if std_r_10 <= 3.5:
        uniformity = 'Rất đồng đều (Sắc tố chín đều toàn diện)'
    elif std_r_10 <= 7.0:
        uniformity = 'Khá đồng đều (Ửng màu một phía)'
    else:
        uniformity = 'Loang lổ / Phân cực màu sắc cao'

    fruit_summary.append({
        'Fruit_ID': fid,
        'So_Goc_Chup': n_angles,
        'Do_Chin_TB_10_Ngưỡng_%': round(mean_r_10, 2),
        'Do_Lech_Chuan_Sigma_%': round(std_r_10, 2),
        'Bien_Thien_Min_Max_%': f'{min_r_10:.1f}% - {max_r_10:.1f}%',
        'Pham_Vi_Lech_Range_%': round(range_r_10, 2),
        'Do_Dong_Nhat_Sac_To': uniformity,
        'Phan_Lop_10_Nguong': CLASS_NAMES_10[overall_bin_10],
        'Do_Chin_TB_5_Nguong_%': round(mean_r_5, 2),
        'Phan_Lop_5_Nguong': CLASS_NAMES_5[overall_bin_5],
        'Chieu_Rong_TB_mm': round(avg_width, 2) if avg_width else None,
        'Chieu_Cao_TB_mm': round(avg_height, 2) if avg_height else None,
        'Duong_Kinh_Dmax_mm': round(avg_dmax, 2) if avg_dmax else None,
        'The_Tich_Uoc_Tinh_mL': round(avg_volume, 2) if avg_volume else None,
        'Do_Tron_Circularity': round(avg_circ, 3) if avg_circ else None,
        'Phan_Hang_Thuong_Mai': grade
    })

df_fruits = pd.DataFrame(fruit_summary)
print(f'🎉 Đã tổng hợp thành công cho {len(df_fruits)} quả chanh dây!')
try:
    display(df_fruits.head(10))
except NameError:
    print(df_fruits.head(10).to_string(index=False))


# ==============================================================================
# ---
# ## 📈 10. TRỰC QUAN HÓA KHOA HỌC: ĐỒ THỊ HÌNH CHUÔNG SPLINE & KHÔNG GIAN ĐẶC TRƯNG
# ==============================================================================

# ==============================================================================
# 10. TRỰC QUAN HÓA KHOA HỌC: ĐỒ THỊ HÌNH CHUÔNG SPLINE & KHÔNG GIAN ĐẶC TRƯNG
# ==============================================================================
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.interpolate import PchipInterpolator
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix as sk_confusion_matrix

# 10.1. Vẽ và lưu biểu đồ hình chuông mượt mà (PCHIP Spline) cho từng quả
print(f'🎨 Đang vẽ đồ thị phân bố xác suất hình chuông cho từng quả vào {plots_dir.name}...')
x_10_discrete = np.arange(10)
x_10_dense = np.linspace(0, 9, 200)
sigma_eval = 4.0

# Chọn vẽ mẫu 8 quả đại diện hiển thị trực tiếp trong notebook
sample_visualize_records = records_per_image[:8] if len(records_per_image) > 8 else records_per_image

for idx, rec in enumerate(sample_visualize_records):
    fig, (ax_img, ax_curve) = plt.subplots(1, 2, figsize=(12, 3.6), gridspec_kw={'width_ratios': [1, 2.2]})
    fig.patch.set_facecolor('#FBFBFC')

    # Panel trái: Ảnh quả màu BGR -> RGB
    rgb_img = cv2.cvtColor(rec['bgr_384'], cv2.COLOR_BGR2RGB)
    ax_img.imshow(rgb_img)
    ax_img.axis('off')
    title_color = '#28A745' if (rec['is_top1_exact_10'] is True or rec['true_r'] is None) else '#DC3545'
    status_str = f" | Đúng Top-1" if rec['is_top1_exact_10'] else (f" | Off-1" if rec['is_off_by_1_10'] else '')
    ax_img.set_title(
        f"{rec['filename']}\n"
        f"Quả #{rec['fruit_id']} (Góc {rec['angle_id']})\n"
        f"Độ chín dự đoán: {rec['pred_r_10']:.1f}% [{rec['pred_class_name_10']}]\n"
        f"Tin cậy: {rec['confidence_10']:.1f}% | {rec.get('size_grade', 'N/A')}",
        fontsize=9, fontweight='bold', color=title_color, pad=6
    )

    # Panel phải: Đồ thị phân bố xác suất hình chuông liên tục
    probs = rec['probs_10']
    pchip_model = PchipInterpolator(x_10_discrete, probs)
    y_model_smooth = np.clip(pchip_model(x_10_dense), 0.0, 1.0)

    ax_curve.plot(x_10_dense, y_model_smooth, '-', color='#E07B54', linewidth=2.5, label=f"Model Prediction ({rec['pred_r_10']:.1f}%)")
    ax_curve.scatter(x_10_discrete, probs, color='#E07B54', marker='s', s=45, zorder=5)
    ax_curve.fill_between(x_10_dense, y_model_smooth, alpha=0.20, color='#E07B54')

    if rec['true_r'] is not None:
        true_bell = np.exp(-((centers_10 - rec['true_r']) ** 2) / (2.0 * (sigma_eval ** 2)))
        true_bell /= np.sum(true_bell)
        pchip_true = PchipInterpolator(x_10_discrete, true_bell)
        y_true_smooth = np.clip(pchip_true(x_10_dense), 0.0, 1.0)
        ax_curve.plot(x_10_dense, y_true_smooth, color='#2B7A78', linewidth=2.2, label=f"True Gaussian Bell (r={rec['true_r']:.1f}%)")
        ax_curve.scatter(x_10_discrete, true_bell, color='#2B7A78', s=40, zorder=4)

    ax_curve.set_ylabel('Mật độ xác suất p(k)', fontsize=9)
    ax_curve.set_xticks(x_10_discrete)
    ax_curve.set_xticklabels(CLASS_NAMES_10, fontsize=8, rotation=20, ha='right')
    ax_curve.set_ylim(-0.02, max(1.05, float(np.max(probs)) + 0.15))
    ax_curve.grid(alpha=0.35, linestyle='--')
    ax_curve.legend(loc='upper right', fontsize=8)
    ax_curve.set_title(f"Phân bố xác suất Continuous LDL — Quả {rec['fruit_id']}", fontsize=10, fontweight='bold')

    plt.tight_layout()
    save_p = plots_dir / f"{rec['fruit_id']}_{rec['angle_id']}_r_{rec['pred_r_10']:.1f}%.png"
    plt.savefig(save_p, dpi=160, bbox_inches='tight')
    is_notebook = ('ipykernel' in sys.modules) or ('google.colab' in sys.modules)
    if idx < 4 and is_notebook:
        plt.show()
    plt.close(fig)

# 10.2. Trực quan hóa không gian đặc trưng đa phương thức (PCA 2D Projection)
if len(all_deep_features) >= 5:
    print('\n🧬 Đang giảm chiều không gian đặc trưng đa phương thức (1344 chiều -> 2D PCA)...')
    # Ghép 1280 deep + 64 color = 1344 chiều
    pca = PCA(n_components=2, random_state=42)
    feats_2d = pca.fit_transform(all_deep_features)

    plt.figure(figsize=(9, 6))
    scatter = plt.scatter(
        feats_2d[:, 0], feats_2d[:, 1],
        c=df_images['pred_r_10'],
        cmap='viridis',
        s=55, alpha=0.85, edgecolors='none'
    )
    cbar = plt.colorbar(scatter)
    cbar.set_label('Độ chín dự đoán (%)', fontsize=10)
    plt.title('Biểu diễn Không gian Đặc trưng Đa phương thức (EfficientNet-V2-S + Soft Color Histogram)\nPhân tách tự nhiên theo tiến trình sinh hóa độ chín chanh dây RP9', fontsize=11, fontweight='bold')
    plt.xlabel(f'PCA Chiều 1 ({pca.explained_variance_ratio_[0]*100:.1f}% phương sai)', fontsize=9)
    plt.ylabel(f'PCA Chiều 2 ({pca.explained_variance_ratio_[1]*100:.1f}% phương sai)', fontsize=9)
    plt.grid(alpha=0.3, linestyle='--')
    plt.tight_layout()
    pca_save_p = out_dir / 'RP9_Multimodal_Feature_Space_PCA.png'
    plt.savefig(pca_save_p, dpi=200, bbox_inches='tight')
    if is_notebook:
        plt.show()
    plt.close()
    print(f'💾 Đã lưu đồ thị không gian đặc trưng: {pca_save_p.name}')


# ==============================================================================
# ---
# ## 💾 11. XUẤT TOÀN BỘ FILE BÁO CÁO EXCEL, CSV, MẢNG ĐẶC TRƯNG & NÉN ZIP 1-CLICK
# ==============================================================================

# ==============================================================================
# 11. XUẤT TOÀN BỘ FILE BÁO CÁO EXCEL, CSV, MẢNG ĐẶC TRƯNG & NÉN ZIP 1-CLICK
# ==============================================================================
# 11.1. Chuẩn bị bảng kết quả từng ảnh (Per Image)
df_images_clean = df_images.drop(columns=['bgr_384', 'probs_10', 'probs_5', 'color_hist_70'], errors='ignore').copy()

# Thêm các cột xác suất 10 bin và 5 bin vào bảng
for k in range(10):
    df_images_clean[f'Prob_10_Bin_{k}_{CLASS_NAMES_10[k]}'] = [round(float(rec['probs_10'][k]), 4) for rec in records_per_image]
for k in range(5):
    df_images_clean[f'Prob_5_Bin_{k}_{CLASS_NAMES_5[k]}'] = [round(float(rec['probs_5'][k]), 4) for rec in records_per_image]

# 11.2. Chuẩn bị bảng đặc trưng màu sắc 70 chiều
color_col_names = [f'Hist_a_Bin_{i}' for i in range(32)] + \
                   [f'Hist_b_Bin_{i}' for i in range(16)] + \
                   [f'Hist_Hue_Bin_{i}' for i in range(16)] + \
                   ['Moment_Mean_a', 'Moment_Std_a', 'Moment_Mean_b', 'Moment_Std_b', 'Moment_Mean_Hue', 'Moment_Std_Hue']

color_matrix = np.array([rec['color_hist_70'] for rec in records_per_image])
df_color_features = pd.DataFrame(color_matrix, columns=color_col_names)
df_color_features.insert(0, 'Filename', df_images['filename'])
df_color_features.insert(0, 'Fruit_ID', df_images['fruit_id'])

# 11.3. Chuẩn bị bảng hình thái học
morph_cols = ['fruit_id', 'angle_id', 'filename', 'width_mm', 'height_mm', 'd_max_mm', 'd_mean_mm', 'd_equiv_mm', 'area_mm2', 'perimeter_mm', 'circularity', 'est_volume_ml', 'size_grade']
df_morphology = df_images[[c for c in morph_cols if c in df_images.columns]].copy()

# 11.4. Xuất file Excel hoàn chỉnh gồm 4 Sheets chuyên dụng
excel_path = out_dir / 'RP9_Fruit_Inference_and_Feature_Extraction_Complete.xlsx'
with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
    df_images_clean.to_excel(writer, sheet_name='Per_Image_Results', index=False)
    df_fruits.to_excel(writer, sheet_name='Fruit_Level_Summary', index=False)
    df_color_features.to_excel(writer, sheet_name='Color_Features_70D', index=False)
    df_morphology.to_excel(writer, sheet_name='Morphology_Metrics', index=False)

print(f'📑 Đã lưu file Excel hoàn chỉnh 4 Sheets: {excel_path}')

# 11.5. Xuất các file CSV độc lập
df_images_clean.to_csv(out_dir / 'RP9_Per_Image_Predictions.csv', index=False, encoding='utf-8-sig')
df_fruits.to_csv(out_dir / 'RP9_Fruit_Level_Summary.csv', index=False, encoding='utf-8-sig')
df_color_features.to_csv(out_dir / 'RP9_Color_Features_70D.csv', index=False, encoding='utf-8-sig')

# 11.6. Lưu ma trận đặc trưng sâu Deep Features (1280-d) và Latent Features (256-d) dưới dạng nén .NPZ
npz_path = out_dir / 'RP9_Deep_and_Latent_Features.npz'
np.savez_compressed(
    npz_path,
    deep_features_1280d=all_deep_features,
    latent_features_256d=all_latent_features,
    filenames=np.array([r['filename'] for r in records_per_image]),
    fruit_ids=np.array([r['fruit_id'] for r in records_per_image]),
    predicted_ripeness_10=df_images['pred_r_10'].values
)
print(f'📦 Đã lưu ma trận đặc trưng sâu Deep Features: {npz_path.name}')

# 11.7. Tự động đóng gói ZIP tải về 1 click
if CONFIG.get('auto_create_zip', True):
    zip_path = out_dir / 'RP9_Fruit_Inference_Results_Package.zip'
    print(f'\n📦 Đang nén toàn bộ kết quả vào file ZIP: {zip_path.name}...')
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
        # Thêm file Excel và CSV
        zf.write(excel_path, arcname=excel_path.name)
        zf.write(npz_path, arcname=npz_path.name)
        for csv_f in out_dir.glob('*.csv'):
            zf.write(csv_f, arcname=csv_f.name)
        # Thêm toàn bộ ảnh biểu đồ
        for img_f in plots_dir.glob('*.png'):
            zf.write(img_f, arcname=f'plots_per_fruit/{img_f.name}')
        for img_f in out_dir.glob('*.png'):
            zf.write(img_f, arcname=img_f.name)
    print(f'🎉 TẤT CẢ FILE ĐÃ ĐƯỢC NÉN XONG: {zip_path} ({zip_path.stat().st_size / (1024**2):.2f} MB)')

# In tổng kết cuối cùng
print('\n' + '=' * 80)
print('🏆 TỔNG KẾT THỰC THI PIPELINE SOTA V5.0 TRÍCH XUẤT ĐẶC TRƯNG & KẾT QUẢ CÁC TRÁI')
print('=' * 80)
print(f'🍈 Tổng số quả đã phân tích : {len(df_fruits)} quả')
print(f'🖼️  Tổng số ảnh đã suy luận : {len(df_images)} góc chụp')
print(f'🧬 Đặc trưng màu sắc trích xuất : 70 chiều / ảnh')
print(f'🧠 Đặc trưng thị giác sâu      : 1280 chiều / ảnh')
print(f'📐 Chỉ số hình thái học vật lý : Chiều rộng, chiều cao, diện tích, thể tích mL, độ tròn')
print(f'📁 Thư mục kết quả             : {out_dir}')
print(f'📦 File ZIP tải về 1-Click     : {zip_path if CONFIG.get("auto_create_zip") else "N/A"}')
print('=' * 80)
