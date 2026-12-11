# -*- coding: utf-8 -*-
"""
====================================================================================================
🍇 HỆ THỐNG TRÍCH XUẤT CHỈ SỐ MÀU & ĐỐI CHUẨN DỰ ĐOÁN NGƯỠNG ĐỘ CHÍN CHANH DÂY RP9 (LOCAL SOTA V5)
====================================================================================================
Được phát triển bởi: Tiến sĩ Thị giác Máy tính & Kỹ nghệ Nông nghiệp Sau thu hoạch
Mục tiêu:
1. Chạy 100% Offline / Local trên máy tính cá nhân (tự động nhận diện CPU/GPU, không phụ thuộc Colab/Drive).
2. Nạp pre-trained models Continuous LDL (10 lớp & 5 lớp) suy luận phân bố xác suất và độ chín liên tục r.
3. Trích xuất toàn diện hệ thống chỉ số màu sắc sinh học & trắc quang học:
   - Hệ đo màu CIELAB chuẩn CIE: L*, a*, b*, Chroma C*, Hue angle h_ab.
   - Hệ đo màu HSV: Hue, Saturation, Value.
   - 4 thành phần sắc tố sinh học chuyên gia: R_green (Chlorophyll), R_yellow (Carotenoid), 
     R_red (Early Anthocyanin), R_purple (Deep Saturated Anthocyanin), R_glare (Đốm lóa).
   - Chỉ số màu nông học chuyên dụng: CCI (Citrus/Fruit Color Index), NDRGI, Tỷ lệ R/G.
   - Vector mật độ màu liên tục 70 chiều (CIELAB a*, b*, HSV Hue Histograms & Moments).
4. Đối chuẩn khoa học giữa Kết quả Dự đoán Ngưỡng (Threshold Predictions) và Chỉ số Màu sắc.
5. Xuất báo cáo khoa học đa trang tính Excel, bộ file CSV độc lập và đồ thị 300 DPI chuẩn xuất bản.
====================================================================================================
"""

import os
import sys
import math
import time
import re
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union

# Thiết lập mã hóa UTF-8 cho Windows Terminal
if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

import cv2
import numpy as np
import pandas as pd
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from torchvision.models import efficientnet_v2_s


# ==============================================================================
# 1. CẤU HÌNH HỆ THỐNG TOÀN CỤC & TỰ ĐỘNG PHÁT HIỆN ĐƯỜNG DẪN LOCAL
# ==============================================================================
print("=" * 88)
print("🍇 KHỞI ĐỘNG HỆ THỐNG TRÍCH XUẤT CHỈ SỐ MÀU & ĐỐI CHUẨN NGƯỠNG ĐỘ CHÍN RP9 (LOCAL)")
print("=" * 88)

BASE_DIR = Path("d:/NCKH") if Path("d:/NCKH").exists() else Path(".")

DATA_CANDIDATES = [
    BASE_DIR / "Chanh_Day_Standard_Cropped_1024",
    BASE_DIR / "Chanh_Day_Standard",
    BASE_DIR / "Chanh_Day_Preprocessing",
    Path("Chanh_Day_Standard_Cropped_1024")
]
DATA_DIR = next((p for p in DATA_CANDIDATES if p.exists() and p.is_dir()), None)
if DATA_DIR is None:
    raise FileNotFoundError("Không tìm thấy thư mục ảnh Chanh Dây trên máy local!")

MODEL_10_PATH = BASE_DIR / "models_pretrained" / "best_model_dualstream_ldl_10class.pth"
MODEL_5_PATH = BASE_DIR / "models_pretrained" / "best_model_dualstream_ldl_5class.pth"

OUT_DIR = BASE_DIR / "RP9_Ket_Qua_Trich_Xuat_Chi_So_Mau"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🖥️ Thiết bị tính toán  : [{DEVICE}]")
print(f"📂 Thư mục ảnh đầu vào : {DATA_DIR}")
print(f"💾 Thư mục xuất kết quả : {OUT_DIR}")

CLASS_NAMES_10 = ["0-10%", "10-20%", "20-30%", "30-40%", "40-50%", "50-60%", "60-70%", "70-80%", "80-90%", "90-100%"]
CLASS_NAMES_5 = ["0-20% (Xanh)", "20-40% (Ửng tím)", "40-60% (Nửa chín)", "60-80% (Chín tới)", "80-100% (Chín muồi)"]


# ==============================================================================
# 2. ĐỊNH NGHĨA KIẾN TRÚC MÔ HÌNH LAI DUAL-STREAM CONTINUOUS LDL
# ==============================================================================
class RP9_DualStream_Model(nn.Module):
    """
    Mô hình học sâu kết hợp đặc trưng thị giác sâu (Deep Visual Stream)
    và nhánh mật độ sắc tố vi mô (Micro Color Prior Stream) qua Late Fusion.
    """
    def __init__(self, num_classes: int = 10, hist_dim: int = 70):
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
            nn.SiLU(inplace=True)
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
        return self.classifier(combined)

    def predict_distribution(self, imgs: torch.Tensor, color_hists: Optional[torch.Tensor] = None, temperature: float = 0.75) -> torch.Tensor:
        logits = self.forward(imgs, color_hists)
        return F.softmax(logits / temperature, dim=-1)

    def predict_expected_ripeness(self, imgs: torch.Tensor, color_hists: Optional[torch.Tensor] = None, temperature: float = 0.75) -> torch.Tensor:
        probs = self.predict_distribution(imgs, color_hists, temperature)
        return torch.sum(probs * self.centers, dim=-1)


# Nạp trọng số mô hình
print("\n⏳ Đang nạp trọng số pre-trained models...")
model_10 = RP9_DualStream_Model(num_classes=10, hist_dim=70).to(DEVICE)
st10 = torch.load(MODEL_10_PATH, map_location=DEVICE)
model_10.load_state_dict(st10["model_state"] if "model_state" in st10 else st10)
model_10.eval()
print(f"✓ Nạp thành công mô hình 10 lớp: {MODEL_10_PATH.name}")

model_5 = RP9_DualStream_Model(num_classes=5, hist_dim=70).to(DEVICE)
st5 = torch.load(MODEL_5_PATH, map_location=DEVICE)
model_5.load_state_dict(st5["model_state"] if "model_state" in st5 else st5)
model_5.eval()
print(f"✓ Nạp thành công mô hình 5 lớp: {MODEL_5_PATH.name}")


# ==============================================================================
# 3. CÁC HÀM TRÍCH XUẤT CHỈ SỐ MÀU SẮC, SẮC TỐ VÀ HÌNH THÁI HỌC
# ==============================================================================
def extract_continuous_color_histogram(
    bgr_384: np.ndarray, num_bins_a: int = 32, num_bins_b: int = 16, num_bins_h: int = 16
) -> np.ndarray:
    """Trích xuất vector mật độ sắc tố liên tục 70 chiều phục vụ Color Branch."""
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
    return np.concatenate([hist_a, hist_b, hist_h, moments]).astype(np.float32)


def extract_all_color_metrics(img_bgr: np.ndarray) -> Tuple[Dict[str, float], Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Trích xuất toàn diện tất cả các chỉ số màu sắc sinh học & quang học:
    1. Không gian màu CIELAB chuẩn quốc tế: L*, a*, b*, Chroma C*, Hue angle h_ab
    2. Không gian màu HSV: Hue H, Saturation S, Value V
    3. 4 thành phần sắc tố: R_green, R_yellow, R_red, R_purple, R_glare
    4. Chỉ số màu nông học: CCI (Citrus/Fruit Color Index), NDRGI, Red/Green Ratio
    5. % Độ chín sắc tố chuyên gia (Expert Pigment Ripeness %)
    """
    if img_bgr is None or img_bgr.size == 0:
        return {}, None, None

    H, W = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    _, thresh_otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fruit_mask = cv2.morphologyEx(thresh_otsu, cv2.MORPH_CLOSE, kernel)
    fruit_bool = fruit_mask > 0

    total_pixels = int(np.sum(fruit_bool))
    if total_pixels < 50:
        fruit_bool = gray > 10
        total_pixels = int(np.sum(fruit_bool))
        if total_pixels == 0:
            return {}, None, None

    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    h_channel = hsv[:, :, 0]
    s_channel = hsv[:, :, 1]
    v_channel = hsv[:, :, 2]

    l_raw = lab[:, :, 0].astype(np.float32)
    a_raw = lab[:, :, 1].astype(np.float32) - 128.0
    b_raw = lab[:, :, 2].astype(np.float32) - 128.0

    # Khử đốm lóa quang học (Specular Glare)
    glare_mask_bool = fruit_bool & (v_channel >= 235) & (s_channel <= 35)
    valid_fruit_bool = fruit_bool & (~glare_mask_bool)
    effective_pixels = int(np.sum(valid_fruit_bool))
    if effective_pixels == 0:
        effective_pixels = total_pixels
        valid_fruit_bool = fruit_bool

    h_val = h_channel[valid_fruit_bool].astype(np.float32)
    s_val = s_channel[valid_fruit_bool].astype(np.float32)
    v_val = v_channel[valid_fruit_bool].astype(np.float32)
    l_val = l_raw[valid_fruit_bool] * (100.0 / 255.0) # Chuẩn hóa L* [0, 100]
    a_val = a_raw[valid_fruit_bool]
    b_val = b_raw[valid_fruit_bool]

    r_px = rgb[:, :, 0][valid_fruit_bool].astype(np.float32)
    g_px = rgb[:, :, 1][valid_fruit_bool].astype(np.float32)
    b_px = rgb[:, :, 2][valid_fruit_bool].astype(np.float32)

    # 1. Phân rã 4 thành phần sắc tố quang học
    mask_green = (a_val <= -1.0) | ((h_val >= 21.0) & (a_val <= 3.0))
    mask_purple = (~mask_green) & (
        ((b_val < 22.0) & (a_val >= 20.0)) |
        ((a_val >= 18.0) & ((h_val < 7.0) | (h_val >= 140.0))) |
        (a_val >= 31.0)
    )
    mask_red = (~mask_green) & (~mask_purple) & (
        (a_val >= 8.0) |
        ((h_val < 16.0) & (a_val >= 3.0))
    )
    mask_yellow = (~mask_green) & (~mask_purple) & (~mask_red)

    pct_green = (float(np.sum(mask_green)) / effective_pixels) * 100.0
    pct_yellow = (float(np.sum(mask_yellow)) / effective_pixels) * 100.0
    pct_red = (float(np.sum(mask_red)) / effective_pixels) * 100.0
    pct_purple = (float(np.sum(mask_purple)) / effective_pixels) * 100.0
    pct_glare = (float(np.sum(glare_mask_bool)) / total_pixels) * 100.0

    # 2. Định lượng chỉ số màu CIELAB chuẩn
    mean_L = float(np.mean(l_val))
    std_L = float(np.std(l_val))
    mean_a = float(np.mean(a_val))
    std_a = float(np.std(a_val))
    mean_b = float(np.mean(b_val))
    std_b = float(np.std(b_val))

    # Chroma C* = sqrt(a*^2 + b*^2)
    chroma = float(np.mean(np.sqrt(a_val**2 + b_val**2)))
    # Hue angle h_ab
    hue_angles = np.arctan2(b_val, a_val) * (180.0 / np.pi)
    hue_angles = np.where(hue_angles < 0, hue_angles + 360.0, hue_angles)
    mean_hue_angle = float(np.mean(hue_angles))

    # 3. Chỉ số màu nông học
    # Citrus / Fruit Color Index: CCI = (1000 * a*) / (L* * b*)
    denom = mean_L * mean_b
    cci = (1000.0 * mean_a) / (denom + 1e-5) if abs(denom) > 1e-4 else 0.0
    cci = float(np.clip(cci, -30.0, 80.0))

    # Normalized Difference Red-Green Index (NDRGI): (R - G) / (R + G)
    ndrgi = float(np.mean((r_px - g_px) / (r_px + g_px + 1e-5)))
    rg_ratio = float(np.mean(r_px) / (np.mean(g_px) + 1e-5))

    # HSV Metrics
    mean_hsv_h = float(np.mean(h_val))
    mean_hsv_s = float(np.mean(s_val))
    mean_hsv_v = float(np.mean(v_val))

    # 4. Độ chín chuyên gia 4 sắc tố
    non_green_ratio = 100.0 - pct_green
    pigment_accumulation = (0.25 * pct_yellow) + (0.75 * pct_red) + (1.00 * pct_purple)
    expert_ripeness_cont = float(np.clip(0.5 * non_green_ratio + 0.5 * pigment_accumulation, 0.0, 100.0))

    pigments = {'Green': pct_green, 'Yellow': pct_yellow, 'Red': pct_red, 'Purple': pct_purple}
    dominant_pigment = max(pigments, key=pigments.get)

    metrics = {
        'CIELAB_L*': round(mean_L, 2),
        'CIELAB_a*': round(mean_a, 2),
        'CIELAB_b*': round(mean_b, 2),
        'CIELAB_Std_L*': round(std_L, 2),
        'CIELAB_Std_a*': round(std_a, 2),
        'CIELAB_Std_b*': round(std_b, 2),
        'Chroma_C*': round(chroma, 2),
        'Hue_Angle_deg': round(mean_hue_angle, 2),
        'HSV_Hue': round(mean_hsv_h, 2),
        'HSV_Sat': round(mean_hsv_s, 2),
        'HSV_Val': round(mean_hsv_v, 2),
        'Pigment_Green_%': round(pct_green, 2),
        'Pigment_Yellow_%': round(pct_yellow, 2),
        'Pigment_Red_%': round(pct_red, 2),
        'Pigment_Purple_%': round(pct_purple, 2),
        'Optical_Glare_%': round(pct_glare, 2),
        'Fruit_Color_Index_CCI': round(cci, 2),
        'NDRGI_Index': round(ndrgi, 4),
        'Red_Green_Ratio': round(rg_ratio, 3),
        'Expert_Ripeness_%': round(expert_ripeness_cont, 2),
        'Dominant_Pigment': dominant_pigment
    }

    # Tạo ảnh mặt nạ phân màu trực quan
    seg_vis = np.zeros((H, W, 3), dtype=np.uint8)
    fg = np.zeros_like(fruit_bool); fg[valid_fruit_bool] = mask_green
    fy = np.zeros_like(fruit_bool); fy[valid_fruit_bool] = mask_yellow
    fr = np.zeros_like(fruit_bool); fr[valid_fruit_bool] = mask_red
    fp = np.zeros_like(fruit_bool); fp[valid_fruit_bool] = mask_purple
    seg_vis[fg] = [40, 180, 40]    # Xanh lục (Chlorophyll)
    seg_vis[fy] = [0, 215, 235]    # Vàng cam (Carotenoid)
    seg_vis[fr] = [30, 40, 220]    # Đỏ (Early Anthocyanin)
    seg_vis[fp] = [160, 32, 170]   # Tím sẫm (Deep Anthocyanin)

    return metrics, seg_vis, fruit_mask


def extract_morphology_metrics(img_bgr: np.ndarray, scale_mm: float = 0.102) -> Dict[str, Union[float, str]]:
    """Trích xuất kích thước và hình thái học quả thực tế."""
    if img_bgr is None or img_bgr.size == 0:
        return {}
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
    width_mm = w_px * scale_mm
    height_mm = h_px * scale_mm
    area_mm2 = area_px * (scale_mm ** 2)
    perimeter_mm = perimeter_px * scale_mm
    circularity = (4.0 * math.pi * area_px) / (perimeter_px ** 2) if perimeter_px > 0 else 0.0
    volume_cm3 = (4.0 / 3.0) * math.pi * (width_mm / 2.0) * ((height_mm / 2.0) ** 2) / 1000.0

    if width_mm >= 80.0:
        grade = 'Loại VIP (>80mm)'
    elif width_mm >= 70.0:
        grade = 'Loại 1 (70-80mm)'
    elif width_mm >= 60.0:
        grade = 'Loại 2 (60-70mm)'
    else:
        grade = 'Loại 3 (<60mm)'

    return {
        'width_CR_mm': round(width_mm, 2),
        'height_mm': round(height_mm, 2),
        'area_mm2': round(area_mm2, 1),
        'perimeter_mm': round(perimeter_mm, 2),
        'circularity': round(circularity, 3),
        'est_volume_ml': round(volume_cm3, 2),
        'size_grade': grade
    }


def match_folder_to_class(folder_name: str, mode: str = "10class") -> Tuple[int, str]:
    """Phân giải nhãn thư mục an toàn không bị va chạm chuỗi con."""
    f = str(folder_name).lower().strip()
    c10_order = ["0-10", "10-20", "20-30", "30-40", "40-50", "50-60", "60-70", "70-80", "80-90", "90-100"]
    for i, pat in enumerate(c10_order):
        if re.search(rf"(?:^|[_\-/]){re.escape(pat)}(?:$|[_\-/])", f):
            c10_idx = i
            c5_idx = min(4, c10_idx // 2)
            if mode == "10class":
                return c10_idx, CLASS_NAMES_10[c10_idx]
            else:
                return c5_idx, CLASS_NAMES_5[c5_idx]
    return 0, CLASS_NAMES_10[0]


# ==============================================================================
# 4. TIẾN TRÌNH SUY LUẬN & TRÍCH XUẤT TOÀN DIỆN (639 ẢNH CHANH DÂY)
# ==============================================================================
valid_exts = {".jpg", ".jpeg", ".png", ".bmp"}
all_img_files = sorted([f for f in DATA_DIR.rglob("*") if f.is_file() and f.suffix.lower() in valid_exts and not f.name.startswith(".")])
print(f"\n🍈 Tìm thấy tổng cộng: {len(all_img_files)} ảnh chanh dây")

transform_eval = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

per_image_records = []
color_hist_70_list = []
representative_samples_by_class = {} # Lưu 1 ảnh tiêu biểu mỗi lớp 0-10 để trực quan hóa

print("\n🚀 Đang thực thi suy luận Local & trích xuất đồng thời toàn bộ chỉ số màu...")
t_start = time.time()

for img_p in tqdm(all_img_files, desc="Trích xuất chỉ số màu"):
    raw_bytes = img_p.read_bytes()
    img_bgr = cv2.imdecode(np.frombuffer(raw_bytes, np.uint8), cv2.IMREAD_COLOR)
    if img_bgr is None:
        continue

    # 1. Trích xuất đặc trưng màu sắc và phân đoạn
    color_metrics, seg_vis, fruit_mask = extract_all_color_metrics(img_bgr)
    morph_metrics = extract_morphology_metrics(img_bgr)

    # 2. Chuẩn bị tensor đầu vào cho mô hình AI
    rgb_384 = cv2.resize(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), (384, 384))
    bgr_384 = cv2.resize(img_bgr, (384, 384))
    hist_70 = extract_continuous_color_histogram(bgr_384)
    color_hist_70_list.append(hist_70)

    t_img = transform_eval(rgb_384).unsqueeze(0).to(DEVICE)
    t_hist = torch.tensor(hist_70, dtype=torch.float32).unsqueeze(0).to(DEVICE)

    # 3. Suy luận mô hình SOTA V5 Continuous LDL
    with torch.no_grad():
        p10 = model_10.predict_distribution(t_img, t_hist).cpu().numpy()[0]
        r10 = float(np.sum(p10 * model_10.centers.cpu().numpy()))
        p5 = model_5.predict_distribution(t_img, t_hist).cpu().numpy()[0]
        r5 = float(np.sum(p5 * model_5.centers.cpu().numpy()))

    pred_c10 = int(np.argmax(p10))
    pred_c5 = int(np.argmax(p5))
    conf_10 = float(p10[pred_c10]) * 100.0
    conf_5 = float(p5[pred_c5]) * 100.0

    # Phân giải thông tin ảnh
    folder_name = img_p.parent.name
    true_c10, true_name_10 = match_folder_to_class(folder_name, mode="10class")
    true_c5, true_name_5 = match_folder_to_class(folder_name, mode="5class")
    true_r = (true_c10 * 10.0) + 5.0 # Tâm bin ground truth

    # Bóc tách Fruit ID và Angle ID
    stem_parts = img_p.stem.split(".")
    try:
        fruit_id = int(stem_parts[0])
    except ValueError:
        fruit_id = 0
    try:
        angle_id = int(stem_parts[1]) if len(stem_parts) > 1 else 1
    except ValueError:
        angle_id = 1

    rec = {
        "filepath": str(img_p.relative_to(BASE_DIR) if img_p.is_relative_to(BASE_DIR) else img_p),
        "filename": img_p.name,
        "folder": folder_name,
        "fruit_id": fruit_id,
        "angle_id": angle_id,
        
        # Dự đoán Mô hình 10 Ngưỡng SOTA V5
        "Pred_Ripeness_10_%": round(r10, 2),
        "Pred_Class_10": pred_c10,
        "Pred_Class_Name_10": CLASS_NAMES_10[pred_c10],
        "Confidence_10_%": round(conf_10, 2),
        
        # Dự đoán Mô hình 5 Ngưỡng
        "Pred_Ripeness_5_%": round(r5, 2),
        "Pred_Class_5": pred_c5,
        "Pred_Class_Name_5": CLASS_NAMES_5[pred_c5],
        "Confidence_5_%": round(conf_5, 2),

        # Ground Truth tham chiếu
        "True_Ripeness_%": true_r,
        "True_Class_10": true_c10,
        "True_Class_5": true_c5,
        "Error_Ripeness_10_%": round(abs(r10 - true_r), 2),
        "Is_Top1_Exact_10": (pred_c10 == true_c10),
        "Is_Off_By_1_10": (abs(pred_c10 - true_c10) <= 1),
    }

    # Bổ sung toàn bộ chỉ số màu sắc
    rec.update(color_metrics)
    # Bổ sung kích thước hình thái
    rec.update(morph_metrics)

    # Thêm xác suất từng bin cho 10 lớp và 5 lớp
    for k in range(10):
        rec[f"Prob_10_Bin_{k}_{CLASS_NAMES_10[k]}"] = round(float(p10[k]), 4)
    for k in range(5):
        rec[f"Prob_5_Bin_{k}_{CLASS_NAMES_5[k]}"] = round(float(p5[k]), 4)

    per_image_records.append(rec)

    # Lưu mẫu đại diện cho vẽ hình minh họa
    if true_c10 not in representative_samples_by_class and seg_vis is not None:
        representative_samples_by_class[true_c10] = {
            "bgr": cv2.resize(img_bgr, (256, 256)),
            "seg": cv2.resize(seg_vis, (256, 256)),
            "name": CLASS_NAMES_10[true_c10],
            "pred_r": r10,
            "cci": color_metrics.get("Fruit_Color_Index_CCI", 0.0),
            "green_pct": color_metrics.get("Pigment_Green_%", 0.0),
            "purple_pct": color_metrics.get("Pigment_Purple_%", 0.0),
        }

elapsed = time.time() - t_start
print(f"✅ Hoàn thành suy luận & trích xuất {len(per_image_records)} ảnh trong {elapsed:.1f}s ({elapsed/len(per_image_records)*1000:.1f} ms/ảnh)!")

df_images = pd.DataFrame(per_image_records)


# ==============================================================================
# 5. TỔNG HỢP CẤP ĐỘ QUẢ (N = 106 QUẢ, TRUNG BÌNH 6 GÓC CHỤP)
# ==============================================================================
print("\n📊 Đang tổng hợp dữ liệu cấp độ quả (106 quả, 6 góc chụp)...")

def mode_first(x):
    m = stats.mode(x, keepdims=False)
    return m[0] if isinstance(m, (list, np.ndarray)) else m

fruit_summary_records = []
for fid, g in df_images.groupby("fruit_id", sort=True):
    rep_count = len(g)
    r10_mean = g["Pred_Ripeness_10_%"].mean()
    r10_std = g["Pred_Ripeness_10_%"].std() if rep_count > 1 else 0.0
    r5_mean = g["Pred_Ripeness_5_%"].mean()
    
    vote_c10 = int(stats.mode(g["Pred_Class_10"], keepdims=False)[0])
    vote_c5 = int(stats.mode(g["Pred_Class_5"], keepdims=False)[0])
    
    true_c10_fruit = int(stats.mode(g["True_Class_10"], keepdims=False)[0])
    true_c5_fruit = int(stats.mode(g["True_Class_5"], keepdims=False)[0])

    row = {
        "Fruit_ID": fid,
        "So_Goc_Chup": rep_count,
        "Do_Chin_TB_10_Nguong_%": round(r10_mean, 2),
        "Do_Lech_Chuan_Sigma_%": round(r10_std, 2), # Thước đo vàng góc chụp
        "Do_Chin_Min_%": round(g["Pred_Ripeness_10_%"].min(), 2),
        "Do_Chin_Max_%": round(g["Pred_Ripeness_10_%"].max(), 2),
        "Pham_Vi_Lech_Range_%": round(g["Pred_Ripeness_10_%"].max() - g["Pred_Ripeness_10_%"].min(), 2),
        "Phan_Lop_Vote_10": vote_c10,
        "Phan_Lop_Name_10": CLASS_NAMES_10[vote_c10],
        "Do_Chin_TB_5_Nguong_%": round(r5_mean, 2),
        "Phan_Lop_Vote_5": vote_c5,
        "Phan_Lop_Name_5": CLASS_NAMES_5[vote_c5],
        "True_Class_10": true_c10_fruit,
        "True_Class_5": true_c5_fruit,
        "Is_Fruit_Top1_Exact": (vote_c10 == true_c10_fruit),

        # Trung bình các chỉ số màu CIELAB
        "CIELAB_L*_mean": round(g["CIELAB_L*"].mean(), 2),
        "CIELAB_a*_mean": round(g["CIELAB_a*"].mean(), 2),
        "CIELAB_b*_mean": round(g["CIELAB_b*"].mean(), 2),
        "Chroma_C*_mean": round(g["Chroma_C*"].mean(), 2),
        "Hue_Angle_deg_mean": round(g["Hue_Angle_deg"].mean(), 2),

        # Trung bình 4 thành phần sắc tố
        "Pigment_Green_%_mean": round(g["Pigment_Green_%"].mean(), 2),
        "Pigment_Yellow_%_mean": round(g["Pigment_Yellow_%"].mean(), 2),
        "Pigment_Red_%_mean": round(g["Pigment_Red_%"].mean(), 2),
        "Pigment_Purple_%_mean": round(g["Pigment_Purple_%"].mean(), 2),

        # Chỉ số màu nông học CCI & NDRGI
        "Fruit_Color_Index_CCI_mean": round(g["Fruit_Color_Index_CCI"].mean(), 2),
        "NDRGI_Index_mean": round(g["NDRGI_Index"].mean(), 4),
        "Expert_Ripeness_%_mean": round(g["Expert_Ripeness_%"].mean(), 2),

        # Kích thước hình thái học trung bình
        "Chieu_Rong_TB_CR_mm": round(g["width_CR_mm"].mean(), 2),
        "Chieu_Cao_TB_Height_mm": round(g["height_mm"].mean(), 2),
        "The_Tich_Uoc_Tinh_mL": round(g["est_volume_ml"].mean(), 2),
        "Do_Tron_Circularity": round(g["circularity"].mean(), 3),
        "Phan_Hang_Thuong_Mai": g["size_grade"].iloc[0] if "size_grade" in g.columns else "N/A"
    }
    fruit_summary_records.append(row)

df_fruits = pd.DataFrame(fruit_summary_records)
print(f"✓ Đã tổng hợp thành công {len(df_fruits)} cá thể quả RP9.")


# ==============================================================================
# 6. THỐNG KÊ CHỈ SỐ MÀU THEO TỪNG CẤP ĐỘ CHÍN (10 LỚP & 5 LỚP)
# ==============================================================================
# 6.1 Thống kê theo 10 lớp
order_10 = CLASS_NAMES_10
df_images["Class_10_Cat"] = pd.Categorical(df_images["Pred_Class_Name_10"], categories=order_10, ordered=True)

df_stats_10 = df_images.groupby("Class_10_Cat", observed=False).agg(
    So_Anh=("filename", "count"),
    Do_Chin_TB_Pct=("Pred_Ripeness_10_%", "mean"),
    CIELAB_a_star=("CIELAB_a*", "mean"),
    CIELAB_b_star=("CIELAB_b*", "mean"),
    CIELAB_L_star=("CIELAB_L*", "mean"),
    Chroma_C_star=("Chroma_C*", "mean"),
    Color_Index_CCI=("Fruit_Color_Index_CCI", "mean"),
    Pigment_Green_Pct=("Pigment_Green_%", "mean"),
    Pigment_Yellow_Pct=("Pigment_Yellow_%", "mean"),
    Pigment_Red_Pct=("Pigment_Red_%", "mean"),
    Pigment_Purple_Pct=("Pigment_Purple_%", "mean"),
    Expert_Ripeness_Pct=("Expert_Ripeness_%", "mean"),
    Chieu_Rong_CR_mm=("width_CR_mm", "mean"),
    Chieu_Cao_H_mm=("height_mm", "mean"),
    The_Tich_V_mL=("est_volume_ml", "mean"),
).reset_index().round(2)

# 6.2 Thống kê theo 5 lớp
order_5 = CLASS_NAMES_5
df_images["Class_5_Cat"] = pd.Categorical(df_images["Pred_Class_Name_5"], categories=order_5, ordered=True)

df_stats_5 = df_images.groupby("Class_5_Cat", observed=False).agg(
    So_Anh=("filename", "count"),
    Do_Chin_TB_Pct=("Pred_Ripeness_5_%", "mean"),
    CIELAB_a_star=("CIELAB_a*", "mean"),
    CIELAB_b_star=("CIELAB_b*", "mean"),
    CIELAB_L_star=("CIELAB_L*", "mean"),
    Chroma_C_star=("Chroma_C*", "mean"),
    Color_Index_CCI=("Fruit_Color_Index_CCI", "mean"),
    Pigment_Green_Pct=("Pigment_Green_%", "mean"),
    Pigment_Yellow_Pct=("Pigment_Yellow_%", "mean"),
    Pigment_Red_Pct=("Pigment_Red_%", "mean"),
    Pigment_Purple_Pct=("Pigment_Purple_%", "mean"),
    Expert_Ripeness_Pct=("Expert_Ripeness_%", "mean"),
    Chieu_Rong_CR_mm=("width_CR_mm", "mean"),
    Chieu_Cao_H_mm=("height_mm", "mean"),
    The_Tich_V_mL=("est_volume_ml", "mean"),
).reset_index().round(2)


# ==============================================================================
# 7. MA TRẬN TƯƠNG QUAN PEARSON & SPEARMAN GIỮA ĐỘ CHÍN & CHỈ SỐ MÀU
# ==============================================================================
color_corr_cols = [
    "Pred_Ripeness_10_%", "CIELAB_a*", "CIELAB_b*", "CIELAB_L*", "Chroma_C*",
    "Fruit_Color_Index_CCI", "Pigment_Green_%", "Pigment_Yellow_%", "Pigment_Red_%", "Pigment_Purple_%",
    "Expert_Ripeness_%", "width_CR_mm", "height_mm", "est_volume_ml"
]
col_display_names = [
    "Độ chín LDL r (%)", "Sắc độ a* (CIELAB)", "Sắc độ b* (CIELAB)", "Độ sáng L* (CIELAB)", "Sắc độ Chroma C*",
    "Chỉ số màu CCI", "Sắc tố Xanh (%)", "Sắc tố Vàng (%)", "Sắc tố Đỏ (%)", "Sắc tố Tím (%)",
    "Độ chín Chuyên gia (%)", "Chiều rộng CR (mm)", "Chiều cao Height (mm)", "Thể tích Volume (mL)"
]

df_corr_subset = df_images[color_corr_cols].copy()
df_corr_subset.columns = col_display_names
corr_pearson = df_corr_subset.corr(method="pearson").round(4)
corr_spearman = df_corr_subset.corr(method="spearman").round(4)

# Tính riêng bảng tương quan giữa Độ chín LDL r với các chỉ số màu kèm p-value
r_val_pred = df_images["Pred_Ripeness_10_%"].values
corr_summary_rows = []
for c, disp in zip(color_corr_cols[1:], col_display_names[1:]):
    val_arr = df_images[c].values
    r_pears, p_pears = stats.pearsonr(r_val_pred, val_arr)
    r_spear, p_spear = stats.spearmanr(r_val_pred, val_arr)
    corr_summary_rows.append({
        "Chỉ số Màu / Hình thái": disp,
        "Hệ số Pearson r": round(r_pears, 4),
        "Hệ số Xác định R²": round(r_pears**2, 4),
        "p-value Pearson": f"{p_pears:.2e}" if p_pears < 0.0001 else f"{p_pears:.4f}",
        "Hệ số Spearman ρ": round(r_spear, 4),
        "Mức độ Tương quan": "Rất chặt chẽ (|r| >= 0.85)" if abs(r_pears) >= 0.85 else ("Chặt chẽ (0.65 - 0.85)" if abs(r_pears) >= 0.65 else ("Trung bình" if abs(r_pears) >= 0.4 else "Yếu/Độc lập"))
    })
df_corr_ripeness = pd.DataFrame(corr_summary_rows)


# ==============================================================================
# 8. XUẤT CÁC BIỂU ĐỒ TRỰC QUAN HÓA XUẤT BẢN KHOA HỌC 300 DPI
# ==============================================================================
print("\n📈 Đang vẽ và lưu các biểu đồ xuất bản khoa học 300 DPI...")

# 8.1 Biểu đồ biến thiên 4 thành phần sắc tố qua 10 ngưỡng độ chín
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)

x_indices = np.arange(10)
g_line = df_stats_10["Pigment_Green_Pct"].values
y_line = df_stats_10["Pigment_Yellow_Pct"].values
r_line = df_stats_10["Pigment_Red_Pct"].values
p_line = df_stats_10["Pigment_Purple_Pct"].values

# Panel 1: Đồ thị đường cong động học chuyển pha sắc tố
ax1.plot(x_indices, g_line, "o-", color="#2e7d32", linewidth=2.5, markersize=7, label="Sắc tố Xanh (Chlorophyll)")
ax1.plot(x_indices, y_line, "s-", color="#fbc02d", linewidth=2.5, markersize=7, label="Sắc tố Vàng (Carotenoid)")
ax1.plot(x_indices, r_line, "^-", color="#d32f2f", linewidth=2.5, markersize=7, label="Sắc tố Đỏ (Early Anthocyanin)")
ax1.plot(x_indices, p_line, "D-", color="#6a1b9a", linewidth=2.5, markersize=7, label="Sắc tố Tím sẫm (Deep Anthocyanin)")

ax1.set_title("(a) Động Học Chuyển Màu 4 Thành Phần Sắc Tố\nTheo 10 Ngưỡng Độ Chín Dự Đoán LDL", fontsize=11, fontweight="bold", pad=12)
ax1.set_xlabel("Phân Lớp Ngưỡng Độ Chín (Predicted Class Bin)", fontsize=10, fontweight="bold")
ax1.set_ylabel("Tỷ Lệ Diện Tích Sắc Tố Trung Bình (%)", fontsize=10, fontweight="bold")
ax1.set_xticks(x_indices)
ax1.set_xticklabels(CLASS_NAMES_10, rotation=25, ha="right", fontsize=9)
ax1.set_ylim(-2, 102)
ax1.grid(True, linestyle="--", alpha=0.5)
ax1.legend(loc="center right", fontsize=9, framealpha=0.9)

# Panel 2: Biểu đồ diện tích xếp chồng (Stacked Area Chart)
ax2.stackplot(x_indices, g_line, y_line, r_line, p_line,
              labels=["Xanh (Chlorophyll)", "Vàng (Carotenoid)", "Đỏ (Early Anthocyanin)", "Tím (Deep Anthocyanin)"],
              colors=["#4caf50", "#ffeb3b", "#ef5350", "#ab47bc"], alpha=0.85)

ax2.set_title("(b) Phân Bố Tương Đối Thành Phần Sắc Tố Vỏ Quả\n(Phân Rã 100% Bề Mặt Sắc Tố)", fontsize=11, fontweight="bold", pad=12)
ax2.set_xlabel("Phân Lớp Ngưỡng Độ Chín (Predicted Class Bin)", fontsize=10, fontweight="bold")
ax2.set_ylabel("Cơ Cấu Sắc Tố Tích Lũy (%)", fontsize=10, fontweight="bold")
ax2.set_xticks(x_indices)
ax2.set_xticklabels(CLASS_NAMES_10, rotation=25, ha="right", fontsize=9)
ax2.set_ylim(0, 100)
ax2.grid(True, linestyle="--", alpha=0.4)
ax2.legend(loc="upper left", fontsize=9, framealpha=0.9)

plt.tight_layout()
chart_pigments_path = OUT_DIR / "RP9_Bieu_Do_Bien_Thien_4_Sac_To_10_Nguong.png"
plt.savefig(chart_pigments_path, dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"✓ Đã lưu biểu đồ sắc tố 4 màu: {chart_pigments_path.name}")


# 8.2 Biểu đồ hồi quy tương quan 4-Panel (r vs a*, CCI, b*, L*)
fig, axes = plt.subplots(2, 2, figsize=(13, 10), dpi=300)

plot_cfgs = [
    {"ax": axes[0, 0], "col": "CIELAB_a*", "name": "Sắc độ a* (CIELAB - Trục Lục/Tím)", "unit": "", "color": "#8e24aa", "panel": "(a)"},
    {"ax": axes[0, 1], "col": "Fruit_Color_Index_CCI", "name": "Chỉ số Màu Vỏ Trái CCI (Citrus Color Index)", "unit": "", "color": "#d81b60", "panel": "(b)"},
    {"ax": axes[1, 0], "col": "CIELAB_b*", "name": "Sắc độ b* (CIELAB - Trục Lam/Vàng)", "unit": "", "color": "#fbc02d", "panel": "(c)"},
    {"ax": axes[1, 1], "col": "CIELAB_L*", "name": "Độ sáng L* (CIELAB - Lightness)", "unit": "", "color": "#00897b", "panel": "(d)"},
]

x_all_r = df_images["Pred_Ripeness_10_%"].values

for cfg in plot_cfgs:
    ax = cfg["ax"]
    y_val = df_images[cfg["col"]].values
    r_val, p_val = stats.pearsonr(x_all_r, y_val)
    slope, intercept = np.polyfit(x_all_r, y_val, 1)

    ax.scatter(x_all_r, y_val, alpha=0.35, color=cfg["color"], edgecolors="none", s=25)
    
    # Vẽ đường hồi quy
    x_line = np.linspace(0, 100, 100)
    ax.plot(x_line, slope * x_line + intercept, color="#c62828", linewidth=2.2,
            label=f"Hồi quy: y = {slope:.3f}x + {intercept:.2f}\nr = {r_val:.3f} (R² = {r_val**2:.3f})")
    
    ax.set_title(f"{cfg['panel']} Tương quan: Độ chín LDL vs {cfg['name']}", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Độ chín dự đoán của mô hình LDL r (%)", fontsize=9.5, fontweight="bold")
    ax.set_ylabel(cfg["name"], fontsize=9.5, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper left" if slope < 0 else "lower right", fontsize=9, framealpha=0.9)

plt.tight_layout()
chart_reg_path = OUT_DIR / "RP9_Hoi_Quy_Tuong_Quan_Nguong_vs_CIELAB_CCI.png"
plt.savefig(chart_reg_path, dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"✓ Đã lưu biểu đồ hồi quy tương quan CIELAB & CCI: {chart_reg_path.name}")


# 8.3 Ma trận nhiệt tương quan toàn diện Heatmap
fig, ax = plt.subplots(figsize=(12, 10), dpi=300)
mask_tri = np.triu(np.ones_like(corr_pearson, dtype=bool))
sns.heatmap(corr_pearson, mask=mask_tri, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1.0, vmax=1.0,
            linewidths=0.5, cbar_kws={"label": "Hệ số tương quan tuyến tính Pearson r", "shrink": 0.8}, ax=ax)
ax.set_title("Ma Trận Tương Quan Tuyến Tính Pearson Toàn Diện\nGiữa Độ Chín Dự Đoán LDL, Các Chỉ Số Màu Sắc Và Kích Thước Hình Thái",
             fontsize=12, fontweight="bold", pad=15)
plt.xticks(rotation=45, ha="right", fontsize=9)
plt.yticks(rotation=0, fontsize=9)
plt.tight_layout()
chart_heatmap_path = OUT_DIR / "RP9_Ma_Tran_Tuong_Quan_Nguong_vs_Chi_So_Mau.png"
plt.savefig(chart_heatmap_path, dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"✓ Đã lưu ma trận tương quan Heatmap: {chart_heatmap_path.name}")


# 8.4 Trực quan hóa phân rã 4 thành phần màu trên 10 quả tiêu biểu (10 Ngưỡng)
fig, axes = plt.subplots(2, 5, figsize=(15, 6.5), dpi=300)
axes = axes.flatten()

for c_idx in range(10):
    ax = axes[c_idx]
    if c_idx in representative_samples_by_class:
        sample_info = representative_samples_by_class[c_idx]
        bgr = sample_info["bgr"]
        seg = sample_info["seg"]
        # Ghép ảnh gốc bên trái, ảnh phân màu bên phải
        vis_pair = np.hstack([cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), seg])
        ax.imshow(vis_pair)
        ax.set_title(f"Lớp {CLASS_NAMES_10[c_idx]}\nPred r: {sample_info['pred_r']:.1f}% | CCI: {sample_info['cci']:.1f}\nXanh: {sample_info['green_pct']:.0f}% | Tím: {sample_info['purple_pct']:.0f}%",
                     fontsize=8.5, fontweight="bold")
    ax.axis("off")

plt.suptitle("Minh Họa Phân Rã 4 Sắc Tố Sinh Học (Gốc vs Mặt Nạ Sắc Tố) Qua 10 Ngưỡng Độ Chín\n[Xanh lá = Diệp lục | Vàng = Carotenoid | Đỏ = Anthocyanin sớm | Tím = Anthocyanin sẫm]",
             fontsize=11.5, fontweight="bold", y=1.02)
plt.tight_layout()
chart_mosaic_path = OUT_DIR / "RP9_Minh_Hoa_Phan_Ra_Sac_To_10_Nguong.png"
plt.savefig(chart_mosaic_path, dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"✓ Đã lưu ảnh minh họa phân rã 10 ngưỡng: {chart_mosaic_path.name}")


# ==============================================================================
# 9. XUẤT CÁC FILE DỮ LIỆU CSV & SỔ CÁI BÁO CÁO EXCEL ĐA TRANG TÍNH
# ==============================================================================
print("\n💾 Đang xuất các file dữ liệu CSV và sổ cái Excel khoa học...")

# 9.1 Xuất CSV chi tiết từng ảnh (639 ảnh)
csv_images_path = OUT_DIR / "RP9_Chi_So_Mau_Va_Du_Doan_Nguong_639_Anh.csv"
df_images.to_csv(csv_images_path, index=False, encoding="utf-8-sig")

# 9.2 Xuất CSV tổng hợp cấp độ quả (106 quả)
csv_fruits_path = OUT_DIR / "RP9_Tong_Hop_Chi_So_Mau_106_Qua.csv"
df_fruits.to_csv(csv_fruits_path, index=False, encoding="utf-8-sig")

# 9.3 Xuất CSV thống kê theo 10 ngưỡng và 5 ngưỡng
csv_stats10_path = OUT_DIR / "RP9_Thong_Ke_Chi_So_Mau_Theo_10_Nguong.csv"
df_stats_10.to_csv(csv_stats10_path, index=False, encoding="utf-8-sig")

csv_stats5_path = OUT_DIR / "RP9_Thong_Ke_Chi_So_Mau_Theo_5_Nguong.csv"
df_stats_5.to_csv(csv_stats5_path, index=False, encoding="utf-8-sig")

# 9.4 Xuất CSV ma trận tương quan
csv_corr_path = OUT_DIR / "RP9_Ma_Tran_Tuong_Quan_Nguong_vs_Chi_So_Mau.csv"
corr_pearson.to_csv(csv_corr_path, encoding="utf-8-sig")

csv_corr_summary_path = OUT_DIR / "RP9_Bang_Doi_Chuan_Tuong_Quan_Do_Chin_vs_Chi_So_Mau.csv"
df_corr_ripeness.to_csv(csv_corr_summary_path, index=False, encoding="utf-8-sig")

# 9.5 Lưu vector phân bố màu 70 chiều dạng nén .NPZ
npz_color_path = OUT_DIR / "RP9_Continuous_Color_Histograms_70D.npz"
np.savez_compressed(
    npz_color_path,
    color_histograms_70d=np.array(color_hist_70_list, dtype=np.float32),
    filenames=df_images["filename"].values,
    fruit_ids=df_images["fruit_id"].values,
    pred_ripeness_10=df_images["Pred_Ripeness_10_%"].values
)

# 9.6 Xuất Sổ cái Excel đa trang tính chuyên nghiệp (6 Sheets)
excel_master_path = OUT_DIR / "RP9_Bao_Cao_Khoa_Hoc_Trich_Xuat_Chi_So_Mau.xlsx"
with pd.ExcelWriter(excel_master_path, engine="openpyxl") as writer:
    df_images.to_excel(writer, sheet_name="1. Chi Tiết 639 Ảnh", index=False)
    df_fruits.to_excel(writer, sheet_name="2. Tổng Hợp 106 Quả", index=False)
    df_stats_10.to_excel(writer, sheet_name="3. Thống Kê 10 Ngưỡng", index=False)
    df_stats_5.to_excel(writer, sheet_name="4. Thống Kê 5 Ngưỡng", index=False)
    df_corr_ripeness.to_excel(writer, sheet_name="5. Đối Chuẩn Tương Quan", index=False)
    corr_pearson.to_excel(writer, sheet_name="6. Ma Trận Tương Quan Toàn Diện")

print(f"✓ Đã lưu sổ cái Excel đa trang tính hoàn chỉnh: {excel_master_path.name} ({excel_master_path.stat().st_size / 1024:.1f} KB)")


# ==============================================================================
# 10. TỔNG KẾT BÁO CÁO KHOA HỌC
# ==============================================================================
print("\n" + "=" * 88)
print("🎉 KẾT QUẢ TRÍCH XUẤT CHỈ SỐ MÀU & ĐỐI CHUẨN NGƯỠNG ĐỘ CHÍN HOÀN TẤT XUẤT SẮC!")
print("=" * 88)
print(f"🍈 Tổng số ảnh đã phân tích             : {len(df_images)} ảnh")
print(f"🍈 Tổng số cá thể quả độc lập          : {len(df_fruits)} quả")
print(f"🎯 Độ chính xác Top-1 (Cấp độ Quả)     : {df_fruits['Is_Fruit_Top1_Exact'].mean()*100:.2f}%")
print(f"🎯 Độ chính xác Top-1 (Cấp độ Ảnh)     : {df_images['Is_Top1_Exact_10'].mean()*100:.2f}%")
print(f"🛡️ Độ chính xác Off-by-1 (Cấp độ Ảnh)   : {df_images['Is_Off_By_1_10'].mean()*100:.2f}%")
print(f"📐 Sai số tuyệt đối trung bình (MAE)   : {df_images['Error_Ripeness_10_%'].mean():.2f}%")
print(f"📐 Độ lệch chuẩn góc chụp TB (σ_intra) : {df_fruits['Do_Lech_Chuan_Sigma_%'].mean():.2f}% (Bất biến hình học)")

print("\n📊 CÁC HỆ SỐ TƯƠNG QUAN NỔI BẬT VỚI ĐỘ CHÍN DỰ ĐOÁN LDL (r_pred):")
for idx, row in df_corr_ripeness.head(6).iterrows():
    print(f"   • {row['Chỉ số Màu / Hình thái']:<38}: r = {row['Hệ số Pearson r']:>7} | R² = {row['Hệ số Xác định R²']:>6} | {row['Mức độ Tương quan']}")

print("\n📁 DANH MỤC TẬP TIN XUẤT RA TẠI THƯ MỤC:")
print(f"   📂 {OUT_DIR}")
print(f"   ├── 📑 {excel_master_path.name} (Sổ cái Excel đa trang tính 6 Sheets)")
print(f"   ├── 📄 {csv_images_path.name} (Bảng chi tiết 639 ảnh)")
print(f"   ├── 📄 {csv_fruits_path.name} (Bảng tổng hợp 106 quả)")
print(f"   ├── 📄 {csv_stats10_path.name} (Thống kê theo 10 ngưỡng độ chín)")
print(f"   ├── 📄 {csv_stats5_path.name} (Thống kê theo 5 ngưỡng thương mại)")
print(f"   ├── 📄 {csv_corr_summary_path.name} (Bảng đối chuẩn tương quan khoa học)")
print(f"   ├── 📊 {chart_pigments_path.name} (Đồ thị biến thiên 4 sắc tố 300 DPI)")
print(f"   ├── 📊 {chart_reg_path.name} (Đồ thị hồi quy tương quan CIELAB & CCI 300 DPI)")
print(f"   ├── 📊 {chart_heatmap_path.name} (Ma trận nhiệt tương quan toàn diện 300 DPI)")
print(f"   └── 🖼️ {chart_mosaic_path.name} (Ảnh minh họa phân rã sắc tố 10 ngưỡng 300 DPI)")
print("=" * 88)
