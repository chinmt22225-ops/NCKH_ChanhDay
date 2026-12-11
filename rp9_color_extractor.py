"""
RP9 Passion Fruit - Optical Color Feature Extractor (V6.0)
===========================================================
Module trích xuất các đặc trưng sắc tố quang học chất lượng cao:
1. extract_clean_color_prior_5d: 5 chỉ số sắc tố SNR cao nhất (Độ tin cậy tối thượng)
2. extract_lab_hsv_color_prior_12d: 12 chỉ số sắc tố sinh hóa & phân bố vi đốm

Tác giả: AI Research & Plant Physiology Engineering Pipeline
Phiên bản: 6.0 (Clean Dual-Stream Late Fusion Architecture)
"""

import cv2
import numpy as np
from typing import Tuple, Dict, Optional
from pathlib import Path


def extract_clean_color_prior_5d(bgr_img: np.ndarray) -> np.ndarray:
    """
    Trích xuất 5 đặc trưng sắc tố vật lý có Tỷ số Tín hiệu trên Nhiễu (SNR) cao nhất:
    1. R_purple : Tỷ lệ diện tích sắc tố tím Anthocyanin (Cyanidin-3-glucoside)
    2. R_green  : Tỷ lệ diện tích sắc tố xanh diệp lục (Chlorophyll)
    3. Norm_a*  : Sắc độ trung bình trục a* (CIELAB - Lục -> Tím)
    4. Norm_b*  : Sắc độ trung bình trục b* (CIELAB - Vàng)
    5. Norm_Hue : Góc màu trung bình (HSV Color Wheel)
    """
    if bgr_img is None or bgr_img.size == 0:
        return np.zeros(5, dtype=np.float32)

    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    fruit_bool = gray > 10
    total_pixels = int(np.sum(fruit_bool))
    if total_pixels == 0:
        return np.zeros(5, dtype=np.float32)

    hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2LAB)

    h_val = hsv[:, :, 0].astype(np.float32)[fruit_bool]
    a_val = lab[:, :, 1].astype(np.float32)[fruit_bool] - 128.0
    b_val = lab[:, :, 2].astype(np.float32)[fruit_bool] - 128.0

    # 1. Sắc tố xanh Chlorophyll
    mask_green = (a_val <= -1.0) | ((h_val >= 21.0) & (a_val <= 3.0))

    # 2. Sắc tố tím Anthocyanin
    mask_purple = (~mask_green) & (
        ((b_val < 22.0) & (a_val >= 20.0)) |
        ((a_val >= 18.0) & ((h_val < 7.0) | (h_val >= 140.0))) |
        (a_val >= 31.0)
    )

    purple_ratio = float(np.sum(mask_purple)) / total_pixels
    green_ratio = float(np.sum(mask_green)) / total_pixels
    norm_a = float(np.clip((np.mean(a_val) + 50.0) / 110.0, 0.0, 1.0))
    norm_b = float(np.clip((np.mean(b_val) + 10.0) / 70.0, 0.0, 1.0))
    norm_hue = float(np.clip(np.mean(h_val) / 180.0, 0.0, 1.0))

    return np.array([purple_ratio, green_ratio, norm_a, norm_b, norm_hue], dtype=np.float32)


def extract_lab_hsv_color_prior_12d(bgr_img: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
    """Trích xuất 12 chỉ số sinh hóa và phân bố không gian vi mô."""
    if bgr_img is None or bgr_img.size == 0:
        return np.zeros(12, dtype=np.float32), {}

    H, W = bgr_img.shape[:2]
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    fruit_bool = gray > 10
    total_fruit_pixels = int(np.sum(fruit_bool))
    if total_fruit_pixels == 0:
        return np.zeros(12, dtype=np.float32), {}

    hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2LAB)

    h_val = hsv[:, :, 0].astype(np.float32)[fruit_bool]
    s_val = hsv[:, :, 1].astype(np.float32)[fruit_bool]
    v_val = hsv[:, :, 2].astype(np.float32)[fruit_bool]
    a_val = lab[:, :, 1].astype(np.float32)[fruit_bool] - 128.0
    b_val = lab[:, :, 2].astype(np.float32)[fruit_bool] - 128.0

    mask_green = (a_val <= -1.0) | ((h_val >= 21.0) & (a_val <= 3.0))
    mask_purple = (~mask_green) & (((b_val < 22.0) & (a_val >= 20.0)) | ((a_val >= 18.0) & ((h_val < 7.0) | (h_val >= 140.0))) | (a_val >= 31.0))
    mask_red = (~mask_green) & (~mask_purple) & ((a_val >= 8.0) | ((h_val < 16.0) & (a_val >= 3.0)))
    mask_yellow = (~mask_green) & (~mask_purple) & (~mask_red)

    r_green = float(np.sum(mask_green)) / total_fruit_pixels
    r_yellow = float(np.sum(mask_yellow)) / total_fruit_pixels
    r_red = float(np.sum(mask_red)) / total_fruit_pixels
    r_purple = float(np.sum(mask_purple)) / total_fruit_pixels

    norm_mean_a = float(np.clip((np.mean(a_val) + 50.0) / 110.0, 0.0, 1.0))
    norm_std_a = float(np.clip(np.std(a_val) / 35.0, 0.0, 1.0))
    norm_mean_b = float(np.clip((np.mean(b_val) + 10.0) / 70.0, 0.0, 1.0))
    norm_std_b = float(np.clip(np.std(b_val) / 25.0, 0.0, 1.0))
    norm_mean_hue = float(np.clip(np.mean(h_val) / 180.0, 0.0, 1.0))
    norm_std_hue = float(np.clip(np.std(h_val) / 60.0, 0.0, 1.0))

    half_h = H // 2
    top_f = fruit_bool[:half_h, :]
    bot_f = fruit_bool[half_h:, :]
    top_tot = max(1, int(np.sum(top_f)))
    bot_tot = max(1, int(np.sum(bot_f)))

    full_p = np.zeros((H, W), dtype=bool)
    full_p[fruit_bool] = mask_purple
    p_top = float(np.sum(full_p[:half_h, :])) / top_tot
    p_bot = float(np.sum(full_p[half_h:, :])) / bot_tot
    norm_delta_asym = float(np.clip(abs(p_top - p_bot), 0.0, 1.0))

    grid_ratios = []
    bh, bw = H // 4, W // 4
    for r in range(4):
        for c in range(4):
            gf = fruit_bool[r*bh:(r+1)*bh, c*bw:(c+1)*bw]
            gtot = int(np.sum(gf))
            if gtot > 50:
                gpurp = int(np.sum(full_p[r*bh:(r+1)*bh, c*bw:(c+1)*bw]))
                grid_ratios.append(gpurp / gtot)
    patch_entropy = float(np.std(grid_ratios)) if len(grid_ratios) > 1 else 0.0
    norm_patch_entropy = float(np.clip(patch_entropy / 0.50, 0.0, 1.0))

    vec12 = np.array([
        r_green, r_yellow, r_red, r_purple,
        norm_mean_a, norm_std_a, norm_mean_b, norm_std_b,
        norm_mean_hue, norm_std_hue, norm_delta_asym, norm_patch_entropy
    ], dtype=np.float32)

    return vec12, {}


def extract_lab_hsv_color_prior(bgr_img: np.ndarray) -> np.ndarray:
    """Mặc định trả về vector 5D sạch cho kiến trúc Dual-Stream Late Fusion."""
    return extract_clean_color_prior_5d(bgr_img)
