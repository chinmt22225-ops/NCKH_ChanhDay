import sys
import os
import cv2
import math
import numpy as np
import pandas as pd
from pathlib import Path

# Thang tham chiếu chuẩn từ bảng chuyên gia (Reference Ground Truth Profile)
EXPERT_REFERENCE_PROFILE = {
    1:  {"name": "0-10%",   "g": 95.0, "y": 5.0,  "r": 0.0,  "p": 0.0,  "desc": "Xanh đậm/gần như hoàn toàn xanh"},
    2:  {"name": "10-20%",  "g": 80.0, "y": 17.5, "r": 2.5,  "p": 0.0,  "desc": "Xanh vẫn áp đảo, bắt đầu vàng hóa"},
    3:  {"name": "20-30%",  "g": 60.0, "y": 30.0, "r": 8.0,  "p": 2.0,  "desc": "Xanh + vàng, bắt đầu xuất hiện đỏ"},
    4:  {"name": "30-40%",  "g": 42.5, "y": 27.5, "r": 22.5, "p": 7.5,  "desc": "Xanh giảm, đỏ/cam bắt đầu rõ"},
    5:  {"name": "40-50%",  "g": 27.5, "y": 22.5, "r": 32.5, "p": 17.5, "desc": "Đỏ bắt đầu trở thành màu nổi bật"},
    6:  {"name": "50-60%",  "g": 17.5, "y": 17.5, "r": 37.5, "p": 27.5, "desc": "Đỏ chiếm ưu thế, tím bắt đầu tăng"},
    7:  {"name": "60-70%",  "g": 10.0, "y": 12.5, "r": 37.5, "p": 40.0, "desc": "Đỏ/tím chiếm phần lớn"},
    8:  {"name": "70-80%",  "g": 5.0,  "y": 10.0, "r": 32.5, "p": 52.5, "desc": "Tím/đỏ gần như toàn bộ"},
    9:  {"name": "80-90%",  "g": 2.5,  "y": 10.0, "r": 27.5, "p": 60.0, "desc": "Tím/đỏ rất rõ, xanh gần như biến mất"},
    10: {"name": "90-100%", "g": 1.0,  "y": 5.0,  "r": 20.0, "p": 74.0, "desc": "Tím/đỏ sẫm gần như toàn bộ bề mặt"},
}

def classify_4_pigments_fuzzy(g_pct, y_pct, r_pct, p_pct):
    """
    Quy đổi 4 thành phần màu sắc sang Cấp độ chín 1-10 (0-10% -> 90-100%)
    bằng hàm Khoảng cách Mahalanobis/Euclidean có trọng số đến Profile Bảng Chuyên Gia.
    """
    best_bin = 1
    min_dist = float('inf')
    
    # Tính độ chín liên tục nội suy
    # R_cont tính theo mức độ tích tụ sắc tố đỏ + đỏ tím (Anthocyanin) và thoái biến xanh
    # Độ chín tương đối = 100 - Xanh + (0.3*Vàng + 0.8*Đỏ + 1.0*Tím)
    non_green_ratio = 100.0 - g_pct
    pigment_accumulation = (0.25 * y_pct) + (0.75 * r_pct) + (1.00 * p_pct)
    
    # Kết hợp độ chín liên tục
    r_continuous = 0.5 * non_green_ratio + 0.5 * pigment_accumulation
    r_continuous = float(np.clip(r_continuous, 0.0, 100.0))
    
    # Matching Profile
    for b_idx, prof in EXPERT_REFERENCE_PROFILE.items():
        # Trọng số: Xanh (1.2), Tím (1.2), Đỏ (1.0), Vàng (0.8)
        dist = (
            1.2 * abs(g_pct - prof["g"]) +
            0.8 * abs(y_pct - prof["y"]) +
            1.0 * abs(r_pct - prof["r"]) +
            1.2 * abs(p_pct - prof["p"])
        )
        if dist < min_dist:
            min_dist = dist
            best_bin = b_idx
            
    return r_continuous, best_bin

print("Module fuzzy matching ready.")
