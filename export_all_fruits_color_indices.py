# -*- coding: utf-8 -*-
"""
====================================================================================================
🍇 TRÍCH XUẤT TOÀN DIỆN CHỈ SỐ MÀU SẮC (TẤT CẢ CÁC QUẢ - 639 ẢNH & 106 CÁ THỂ QUẢ RP9)
====================================================================================================
Nguyên tắc:
1. Tuân thủ 100% trường phái Phân bố xác suất liên tục (Continuous Probability Distribution / LDL).
2. TUYỆT ĐỐI KHÔNG DÙNG NGƯỠNG TĨNH CỨNG (Loại bỏ các lệnh cắt Heaviside a* <= -1.0, a* >= 18.0).
3. Sử dụng Hàm liên thuộc mềm (Soft Sigmoidal/Gaussian Receptive Fields) phỏng sinh học:
   - Chlorophyll diệp lục (P_green)
   - Carotenoid chuyển tiếp (P_yellow)
   - Early Anthocyanin đỏ (P_red)
   - Saturated Deep Anthocyanin tím sẫm (P_purple)
4. Trích xuất trắc quang học CIELAB (L*, a*, b*, Chroma C*, Hue angle), HSV (H, S, V).
5. Đo lường độ loang lổ vi mô qua Phương sai và Entropy thông tin Shannon H(a*).
6. Tính toán Chỉ số màu nông học: Citrus/Fruit Color Index (CCI), NDRGI, Red/Green Ratio.
7. Xây dựng phân bố xác suất màu P_color(k) và đo khoảng cách KL-Divergence với đầu ra mô hình LDL!
8. Xuất đầy đủ bộ file CSV và sổ cái Excel đa trang tính chuyên nghiệp cho TẤT CẢ CÁC QUẢ.
====================================================================================================
"""

import os
import sys
import math
import time
import re
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union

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
from tqdm import tqdm

print("=" * 90)
print("🍇 BẮT ĐẦU TRÍCH XUẤT TOÀN DIỆN CHỈ SỐ MÀU SẮC (639 ẢNH & 106 QUẢ RP9)")
print("=" * 90)

BASE_DIR = Path("d:/NCKH") if Path("d:/NCKH").exists() else Path(".")
DATA_DIR = BASE_DIR / "Chanh_Day_Standard_Cropped_1024"
OUT_DIR = BASE_DIR / "RP9_Ket_Qua_Trich_Xuat_Chi_So_Mau"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Nạp file dự đoán LDL đã có (hoặc fallback)
pred_file_candidates = [
    BASE_DIR / "RP9_Ket_Qua_Moi_Cap_Nhat" / "all_fruits_predictions_both_systems.csv",
    BASE_DIR / "RP9_Ket_Qua_Trich_Xuat_Moi" / "all_fruits_predictions_both_systems.csv",
    OUT_DIR / "RP9_Chi_So_Mau_Va_Du_Doan_Nguong_639_Anh.csv"
]
pred_csv_path = next((p for p in pred_file_candidates if p.exists()), None)
if pred_csv_path is not None:
    df_preds_existing = pd.read_csv(pred_csv_path)
    print(f"✓ Đã nạp bảng dự đoán mô hình LDL: {pred_csv_path.name} ({len(df_preds_existing)} ảnh)")
    pred_dict = {row["filename"]: row.to_dict() for _, row in df_preds_existing.iterrows()}
else:
    pred_dict = {}

CLASS_NAMES_10 = ["0-10%", "10-20%", "20-30%", "30-40%", "40-50%", "50-60%", "60-70%", "70-80%", "80-90%", "90-100%"]
CLASS_NAMES_5 = ["0-20% (Xanh)", "20-40% (Ửng tím)", "40-60% (Nửa chín)", "60-80% (Chín tới)", "80-100% (Chín muồi)"]


# ==============================================================================
# HÀM TRÍCH XUẤT CHỈ SỐ MÀU LIÊN TỤC (KHÔNG NGƯỠNG TĨNH - CONTINUOUS SOFT PROBABILITY)
# ==============================================================================
def extract_soft_probabilistic_color_metrics(img_bgr: np.ndarray, num_classes: int = 10) -> Dict[str, Union[float, str]]:
    """
    Trích xuất toàn diện các chỉ số màu sắc theo nguyên lý Phân bố xác suất liên tục.
    Loại bỏ 100% các điều kiện cắt tĩnh dạng Heaviside (a* <= -1.0, a* >= 18.0).
    """
    if img_bgr is None or img_bgr.size == 0:
        return {}

    H, W = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # 1. Phân đoạn tách vỏ quả thích nghi bằng Otsu
    _, thresh_otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fruit_mask = cv2.morphologyEx(thresh_otsu, cv2.MORPH_CLOSE, kernel)
    fruit_bool = fruit_mask > 0

    total_pixels = int(np.sum(fruit_bool))
    if total_pixels < 50:
        fruit_bool = gray > 10
        total_pixels = int(np.sum(fruit_bool))
        if total_pixels == 0:
            return {}

    # Chuyển đổi các không gian màu chuẩn
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    a_raw = lab[:, :, 1].astype(np.float32)[fruit_bool] - 128.0
    b_raw = lab[:, :, 2].astype(np.float32)[fruit_bool] - 128.0
    l_raw = (lab[:, :, 0].astype(np.float32)[fruit_bool]) * (100.0 / 255.0) # Thang đo CIE L* [0, 100]

    h_raw = hsv[:, :, 0].astype(np.float32)[fruit_bool] # [0, 180]
    s_raw = hsv[:, :, 1].astype(np.float32)[fruit_bool]
    v_raw = hsv[:, :, 2].astype(np.float32)[fruit_bool]

    r_px = rgb[:, :, 0][fruit_bool].astype(np.float32)
    g_px = rgb[:, :, 1][fruit_bool].astype(np.float32)
    b_px = rgb[:, :, 2][fruit_bool].astype(np.float32)

    # 2. Khử đốm lóa gương quang học bằng hàm trọng số mềm Sigmoid (Soft Glare Attenuation)
    # Thay vì loại bỏ hoàn toàn làm mất liên tục, dùng trọng số mềm tin cậy w_valid in [0.05, 1.0]
    w_valid = 1.0 / (1.0 + np.exp(np.clip((v_raw - 230.0) / 4.0, -10.0, 10.0)))
    w_valid = np.where((s_raw < 30.0) & (v_raw > 220.0), 0.05, w_valid)
    sum_w = float(np.sum(w_valid)) + 1e-7

    # 3. HÀM LIÊN THUỘC MỀM CỦA 4 SẮC TỐ SINH HỌC (SOFT MEMBERSHIP KERNELS)
    # (a) Diệp lục tố Chlorophyll: Sigmoid nghịch theo trục a*
    P_chlorophyll = 1.0 / (1.0 + np.exp(np.clip((a_raw - (-2.0)) / 3.5, -15.0, 15.0)))

    # (b) Anthocyanin tím sẫm: Sigmoid thuận theo trục a* kết hợp hệ số tiêu biến carotenoid b*
    P_anthocyanin = 1.0 / (1.0 + np.exp(np.clip(- (a_raw - 16.0) / 4.0, -15.0, 15.0)))
    purple_boost = 1.0 / (1.0 + np.exp(np.clip((b_raw - 22.0) / 5.0, -10.0, 10.0)))
    P_purple_saturated = P_anthocyanin * purple_boost

    # (c) Anthocyanin đỏ khởi phát (Early Red): Phân bố Gauss quanh a* ~ 12
    P_red = np.exp(-((a_raw - 12.0) ** 2) / (2.0 * (5.5 ** 2))) * (1.0 - P_purple_saturated)

    # (d) Carotenoid vàng cam chuyển tiếp: Gauss quanh a* ~ 3 và b* cao
    P_yellow = np.exp(-((a_raw - 3.0) ** 2) / (2.0 * (4.5 ** 2))) * (1.0 / (1.0 + np.exp(- (b_raw - 15.0) / 4.0)))

    # Chuẩn hóa mềm: Tổng xác suất các thành phần tại mỗi pixel = 1.0
    p_sum = P_chlorophyll + P_yellow + P_red + P_purple_saturated + 1e-6
    P_chlorophyll /= p_sum
    P_yellow /= p_sum
    P_red /= p_sum
    P_purple_saturated /= p_sum

    # Tỷ lệ diện tích sắc tố liên tục (Soft Expected Pigment Ratios)
    soft_green_ratio = float(np.sum(P_chlorophyll * w_valid) / sum_w) * 100.0
    soft_yellow_ratio = float(np.sum(P_yellow * w_valid) / sum_w) * 100.0
    soft_red_ratio = float(np.sum(P_red * w_valid) / sum_w) * 100.0
    soft_purple_ratio = float(np.sum(P_purple_saturated * w_valid) / sum_w) * 100.0

    # 4. CÁC MÔ MEN THỐNG KÊ LIÊN TỤC TRẮC QUANG HỌC (FIRST & SECOND MOMENTS)
    mean_a = float(np.sum(a_raw * w_valid) / sum_w)
    var_a = float(np.sum(((a_raw - mean_a) ** 2) * w_valid) / sum_w)
    std_a = math.sqrt(max(0.0, var_a))

    mean_b = float(np.sum(b_raw * w_valid) / sum_w)
    std_b = math.sqrt(max(0.0, float(np.sum(((b_raw - mean_b) ** 2) * w_valid) / sum_w)))

    mean_L = float(np.sum(l_raw * w_valid) / sum_w)
    std_L = math.sqrt(max(0.0, float(np.sum(((l_raw - mean_L) ** 2) * w_valid) / sum_w)))

    # Sắc độ Chroma C* = sqrt(a*^2 + b*^2)
    chroma_vals = np.sqrt(a_raw**2 + b_raw**2)
    mean_chroma = float(np.sum(chroma_vals * w_valid) / sum_w)

    # Góc sắc thái Hue Angle (độ)
    hue_angles = np.arctan2(b_raw, a_raw) * (180.0 / np.pi)
    hue_angles = np.where(hue_angles < 0, hue_angles + 360.0, hue_angles)
    mean_hue_angle = float(np.sum(hue_angles * w_valid) / sum_w)

    # HSV Moments
    mean_hsv_h = float(np.sum(h_raw * w_valid) / sum_w)
    mean_hsv_s = float(np.sum(s_raw * w_valid) / sum_w)
    mean_hsv_v = float(np.sum(v_raw * w_valid) / sum_w)

    # 5. ĐỘ LOANG LỔ & ENTROPY THÔNG TIN SHANNON CỦA MÀU SẮC
    hist_a_density, _ = np.histogram(a_raw, bins=32, range=(-40.0, 60.0), density=True)
    hist_a_prob = hist_a_density / (np.sum(hist_a_density) + 1e-7)
    entropy_a = -float(np.sum(np.where(hist_a_prob > 1e-6, hist_a_prob * np.log(hist_a_prob + 1e-12), 0.0)))

    # 6. CHỈ SỐ MÀU NÔNG HỌC (CITRUS/FRUIT COLOR INDEX - CCI)
    denom = mean_L * mean_b
    cci_continuous = (1000.0 * mean_a) / (denom + 1e-5) if abs(denom) > 1e-4 else 0.0
    cci_continuous = float(np.clip(cci_continuous, -30.0, 80.0))

    # Normalized Difference Red-Green Index (NDRGI)
    ndrgi = float(np.sum(((r_px - g_px) / (r_px + g_px + 1e-5)) * w_valid) / sum_w)
    rg_ratio = float(np.sum(r_px * w_valid) / (np.sum(g_px * w_valid) + 1e-5))

    # 7. ĐỘ CHÍN SẮC TỐ LIÊN TỤC & PHÂN BỐ XÁC SUẤT MÀU SẮC (P_color in R^10)
    r_color_expected = (
        (soft_green_ratio * 0.02) +
        (soft_yellow_ratio * 0.25) +
        (soft_red_ratio * 0.65) +
        (soft_purple_ratio * 0.95)
    )
    r_color_expected = float(np.clip(r_color_expected, 0.0, 100.0))

    step = 100.0 / num_classes
    centers = np.linspace(step / 2.0, 100.0 - step / 2.0, num_classes)
    sigma_color = max(4.0, min(8.0, 4.0 + (entropy_a * 1.2)))
    unnorm_prob = np.exp(-((centers - r_color_expected) ** 2) / (2.0 * (sigma_color ** 2)))
    P_color_dist = unnorm_prob / np.sum(unnorm_prob)

    # Xác định pha sắc tố chủ đạo
    phases = {
        "Chlorophyll (Xanh lá)": soft_green_ratio,
        "Carotenoid (Vàng chuyển tiếp)": soft_yellow_ratio,
        "Early Anthocyanin (Ửng đỏ)": soft_red_ratio,
        "Deep Anthocyanin (Tím sẫm)": soft_purple_ratio
    }
    dominant_phase = max(phases, key=phases.get)

    return {
        # Không gian màu CIELAB chuẩn CIE
        "CIELAB_L*": round(mean_L, 2),
        "CIELAB_a*": round(mean_a, 2),
        "CIELAB_b*": round(mean_b, 2),
        "CIELAB_Std_L*": round(std_L, 2),
        "CIELAB_Std_a*": round(std_a, 2),
        "CIELAB_Std_b*": round(std_b, 2),
        "Chroma_C*": round(mean_chroma, 2),
        "Hue_Angle_deg": round(mean_hue_angle, 2),

        # Không gian màu HSV
        "HSV_Hue": round(mean_hsv_h, 2),
        "HSV_Sat": round(mean_hsv_s, 2),
        "HSV_Val": round(mean_hsv_v, 2),

        # 4 Thành phần sắc tố sinh học liên tục (Soft Membership)
        "Soft_Chlorophyll_Green_%": round(soft_green_ratio, 2),
        "Soft_Carotenoid_Yellow_%": round(soft_yellow_ratio, 2),
        "Soft_Early_Anthocyanin_Red_%": round(soft_red_ratio, 2),
        "Soft_Deep_Anthocyanin_Purple_%": round(soft_purple_ratio, 2),
        "Pha_Sac_To_Chu_Dao": dominant_phase,

        # Độ loang lổ vi mô & Chỉ số nông học
        "Color_Shannon_Entropy_a*": round(entropy_a, 3),
        "Fruit_Color_Index_CCI": round(cci_continuous, 2),
        "NDRGI_Index": round(ndrgi, 4),
        "Red_Green_Ratio": round(rg_ratio, 3),
        "Do_Chin_Mau_Sac_Ky_Vong_%": round(r_color_expected, 2),
        "P_color_distribution": P_color_dist
    }


# ==============================================================================
# QUÉT TOÀN BỘ 639 ẢNH & TÍCH HỢP ĐẦY ĐỦ THÔNG SỐ VÀO DATAFRAME
# ==============================================================================
valid_exts = {".jpg", ".jpeg", ".png", ".bmp"}
all_img_files = sorted([f for f in DATA_DIR.rglob("*") if f.is_file() and f.suffix.lower() in valid_exts and not f.name.startswith(".")])
print(f"🍈 Tìm thấy {len(all_img_files)} ảnh chanh dây trên máy local.")

records_all_images = []
t0 = time.time()

for img_p in tqdm(all_img_files, desc="Đang trích xuất chỉ số màu liên tục"):
    fname = img_p.name
    raw = img_p.read_bytes()
    img_bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img_bgr is None:
        continue

    # Trích xuất màu mềm liên tục
    c_metrics = extract_soft_probabilistic_color_metrics(img_bgr)
    p_color_dist = c_metrics.pop("P_color_distribution", None)

    # Phân giải thông tin ảnh
    folder = img_p.parent.name
    stem_parts = img_p.stem.split(".")
    try:
        fruit_id = int(stem_parts[0])
    except:
        fruit_id = 0
    try:
        angle_id = int(stem_parts[1]) if len(stem_parts) > 1 else 1
    except:
        angle_id = 1

    # Nạp thông tin dự đoán LDL từ mô hình
    if fname in pred_dict:
        m_info = pred_dict[fname]
        pred_r_10 = m_info.get("pred_r_10", m_info.get("Pred_Ripeness_10_%", 0.0))
        pred_c_10 = int(m_info.get("pred_class_10", m_info.get("Pred_Class_10", 0)))
        pred_name_10 = m_info.get("pred_class_name_10", m_info.get("Pred_Class_Name_10", CLASS_NAMES_10[pred_c_10]))
        conf_10 = m_info.get("confidence_10", m_info.get("Confidence_10_%", 0.0))

        pred_r_5 = m_info.get("pred_r_5", m_info.get("Pred_Ripeness_5_%", 0.0))
        pred_c_5 = int(m_info.get("pred_class_5", m_info.get("Pred_Class_5", 0)))
        pred_name_5 = m_info.get("pred_class_name_5", m_info.get("Pred_Class_Name_5", CLASS_NAMES_5[pred_c_5]))
        conf_5 = m_info.get("confidence_5", m_info.get("Confidence_5_%", 0.0))

        true_c_10 = int(m_info.get("true_class_10", m_info.get("True_Class_10", 0)))
        true_c_5 = int(m_info.get("true_class_5", m_info.get("True_Class_5", 0)))
        true_r = float(m_info.get("true_r", m_info.get("True_Ripeness_%", (true_c_10 * 10.0) + 5.0)))

        # Kích thước hình thái học
        cr_width = m_info.get("width_mm", m_info.get("width_CR_mm", 0.0))
        height_val = m_info.get("height_mm", 0.0)
        vol_val = m_info.get("est_volume_ml", 0.0)
        circ_val = m_info.get("circularity", 0.0)
        grade_val = m_info.get("size_grade", "Loại 1 (70-80mm)")

        # Phân bố xác suất mô hình p_hat
        p_model = []
        for k in range(10):
            p_val = m_info.get(f"Prob_10_Bin_{k}_{CLASS_NAMES_10[k]}", 0.0)
            p_model.append(float(p_val))
        p_model = np.array(p_model)
    else:
        pred_r_10, pred_c_10, pred_name_10, conf_10 = 0.0, 0, CLASS_NAMES_10[0], 0.0
        pred_r_5, pred_c_5, pred_name_5, conf_5 = 0.0, 0, CLASS_NAMES_5[0], 0.0
        true_c_10, true_c_5, true_r = 0, 0, 5.0
        cr_width, height_val, vol_val, circ_val, grade_val = 0.0, 0.0, 0.0, 0.0, "N/A"
        p_model = np.zeros(10)

    # Tính khoảng cách KL-Divergence giữa Mô hình LDL và Sắc tố Màu sắc thực tế
    if p_color_dist is not None and np.sum(p_model) > 0.5:
        p_model_norm = p_model / np.sum(p_model)
        # KL Divergence: sum(P * log(P / Q))
        kl_div = float(np.sum(np.where(p_color_dist > 1e-6, p_color_dist * np.log((p_color_dist + 1e-12) / (p_model_norm + 1e-12)), 0.0)))
        kl_div = max(0.0, round(kl_div, 4))
    else:
        kl_div = 0.0

    row = {
        "Filename": fname,
        "Fruit_ID": fruit_id,
        "Angle_ID": angle_id,
        "Folder": folder,

        # Dự đoán Độ chín liên tục Mô hình LDL
        "Pred_Ripeness_10_%": round(pred_r_10, 2),
        "Pred_Class_10": pred_c_10,
        "Pred_Class_Name_10": pred_name_10,
        "Confidence_10_%": round(conf_10, 2),

        "Pred_Ripeness_5_%": round(pred_r_5, 2),
        "Pred_Class_5": pred_c_5,
        "Pred_Class_Name_5": pred_name_5,
        "Confidence_5_%": round(conf_5, 2),

        "True_Ripeness_%": round(true_r, 2),
        "True_Class_10": true_c_10,
        "True_Class_5": true_c_5,
        "Sai_So_Do_Chin_MAE_%": round(abs(pred_r_10 - true_r), 2),
        "Is_Top1_Exact": (pred_c_10 == true_c_10),
        "Is_Off_By_1": (abs(pred_c_10 - true_c_10) <= 1),

        # Khoảng cách phân bố KL giữa Sắc tố vỏ và Mô hình LDL
        "KL_Divergence_Color_vs_Model": kl_div,
    }

    # Bổ sung toàn bộ chỉ số màu sắc liên tục
    row.update(c_metrics)

    # Bổ sung kích thước hình thái học
    row.update({
        "Chieu_Rong_CR_mm": cr_width,
        "Chieu_Cao_Height_mm": height_val,
        "The_Tich_Volume_mL": vol_val,
        "Do_Tron_Circularity": circ_val,
        "Phan_Hang_Kich_Thuoc": grade_val
    })

    records_all_images.append(row)

elapsed = time.time() - t0
print(f"✓ Đã trích xuất xong toàn bộ 639 ảnh trong {elapsed:.1f}s ({elapsed/len(records_all_images)*1000:.1f} ms/ảnh)!")

df_all_images = pd.DataFrame(records_all_images)


# ==============================================================================
# TỔNG HỢP CẤP ĐỘ CÁ THỂ QUẢ (N = 106 QUẢ, 6 GÓC CHỤP)
# ==============================================================================
print("\n📊 Đang tổng hợp dữ liệu cấp độ quả (106 quả chanh dây RP9)...")

fruit_rows = []
for fid, g in df_all_images.groupby("Fruit_ID", sort=True):
    rep_count = len(g)
    r10_mean = g["Pred_Ripeness_10_%"].mean()
    r10_std = g["Pred_Ripeness_10_%"].std() if rep_count > 1 else 0.0

    vote_c10 = int(stats.mode(g["Pred_Class_10"], keepdims=False)[0])
    vote_c5 = int(stats.mode(g["Pred_Class_5"], keepdims=False)[0])
    true_c10 = int(stats.mode(g["True_Class_10"], keepdims=False)[0])

    f_dict = {
        "Fruit_ID": fid,
        "So_Goc_Chup": rep_count,
        "Do_Chin_TB_10_Nguong_%": round(r10_mean, 2),
        "Do_Lech_Chuan_Sigma_%": round(r10_std, 2), # Thước đo bất biến góc chụp
        "Do_Chin_Min_%": round(g["Pred_Ripeness_10_%"].min(), 2),
        "Do_Chin_Max_%": round(g["Pred_Ripeness_10_%"].max(), 2),
        "Phan_Lop_Vote_10": vote_c10,
        "Phan_Lop_Name_10": CLASS_NAMES_10[vote_c10],
        "Phan_Lop_Vote_5": vote_c5,
        "Phan_Lop_Name_5": CLASS_NAMES_5[vote_c5],
        "True_Class_10": true_c10,
        "Is_Fruit_Top1_Exact": (vote_c10 == true_c10),

        # Trung bình các chỉ số màu CIELAB
        "CIELAB_L*_mean": round(g["CIELAB_L*"].mean(), 2),
        "CIELAB_a*_mean": round(g["CIELAB_a*"].mean(), 2),
        "CIELAB_b*_mean": round(g["CIELAB_b*"].mean(), 2),
        "Chroma_C*_mean": round(g["Chroma_C*"].mean(), 2),
        "Hue_Angle_deg_mean": round(g["Hue_Angle_deg"].mean(), 2),

        # Trung bình 4 thành phần sắc tố liên tục (Soft)
        "Soft_Green_%_mean": round(g["Soft_Chlorophyll_Green_%"].mean(), 2),
        "Soft_Yellow_%_mean": round(g["Soft_Carotenoid_Yellow_%"].mean(), 2),
        "Soft_Red_%_mean": round(g["Soft_Early_Anthocyanin_Red_%"].mean(), 2),
        "Soft_Purple_%_mean": round(g["Soft_Deep_Anthocyanin_Purple_%"].mean(), 2),
        "Pha_Sac_To_Chu_Dao": g["Pha_Sac_To_Chu_Dao"].mode()[0],

        # Chỉ số nông học & Entropy
        "Fruit_Color_Index_CCI_mean": round(g["Fruit_Color_Index_CCI"].mean(), 2),
        "Color_Shannon_Entropy_mean": round(g["Color_Shannon_Entropy_a*"].mean(), 3),
        "NDRGI_Index_mean": round(g["NDRGI_Index"].mean(), 4),
        "Do_Chin_Mau_Sac_Ky_Vong_mean_%": round(g["Do_Chin_Mau_Sac_Ky_Vong_%"].mean(), 2),
        "KL_Divergence_Color_vs_Model_mean": round(g["KL_Divergence_Color_vs_Model"].mean(), 4),

        # Kích thước hình thái học trung bình
        "Chieu_Rong_CR_mm_mean": round(g["Chieu_Rong_CR_mm"].mean(), 2),
        "Chieu_Cao_Height_mm_mean": round(g["Chieu_Cao_Height_mm"].mean(), 2),
        "The_Tich_Volume_mL_mean": round(g["The_Tich_Volume_mL"].mean(), 2),
        "Do_Tron_Circularity_mean": round(g["Do_Tron_Circularity"].mean(), 3),
        "Phan_Hang_Kich_Thuoc": g["Phan_Hang_Kich_Thuoc"].mode()[0]
    }
    fruit_rows.append(f_dict)

df_all_fruits = pd.DataFrame(fruit_rows)
print(f"✓ Đã tổng hợp thành công {len(df_all_fruits)} cá thể quả.")


# ==============================================================================
# BẢNG THỐNG KÊ CHỈ SỐ MÀU THEO 10 NGƯỠNG & 5 NGƯỠNG
# ==============================================================================
df_all_images["Class_10_Cat"] = pd.Categorical(df_all_images["Pred_Class_Name_10"], categories=CLASS_NAMES_10, ordered=True)
df_stats_10 = df_all_images.groupby("Class_10_Cat", observed=False).agg(
    So_Anh=("Filename", "count"),
    Do_Chin_LDL_TB_Pct=("Pred_Ripeness_10_%", "mean"),
    CIELAB_a_star_mean=("CIELAB_a*", "mean"),
    CIELAB_b_star_mean=("CIELAB_b*", "mean"),
    CIELAB_L_star_mean=("CIELAB_L*", "mean"),
    Chroma_C_star_mean=("Chroma_C*", "mean"),
    Color_Index_CCI_mean=("Fruit_Color_Index_CCI", "mean"),
    Soft_Green_Pct=("Soft_Chlorophyll_Green_%", "mean"),
    Soft_Yellow_Pct=("Soft_Carotenoid_Yellow_%", "mean"),
    Soft_Red_Pct=("Soft_Early_Anthocyanin_Red_%", "mean"),
    Soft_Purple_Pct=("Soft_Deep_Anthocyanin_Purple_%", "mean"),
    Color_Entropy_mean=("Color_Shannon_Entropy_a*", "mean"),
    Do_Chin_Mau_Ky_Vong_Pct=("Do_Chin_Mau_Sac_Ky_Vong_%", "mean"),
    KL_Divergence_mean=("KL_Divergence_Color_vs_Model", "mean"),
).reset_index().round(2)

df_all_images["Class_5_Cat"] = pd.Categorical(df_all_images["Pred_Class_Name_5"], categories=CLASS_NAMES_5, ordered=True)
df_stats_5 = df_all_images.groupby("Class_5_Cat", observed=False).agg(
    So_Anh=("Filename", "count"),
    Do_Chin_LDL_TB_Pct=("Pred_Ripeness_5_%", "mean"),
    CIELAB_a_star_mean=("CIELAB_a*", "mean"),
    CIELAB_b_star_mean=("CIELAB_b*", "mean"),
    CIELAB_L_star_mean=("CIELAB_L*", "mean"),
    Chroma_C_star_mean=("Chroma_C*", "mean"),
    Color_Index_CCI_mean=("Fruit_Color_Index_CCI", "mean"),
    Soft_Green_Pct=("Soft_Chlorophyll_Green_%", "mean"),
    Soft_Yellow_Pct=("Soft_Carotenoid_Yellow_%", "mean"),
    Soft_Red_Pct=("Soft_Early_Anthocyanin_Red_%", "mean"),
    Soft_Purple_Pct=("Soft_Deep_Anthocyanin_Purple_%", "mean"),
    Color_Entropy_mean=("Color_Shannon_Entropy_a*", "mean"),
    Do_Chin_Mau_Ky_Vong_Pct=("Do_Chin_Mau_Sac_Ky_Vong_%", "mean"),
).reset_index().round(2)


# ==============================================================================
# ĐỐI CHUẨN TƯƠNG QUAN PEARSON & SPEARMAN VỚI ĐỘ CHÍN LDL
# ==============================================================================
corr_features = [
    ("CIELAB_a*", "Sắc độ a* (CIELAB)"),
    ("Fruit_Color_Index_CCI", "Chỉ số Màu Vỏ Trái CCI"),
    ("Soft_Deep_Anthocyanin_Purple_%", "Sắc tố Tím sẫm P_purple (%)"),
    ("Soft_Chlorophyll_Green_%", "Sắc tố Diệp lục P_green (%)"),
    ("Do_Chin_Mau_Sac_Ky_Vong_%", "Độ chín Sắc tố Kỳ vọng (%)"),
    ("Soft_Carotenoid_Yellow_%", "Sắc tố Vàng P_yellow (%)"),
    ("Soft_Early_Anthocyanin_Red_%", "Sắc tố Đỏ P_red (%)"),
    ("Chroma_C*", "Sắc độ Bão hòa Chroma C*"),
    ("CIELAB_b*", "Sắc độ b* (CIELAB)"),
    ("CIELAB_L*", "Độ sáng L* (CIELAB)"),
    ("Color_Shannon_Entropy_a*", "Entropy Sắc thái Màu H(a*)"),
    ("Chieu_Rong_CR_mm", "Chiều rộng CR (mm)"),
    ("Chieu_Cao_Height_mm", "Chiều cao Height (mm)"),
    ("The_Tich_Volume_mL", "Thể tích Volume (mL)")
]

r_pred_vals = df_all_images["Pred_Ripeness_10_%"].values
corr_table_rows = []
for col_key, disp_name in corr_features:
    col_vals = df_all_images[col_key].values
    r_pears, p_pears = stats.pearsonr(r_pred_vals, col_vals)
    r_spear, p_spear = stats.spearmanr(r_pred_vals, col_vals)
    corr_table_rows.append({
        "Chỉ số Màu / Hình thái": disp_name,
        "Hệ số Pearson r": round(r_pears, 4),
        "Hệ số Xác định R²": round(r_pears**2, 4),
        "p-value Pearson": f"{p_pears:.2e}" if p_pears < 0.0001 else f"{p_pears:.4f}",
        "Hệ số Spearman ρ": round(r_spear, 4),
        "Mức độ Tương quan": "Rất chặt chẽ (|r| >= 0.85)" if abs(r_pears) >= 0.85 else ("Chặt chẽ (0.65 - 0.85)" if abs(r_pears) >= 0.65 else ("Trung bình" if abs(r_pears) >= 0.4 else "Yếu/Độc lập"))
    })
df_corr_benchmark = pd.DataFrame(corr_table_rows)


# ==============================================================================
# XUẤT CÁC TỆP CSV VÀ SỔ CÁI EXCEL HOÀN CHỈNH
# ==============================================================================
print("\n💾 Đang xuất các tệp CSV và Sổ cái Excel đa trang tính...")

def safe_save_csv(df: pd.DataFrame, target_path: Path):
    try:
        df.to_csv(target_path, index=False, encoding="utf-8-sig")
        print(f"✓ Đã lưu CSV: {target_path.name}")
    except PermissionError:
        fallback_path = target_path.with_name(target_path.stem + "_Lien_Tuc.csv")
        df.to_csv(fallback_path, index=False, encoding="utf-8-sig")
        print(f"⚠️ {target_path.name} đang mở trong ứng dụng khác -> Đã lưu sang: {fallback_path.name}")

csv_639_path = OUT_DIR / "RP9_Chi_So_Mau_Toan_Bo_639_Anh.csv"
safe_save_csv(df_all_images, csv_639_path)

csv_106_path = OUT_DIR / "RP9_Tong_Hop_Chi_So_Mau_106_Qua.csv"
safe_save_csv(df_all_fruits, csv_106_path)

csv_stats10_path = OUT_DIR / "RP9_Thong_Ke_10_Nguong_Lien_Tuc.csv"
safe_save_csv(df_stats_10, csv_stats10_path)

csv_stats5_path = OUT_DIR / "RP9_Thong_Ke_5_Nguong_Lien_Tuc.csv"
safe_save_csv(df_stats_5, csv_stats5_path)

csv_corr_path = OUT_DIR / "RP9_Bang_Doi_Chuan_Tuong_Quan_Do_Chin_vs_Chi_So_Mau.csv"
safe_save_csv(df_corr_benchmark, csv_corr_path)

# Sổ cái Excel đa trang tính chuyên nghiệp
excel_master_path = OUT_DIR / "RP9_So_Cai_Chi_So_Mau_Toan_Dien_106_Qua.xlsx"
try:
    with pd.ExcelWriter(excel_master_path, engine="openpyxl") as writer:
        df_all_images.to_excel(writer, sheet_name="1. Chi Tiết 639 Ảnh", index=False)
        df_all_fruits.to_excel(writer, sheet_name="2. Tổng Hợp 106 Quả", index=False)
        df_stats_10.to_excel(writer, sheet_name="3. Thống Kê 10 Ngưỡng", index=False)
        df_stats_5.to_excel(writer, sheet_name="4. Thống Kê 5 Ngưỡng", index=False)
        df_corr_benchmark.to_excel(writer, sheet_name="5. Đối Chuẩn Tương Quan", index=False)
    print(f"✓ Đã lưu sổ cái Excel đa trang tính: {excel_master_path.name} ({excel_master_path.stat().st_size / 1024:.1f} KB)")
except PermissionError:
    excel_fallback = OUT_DIR / "RP9_So_Cai_Chi_So_Mau_Toan_Dien_106_Qua_v2.xlsx"
    with pd.ExcelWriter(excel_fallback, engine="openpyxl") as writer:
        df_all_images.to_excel(writer, sheet_name="1. Chi Tiết 639 Ảnh", index=False)
        df_all_fruits.to_excel(writer, sheet_name="2. Tổng Hợp 106 Quả", index=False)
        df_stats_10.to_excel(writer, sheet_name="3. Thống Kê 10 Ngưỡng", index=False)
        df_stats_5.to_excel(writer, sheet_name="4. Thống Kê 5 Ngưỡng", index=False)
        df_corr_benchmark.to_excel(writer, sheet_name="5. Đối Chuẩn Tương Quan", index=False)
    print(f"⚠️ Đã lưu sang sổ cái Excel: {excel_fallback.name} ({excel_fallback.stat().st_size / 1024:.1f} KB)")

print("\n" + "=" * 90)
print("🎉 HOÀN TẤT XUẤT TOÀN BỘ FILE EXCEL & CSV CHỈ SỐ MÀU CHO TẤT CẢ CÁC QUẢ!")
print("=" * 90)
print(f"🍈 Tổng số ảnh xuất chi tiết       : {len(df_all_images)} ảnh")
print(f"🍈 Tổng số quả độc lập             : {len(df_all_fruits)} quả")
print(f"📁 Thư mục lưu trữ                 : {OUT_DIR}")
print(f"   ├── 📑 {excel_master_path.name} (Excel 5 Sheets)")
print(f"   ├── 📄 {csv_639_path.name}")
print(f"   ├── 📄 {csv_106_path.name}")
print(f"   ├── 📄 {csv_stats10_path.name}")
print(f"   ├── 📄 {csv_stats5_path.name}")
print(f"   └── 📄 {csv_corr_path.name}")
print("=" * 90)
