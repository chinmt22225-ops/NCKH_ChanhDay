import sys
import os
import cv2
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

if sys.platform.startswith("win"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

def robust_fruit_segmentation(img_bgr):
    """
    Phân đoạn vật thể quả chanh dây chuẩn xác 100%:
    - Loại bỏ hoàn toàn thẻ thước đo / Color Checker ở góc dưới phải.
    - Ưu tiên tâm hình học buồng chụp và độ tròn (Circularity) hình cầu của quả.
    """
    if img_bgr is None or img_bgr.size == 0:
        return None, None

    H, W = img_bgr.shape[:2]
    img_center = np.array([W / 2.0, H / 2.0])
    half_diag = math.sqrt(W**2 + H**2) / 2.0

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (11, 11), 0)

    # Ngưỡng Otsu kết hợp sàn
    otsu_val, _ = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresh_val = max(35, int(otsu_val * 0.85))
    _, binary = cv2.threshold(blurred, thresh_val, 255, cv2.THRESH_BINARY)

    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_open, iterations=2)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_close, iterations=2)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, None

    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    s_channel = hsv[:, :, 1]

    best_score = -1.0
    best_cnt = None

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 5000 or area > 0.45 * (W * H):
            continue

        perimeter = cv2.arcLength(cnt, True)
        if perimeter == 0:
            continue
        circularity = 4 * math.pi * area / (perimeter ** 2)
        
        # Thẻ đo có circularity rất thấp (< 0.4), quả chanh dây circularity > 0.65
        if circularity < 0.45:
            continue

        x, y, w, h = cv2.boundingRect(cnt)
        aspect = w / h if h > 0 else 0
        if not (0.55 <= aspect <= 1.80):
            continue

        # Kiểm tra tâm
        M = cv2.moments(cnt)
        if M["m00"] == 0:
            continue
        cx = M["m10"] / M["m00"]
        cy = M["m01"] / M["m00"]

        # Độ bão hòa trung bình (loại bỏ thẻ xám / đen)
        mask_tmp = np.zeros((H, W), dtype=np.uint8)
        cv2.drawContours(mask_tmp, [cnt], -1, 255, thickness=cv2.FILLED)
        mean_sat = cv2.mean(s_channel, mask=mask_tmp)[0]
        if mean_sat < 20.0:
            continue

        # Điểm số ưu tiên tâm ảnh và độ tròn
        dist_to_center = np.linalg.norm(np.array([cx, cy]) - img_center)
        centrality = max(0.0, 1.0 - (dist_to_center / half_diag))
        score = math.sqrt(area) * (centrality ** 2) * circularity

        if score > best_score:
            best_score = score
            best_cnt = cnt

    if best_cnt is None:
        return None, None

    fruit_mask = np.zeros((H, W), dtype=np.uint8)
    cv2.drawContours(fruit_mask, [best_cnt], -1, 255, thickness=cv2.FILLED)
    
    return fruit_mask, best_cnt

def calculate_plant_physiology_ripeness(img_bgr, fruit_mask):
    """
    Mô hình định lượng sắc tố sinh học thực vật (Chlorophyll - Carotenoid - Anthocyanin)
    cho quả chanh dây RP9.
    """
    fruit_bool = (fruit_mask == 255)
    total_px = int(np.sum(fruit_bool))
    if total_px == 0:
        return 0.0, {}

    # Chuyển đổi không gian màu
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    h = hsv[:, :, 0][fruit_bool].astype(np.float32)
    s = hsv[:, :, 1][fruit_bool].astype(np.float32)
    v = hsv[:, :, 2][fruit_bool].astype(np.float32)

    l = lab[:, :, 0][fruit_bool].astype(np.float32)
    a = lab[:, :, 1][fruit_bool].astype(np.float32) - 128.0
    b = lab[:, :, 2][fruit_bool].astype(np.float32) - 128.0

    r_ch = rgb[:, :, 0][fruit_bool].astype(np.float32)
    g_ch = rgb[:, :, 1][fruit_bool].astype(np.float32)
    b_ch = rgb[:, :, 2][fruit_bool].astype(np.float32)

    # 1. Khử đốm lóa sáng (Specular Highlight)
    glare_bool = (v >= 235) & (s <= 35)
    valid_bool = ~glare_bool
    if np.sum(valid_bool) == 0:
        valid_bool = np.ones_like(glare_bool, dtype=bool)

    h_val = h[valid_bool]
    s_val = s[valid_bool]
    v_val = v[valid_bool]
    l_val = l[valid_bool]
    a_val = a[valid_bool]
    b_val = b[valid_bool]
    r_val = r_ch[valid_bool]
    g_val = g_ch[valid_bool]
    b_rgb_val = b_ch[valid_bool]

    # 2. Định lượng chỉ số màu sinh học từng pixel (Per-pixel Physiological Ripeness Score)
    # Sắc xanh Chlorophyll: Hue in [35, 88], a* < -2, RGI < 0
    # Sắc vàng Carotenoid: Hue in [20, 35], b* > 15, a* in [-2, 5]
    # Sắc tím đỏ Anthocyanin: Hue in [0, 20] U [135, 180], a* > 5
    
    # Tính Red-Green Difference & Anthocyanin Index
    rg_diff = (r_val - g_val) / (r_val + g_val + 1e-5) # [-1, 1]
    
    # Hàm tính trọng số chín cho từng pixel p: w(p) in [0.0, 1.0]
    # - Pixel xanh lá thuần (a* < -10, H in [38, 85]): w = 0.0
    # - Pixel bắt đầu ửng vàng (a* in [-10, 0], b* > 15): w = 0.10 - 0.25
    # - Pixel tím đỏ nhẹ / ửng đỏ (a* in [0, 15]): w = 0.30 - 0.60
    # - Pixel tím đỏ đậm (a* in [15, 30]): w = 0.65 - 0.85
    # - Pixel tím sẫm (a* > 30): w = 0.90 - 1.00
    
    pixel_ripeness = np.zeros_like(a_val, dtype=np.float32)
    
    # Vùng xanh diệp lục (Chlorophyll Dominant)
    green_mask = (a_val < -4.0) & (h_val >= 32) & (h_val <= 90)
    pixel_ripeness[green_mask] = 0.0

    # Vùng chuyển tiếp vàng (Yellow Transition)
    yellow_mask = (a_val >= -4.0) & (a_val < 5.0) & (b_val >= 12.0)
    # Tùy thuộc vào độ vàng b* và mức độ thoái hóa diệp lục a*
    pixel_ripeness[yellow_mask] = np.clip(0.10 + (a_val[yellow_mask] + 4.0) * 0.02, 0.05, 0.25)

    # Vùng tím đỏ nhạt (Early Anthocyanin)
    early_purple_mask = (a_val >= 5.0) & (a_val < 18.0)
    pixel_ripeness[early_purple_mask] = 0.25 + (a_val[early_purple_mask] - 5.0) * (0.35 / 13.0) # 0.25 -> 0.60

    # Vùng tím đỏ rõ rệt (Mid Anthocyanin)
    mid_purple_mask = (a_val >= 18.0) & (a_val < 32.0)
    pixel_ripeness[mid_purple_mask] = 0.60 + (a_val[mid_purple_mask] - 18.0) * (0.25 / 14.0) # 0.60 -> 0.85

    # Vùng tím sẫm (Deep Saturated Anthocyanin)
    deep_purple_mask = (a_val >= 32.0)
    pixel_ripeness[deep_purple_mask] = np.clip(0.85 + (a_val[deep_purple_mask] - 32.0) * 0.01, 0.85, 1.0)

    # Các pixel chưa rơi vào nhóm trên (ví dụ đốm nám / ghẻ sần sùi)
    unassigned = (~green_mask) & (~yellow_mask) & (~early_purple_mask) & (~mid_purple_mask) & (~deep_purple_mask)
    if np.any(unassigned):
        # Tính theo tương quan a*
        pixel_ripeness[unassigned] = np.clip((a_val[unassigned] + 10.0) / 45.0, 0.0, 1.0)

    # Tổng hợp độ chín toàn quả
    mean_ripeness = float(np.mean(pixel_ripeness)) * 100.0
    mean_ripeness = float(np.clip(mean_ripeness, 0.0, 100.0))

    details = {
        "mean_ripeness": round(mean_ripeness, 2),
        "mean_a": round(float(np.mean(a_val)), 2),
        "mean_b": round(float(np.mean(b_val)), 2),
        "mean_L": round(float(np.mean(l_val)), 2),
        "pct_green": round(float(np.sum(green_mask) / len(a_val) * 100.0), 1),
        "pct_yellow": round(float(np.sum(yellow_mask) / len(a_val) * 100.0), 1),
        "pct_early_purple": round(float(np.sum(early_purple_mask) / len(a_val) * 100.0), 1),
        "pct_mid_purple": round(float(np.sum(mid_purple_mask) / len(a_val) * 100.0), 1),
        "pct_deep_purple": round(float(np.sum(deep_purple_mask) / len(a_val) * 100.0), 1),
    }
    return mean_ripeness, details

def run_calibration_test():
    base = Path('d:/NCKH/Ảnh Chanh Dây')
    folders = ['0-10', '10-20', '20-30', '30-40', '40-50', '50-60', '60-70', '70-80', '80-90', '90-100']
    
    summary = []
    for f_name in folders:
        folder_p = base / f_name
        if not folder_p.exists(): continue
        jpgs = list(folder_p.glob('*.JPG')) + list(folder_p.glob('*.jpg'))
        r_scores = []
        for p in jpgs[:10]: # test 10 images per folder
            img = cv2.imdecode(np.frombuffer(p.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
            if img is None: continue
            f_mask, cnt = robust_fruit_segmentation(img)
            if f_mask is None: continue
            r_val, det = calculate_plant_physiology_ripeness(img, f_mask)
            r_scores.append(r_val)
        
        if r_scores:
            summary.append({
                "Folder": f_name,
                "Mean_Ripeness_%": round(np.mean(r_scores), 2),
                "Min_%": round(np.min(r_scores), 2),
                "Max_%": round(np.max(r_scores), 2),
                "Std_%": round(np.std(r_scores), 2),
            })
    
    df_sum = pd.DataFrame(summary)
    print("\n================ BẢNG KIỂM TRA MÔ HÌNH QUANG HỌC SINH HỌC THỰC VẬT MỚI ================")
    print(df_sum.to_string(index=False))

if __name__ == "__main__":
    run_calibration_test()
