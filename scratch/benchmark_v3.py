import sys
import os
import cv2
import math
import numpy as np
import pandas as pd
from pathlib import Path

def segment_fruit_perfect(img_bgr):
    if img_bgr is None or img_bgr.size == 0:
        return None, None

    H, W = img_bgr.shape[:2]
    img_center = np.array([W / 2.0, H / 2.0])
    half_diag = math.sqrt(W**2 + H**2) / 2.0

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    
    # 1. Mask loại bỏ góc dưới phải (vùng cố định đặt thanh thước đo / Color card)
    card_mask = np.ones((H, W), dtype=np.uint8) * 255
    card_mask[int(0.62 * H):, int(0.62 * W):] = 0

    valid_pixels = gray[card_mask == 255]
    otsu_val, _ = cv2.threshold(valid_pixels, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    thresh_val = max(20, min(int(otsu_val * 0.75), 42))
    _, binary = cv2.threshold(gray, thresh_val, 255, cv2.THRESH_BINARY)
    binary[card_mask == 0] = 0

    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_open, iterations=2)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_close, iterations=2)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, None

    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    s_channel = hsv[:, :, 1]

    best_score = -1.0
    best_cnt = None
    best_area = 0

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 5000 or area > 0.50 * (W * H):
            continue

        perimeter = cv2.arcLength(cnt, True)
        if perimeter == 0: continue
        circularity = 4 * math.pi * area / (perimeter ** 2)

        x, y, w, h = cv2.boundingRect(cnt)
        aspect = w / h if h > 0 else 0
        if not (0.45 <= aspect <= 2.2):
            continue

        M = cv2.moments(cnt)
        if M["m00"] == 0: continue
        cx = M["m10"] / M["m00"]
        cy = M["m01"] / M["m00"]

        mask_tmp = np.zeros((H, W), dtype=np.uint8)
        cv2.drawContours(mask_tmp, [cnt], -1, 255, thickness=cv2.FILLED)
        mean_sat = cv2.mean(s_channel, mask=mask_tmp)[0]
        if mean_sat < 15.0: continue

        dist = np.linalg.norm(np.array([cx, cy]) - img_center)
        centrality = max(0.0, 1.0 - (dist / half_diag))
        score = math.sqrt(area) * (centrality ** 2) * max(0.2, circularity)

        if score > best_score:
            best_score = score
            best_cnt = cnt
            best_area = area

    if best_cnt is None:
        return None, None

    fruit_mask = np.zeros((H, W), dtype=np.uint8)
    cv2.drawContours(fruit_mask, [best_cnt], -1, 255, thickness=cv2.FILLED)

    M = cv2.moments(best_cnt)
    cx = M["m10"] / M["m00"] if M["m00"] != 0 else W / 2.0
    cy = M["m01"] / M["m00"] if M["m00"] != 0 else H / 2.0
    x, y, w, h = cv2.boundingRect(best_cnt)

    return fruit_mask, {"centroid_x": cx, "centroid_y": cy, "fruit_area_px": best_area}

def calculate_plant_physiology_ripeness_v3(img_bgr, fruit_mask):
    fruit_bool = (fruit_mask == 255)
    tot_px = int(np.sum(fruit_bool))
    if tot_px == 0: return 0.0, {}

    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    
    h_ch = hsv[:, :, 0]
    s_ch = hsv[:, :, 1]
    v_ch = hsv[:, :, 2]
    
    l_ch, a_ch, b_ch = cv2.split(lab)
    a_star = a_ch.astype(np.float32) - 128.0
    b_star = b_ch.astype(np.float32) - 128.0
    l_star = l_ch.astype(np.float32)

    glare_bool = fruit_bool & (v_ch >= 235) & (s_ch <= 35)
    valid_bool = fruit_bool & (~glare_bool)
    if np.sum(valid_bool) == 0: valid_bool = fruit_bool

    h_v = h_ch[valid_bool].astype(np.float32)
    a_v = a_star[valid_bool]
    b_v = b_star[valid_bool]
    l_v = l_star[valid_bool]
    s_v = s_ch[valid_bool].astype(np.float32)

    # 1. Hàm định lượng sinh học từng pixel
    # Sắc tố Anthocyanin vs Carotenoid vs Chlorophyll
    # Sử dụng CIELAB a* (Red-Green balance) kết hợp Chroma và Lightness
    p_rip = np.zeros_like(a_v, dtype=np.float32)

    # Pha 1: Diệp lục xanh thuần (a* < -6.0, H in [32, 90]) -> 0%
    m_green = (a_v < -6.0) & (h_v >= 32) & (h_v <= 90)
    p_rip[m_green] = 0.0

    # Pha 2: Chuyển tiếp vàng / Ửng vàng (a* in [-6.0, 0.0]) -> 5% - 20%
    m_yellow = (a_v >= -6.0) & (a_v < 0.0)
    p_rip[m_yellow] = 0.05 + (a_v[m_yellow] + 6.0) * (0.15 / 6.0)

    # Pha 3: Tím đỏ nhẹ (a* in [0.0, 10.0]) -> 20% - 45%
    m_early_p = (a_v >= 0.0) & (a_v < 10.0)
    p_rip[m_early_p] = 0.20 + (a_v[m_early_p]) * (0.25 / 10.0)

    # Pha 4: Tím đỏ rõ rệt (a* in [10.0, 20.0]) -> 45% - 70%
    m_mid_p = (a_v >= 10.0) & (a_v < 20.0)
    p_rip[m_mid_p] = 0.45 + (a_v[m_mid_p] - 10.0) * (0.25 / 10.0)

    # Pha 5: Tím đỏ đậm / Đỏ tím (a* in [20.0, 28.0]) -> 70% - 88%
    m_high_p = (a_v >= 20.0) & (a_v < 28.0)
    p_rip[m_high_p] = 0.70 + (a_v[m_high_p] - 20.0) * (0.18 / 8.0)

    # Pha 6: Tím sẫm toàn phần (a* >= 28.0) -> 88% - 100%
    m_deep_p = (a_v >= 28.0)
    p_rip[m_deep_p] = np.clip(0.88 + (a_v[m_deep_p] - 28.0) * 0.015, 0.88, 1.00)

    # Các pixel đốm sần / nám không thuộc nhóm trên
    m_un = (~m_green) & (~m_yellow) & (~m_early_p) & (~m_mid_p) & (~m_high_p) & (~m_deep_p)
    if np.any(m_un):
        p_rip[m_un] = np.clip((a_v[m_un] + 10.0) / 38.0, 0.0, 1.0)

    r_cont = float(np.clip(float(np.mean(p_rip)) * 100.0, 0.0, 100.0))
    return r_cont

def benchmark_all_folders():
    base = Path('d:/NCKH/Ảnh Chanh Dây')
    folders = ['0-10', '10-20', '20-30', '30-40', '40-50', '50-60', '60-70', '70-80', '80-90', '90-100']
    
    summary = []
    for f_name in folders:
        folder_p = base / f_name
        if not folder_p.exists(): continue
        jpgs = list(folder_p.glob('*.JPG')) + list(folder_p.glob('*.jpg'))
        r_scores = []
        for p in jpgs[:15]:
            img = cv2.imdecode(np.frombuffer(p.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
            if img is None: continue
            f_mask, info = segment_fruit_perfect(img)
            if f_mask is None: continue
            r_val = calculate_plant_physiology_ripeness_v3(img, f_mask)
            r_scores.append(r_val)
        
        if r_scores:
            summary.append({
                "True_Folder": f_name,
                "Tested_Imgs": len(r_scores),
                "Mean_Ripeness_%": round(np.mean(r_scores), 2),
                "Min_%": round(np.min(r_scores), 2),
                "Max_%": round(np.max(r_scores), 2),
                "Std_%": round(np.std(r_scores), 2),
            })
    
    df_sum = pd.DataFrame(summary)
    print("\n================ BẢNG KIỂM TRA MÔ HÌNH QUANG HỌC V3.0 TRÊN TOÀN BỘ 10 FOLDER ================")
    print(df_sum.to_string(index=False))

if __name__ == "__main__":
    benchmark_all_folders()
