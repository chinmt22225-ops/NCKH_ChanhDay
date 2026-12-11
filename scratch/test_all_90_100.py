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
    # Thẻ đo luôn nằm ở x > 0.62*W và y > 0.62*H
    card_mask = np.ones((H, W), dtype=np.uint8) * 255
    card_mask[int(0.62 * H):, int(0.62 * W):] = 0

    valid_pixels = gray[card_mask == 255]
    otsu_val, _ = cv2.threshold(valid_pixels, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Đối với quả chín tím sẫm (rất tối), ngưỡng sàn cần linh hoạt: max(22, min(int(otsu*0.75), 45))
    thresh_val = max(22, min(int(otsu_val * 0.75), 42))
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

def calculate_ripeness_v2(img_bgr, fruit_mask):
    fruit_bool = (fruit_mask == 255)
    tot_px = int(np.sum(fruit_bool))
    if tot_px == 0: return 0.0, {}

    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    
    h_ch = hsv[:, :, 0]
    s_ch = hsv[:, :, 1]
    v_ch = hsv[:, :, 2]
    
    _, a_ch, b_ch = cv2.split(lab)
    a_star = a_ch.astype(np.float32) - 128.0
    b_star = b_ch.astype(np.float32) - 128.0

    glare_bool = fruit_bool & (v_ch >= 235) & (s_ch <= 35)
    valid_bool = fruit_bool & (~glare_bool)
    if np.sum(valid_bool) == 0: valid_bool = fruit_bool

    h_v = h_ch[valid_bool].astype(np.float32)
    a_v = a_star[valid_bool]
    b_v = b_star[valid_bool]

    p_rip = np.zeros_like(a_v, dtype=np.float32)
    m_green = (a_v < -4.0) & (h_v >= 32) & (h_v <= 90)
    p_rip[m_green] = 0.0

    m_yellow = (a_v >= -4.0) & (a_v < 5.0) & (b_v >= 12.0)
    p_rip[m_yellow] = np.clip(0.10 + (a_v[m_yellow] + 4.0) * 0.02, 0.05, 0.25)

    m_early_p = (a_v >= 5.0) & (a_v < 18.0)
    p_rip[m_early_p] = 0.25 + (a_v[m_early_p] - 5.0) * (0.35 / 13.0)

    m_mid_p = (a_v >= 18.0) & (a_v < 32.0)
    p_rip[m_mid_p] = 0.60 + (a_v[m_mid_p] - 18.0) * (0.25 / 14.0)

    m_deep_p = (a_v >= 32.0)
    p_rip[m_deep_p] = np.clip(0.85 + (a_v[m_deep_p] - 32.0) * 0.01, 0.85, 1.00)

    m_un = (~m_green) & (~m_yellow) & (~m_early_p) & (~m_mid_p) & (~m_deep_p)
    if np.any(m_un):
        p_rip[m_un] = np.clip((a_v[m_un] + 10.0) / 45.0, 0.0, 1.0)

    r_cont = float(np.clip(float(np.mean(p_rip)) * 100.0, 0.0, 100.0))
    return r_cont, float(np.mean(a_v)), float(np.mean(b_v))

def test_all_90_100():
    folder = Path('d:/NCKH/Ảnh Chanh Dây/90-100')
    jpgs = list(folder.glob('*.JPG')) + list(folder.glob('*.jpg'))
    scores = []
    for p in jpgs[:20]:
        img = cv2.imdecode(np.frombuffer(p.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        if img is None: continue
        f_mask, info = segment_fruit_perfect(img)
        if f_mask is None:
            print(f"FAIL: {p.name}")
            continue
        r_val, a_m, b_m = calculate_ripeness_v2(img, f_mask)
        scores.append(r_val)
        print(f"  {p.name}: R={r_val:.2f}%, Area={info['fruit_area_px']}, cx={info['centroid_x']:.1f}, cy={info['centroid_y']:.1f}, a*={a_m:.1f}, b*={b_m:.1f}")

    print(f"\nMean ripeness for 90-100: {np.mean(scores):.2f}%")

if __name__ == "__main__":
    test_all_90_100()
