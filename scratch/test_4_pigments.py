import sys
import os
import cv2
import math
import numpy as np
import pandas as pd
from pathlib import Path

if sys.platform.startswith("win"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

def segment_fruit_robust(img_bgr):
    """Tách quả chanh dây khỏi buồng chụp, loại trừ 100% thẻ đo góc dưới phải."""
    if img_bgr is None or img_bgr.size == 0:
        return None, None

    H, W = img_bgr.shape[:2]
    img_center = np.array([W / 2.0, H / 2.0])
    half_diag = math.sqrt(W**2 + H**2) / 2.0

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    
    # Che vùng thẻ thước đo góc dưới phải (x > 0.62W, y > 0.62H)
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

def extract_4_pigment_components(img_bgr, fruit_mask):
    """
    Phân rã bề mặt vỏ quả thành đúng 4 thành phần màu sinh học theo bảng chuyên gia:
    1. Màu xanh (Chlorophyll): Xanh lá
    2. Vàng / Cam (Carotenoids / Flavonoids): Ánh vàng, cam chuyển tiếp
    3. Đỏ (Red Anthocyanin): Đỏ tươi, đỏ gạch, đỏ carmine
    4. Đỏ tím / Tím sẫm (Deep Anthocyanin / Purple): Tím đỏ, tím thẫm
    """
    fruit_bool = (fruit_mask == 255)
    tot_px = int(np.sum(fruit_bool))
    if tot_px == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0, {}

    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)

    h_ch = hsv[:, :, 0]
    s_ch = hsv[:, :, 1]
    v_ch = hsv[:, :, 2]

    l_ch, a_ch, b_ch = cv2.split(lab)
    a_star = a_ch.astype(np.float32) - 128.0
    b_star = b_ch.astype(np.float32) - 128.0
    l_star = l_ch.astype(np.float32)

    # Khử đốm lóa sáng
    glare_bool = fruit_bool & (v_ch >= 235) & (s_ch <= 35)
    valid_bool = fruit_bool & (~glare_bool)
    if np.sum(valid_bool) == 0: valid_bool = fruit_bool

    eff_px = int(np.sum(valid_bool))

    h_v = h_ch[valid_bool].astype(np.float32)
    s_v = s_ch[valid_bool].astype(np.float32)
    v_v = v_ch[valid_bool].astype(np.float32)
    a_v = a_star[valid_bool]
    b_v = b_star[valid_bool]
    l_v = l_star[valid_bool]

    # ─────────────────────────────────────────────────────────────
    # Định nghĩa 4 mặt nạ màu sinh thái quang học
    # ─────────────────────────────────────────────────────────────
    
    # 1. MÀU XANH (Chlorophyll Dominant): a* < -3.5 hoặc Hue in [35, 90]
    mask_green = (a_v < -3.5) | ((h_v >= 35) & (h_v <= 90) & (a_v < 1.0))
    
    # 2. ĐỎ TÍM / TÍM SẪM (Deep Purple / Red-Purple Anthocyanin):
    # a* cao (>= 22.0) kết hợp L* thấp hoặc Hue trong dải tím đỏ [135, 175] U [0, 10]
    mask_purple = (~mask_green) & (
        (a_v >= 26.0) | 
        ((a_v >= 20.0) & (b_v < 18.0)) |
        ((a_v >= 18.0) & ((h_v <= 8) | (h_v >= 140)) & (b_v < 22.0))
    )

    # 3. MÀU ĐỎ (Red / Orange-Red Anthocyanin):
    # Sắc đỏ rõ nét, a* in [8.0, 26.0], Hue in [0, 20] U [170, 180]
    mask_red = (~mask_green) & (~mask_purple) & (
        (a_v >= 8.0) | 
        ((a_v >= 3.0) & ((h_v <= 18) | (h_v >= 170)) & (s_v >= 50))
    )

    # 4. VÀNG / CAM (Carotenoid / Yellow-Orange Transition):
    # Phần còn lại chuyển tiếp, b* > 8, a* in [-3.5, 8.0], Hue in [18, 35]
    mask_yellow = (~mask_green) & (~mask_purple) & (~mask_red)

    # Tính tỷ lệ % diện tích từng thành phần
    pct_green = float(np.sum(mask_green)) / eff_px * 100.0
    pct_yellow = float(np.sum(mask_yellow)) / eff_px * 100.0
    pct_red = float(np.sum(mask_red)) / eff_px * 100.0
    pct_purple = float(np.sum(mask_purple)) / eff_px * 100.0

    # ─────────────────────────────────────────────────────────────
    # Công thức Độ chín tổng thể chuẩn hóa theo Bảng Sinh Học:
    # R = 0.0 * Green + 0.20 * Yellow + 0.70 * Red + 1.00 * Purple
    # ─────────────────────────────────────────────────────────────
    r_continuous = (0.0 * pct_green) + (0.20 * pct_yellow) + (0.70 * pct_red) + (1.00 * pct_purple)
    r_continuous = float(np.clip(r_continuous, 0.0, 100.0))

    # Tạo visualization 4 màu:
    # Xanh -> Green (0, 180, 0)
    # Vàng/Cam -> Yellow (0, 215, 235)
    # Đỏ -> Red (0, 50, 230)
    # Đỏ tím / Tím -> Purple (160, 32, 180)
    seg_vis = np.zeros((img_bgr.shape[0], img_bgr.shape[1], 3), dtype=np.uint8)
    fg, fy, fr, fp = np.zeros_like(fruit_bool), np.zeros_like(fruit_bool), np.zeros_like(fruit_bool), np.zeros_like(fruit_bool)
    fg[valid_bool] = mask_green
    fy[valid_bool] = mask_yellow
    fr[valid_bool] = mask_red
    fp[valid_bool] = mask_purple

    seg_vis[fg] = [0, 180, 0]
    seg_vis[fy] = [0, 215, 235]
    seg_vis[fr] = [0, 50, 230]
    seg_vis[fp] = [160, 32, 180]

    return r_continuous, pct_green, pct_yellow, pct_red, pct_purple, seg_vis

def test_4_components_on_folders():
    base = Path('d:/NCKH/Ảnh Chanh Dây')
    folders = ['0-10', '10-20', '20-30', '30-40', '40-50', '50-60', '60-70', '70-80', '80-90', '90-100']
    
    rows = []
    for f_name in folders:
        f_p = base / f_name
        if not f_p.exists(): continue
        jpgs = list(f_p.glob('*.JPG')) + list(f_p.glob('*.jpg'))
        
        r_list, g_list, y_list, red_list, p_list = [], [], [], [], []
        for p in jpgs[:15]:
            img = cv2.imdecode(np.frombuffer(p.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
            if img is None: continue
            f_mask, info = segment_fruit_robust(img)
            if f_mask is None: continue
            r_c, g_p, y_p, red_p, pur_p, _ = extract_4_pigment_components(img, f_mask)
            r_list.append(r_c)
            g_list.append(g_p)
            y_list.append(y_p)
            red_list.append(red_p)
            p_list.append(pur_p)
            
        if r_list:
            rows.append({
                "Độ chín Folder": f_name,
                "Màu Xanh (%)": f"{np.mean(g_list):.1f}%",
                "Vàng/Cam (%)": f"{np.mean(y_list):.1f}%",
                "Màu Đỏ (%)": f"{np.mean(red_list):.1f}%",
                "Đỏ Tím/Tím (%)": f"{np.mean(p_list):.1f}%",
                "Độ Chín Tổng R (%)": f"{np.mean(r_list):.1f}%"
            })
            
    df = pd.DataFrame(rows)
    print("\n================ ĐỐI CHIẾU 4 THÀNH PHẦN MÀU SINH HỌC VỚI BẢNG CHUYÊN GIA ================")
    print(df.to_string(index=False))

if __name__ == "__main__":
    test_4_components_on_folders()
