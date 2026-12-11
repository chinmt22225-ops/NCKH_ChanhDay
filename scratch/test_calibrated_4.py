import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from test_4_pigments import segment_fruit_robust

def test_calibrated_4_pigments():
    base = Path('d:/NCKH/Ảnh Chanh Dây')
    folders = ['0-10', '10-20', '20-30', '30-40', '40-50', '50-60', '60-70', '70-80', '80-90', '90-100']
    
    rows = []
    for f_name in folders:
        f_p = base / f_name
        if not f_p.exists(): continue
        jpgs = list(f_p.glob('*.JPG')) + list(f_p.glob('*.jpg'))
        
        g_list, y_list, r_list, p_list, rip_list = [], [], [], [], []
        for p in jpgs[:20]:
            img = cv2.imdecode(np.frombuffer(p.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
            if img is None: continue
            f_mask, info = segment_fruit_robust(img)
            if f_mask is None: continue
            
            fruit_bool = (f_mask == 255)
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            
            h = hsv[:, :, 0][fruit_bool].astype(np.float32)
            s = hsv[:, :, 1][fruit_bool].astype(np.float32)
            v = hsv[:, :, 2][fruit_bool].astype(np.float32)
            
            a = lab[:, :, 1][fruit_bool].astype(np.float32) - 128.0
            b = lab[:, :, 2][fruit_bool].astype(np.float32) - 128.0
            l = lab[:, :, 0][fruit_bool].astype(np.float32)
            
            glare = (v >= 235) & (s <= 35)
            valid = ~glare
            if np.sum(valid) == 0: valid = np.ones_like(h, dtype=bool)
            
            hv = h[valid]
            sv = s[valid]
            vv = v[valid]
            av = a[valid]
            bv = b[valid]
            lv = l[valid]
            eff_px = float(np.sum(valid))
            
            # 1. MÀU XANH (Chlorophyll):
            # Vỏ xanh có Hue >= 23 và a* <= 2.0 (hoặc a* <= -2.0)
            m_green = (av <= -1.0) | ((hv >= 23.0) & (av <= 3.0))
            
            # 2. ĐỎ TÍM / TÍM SẪM (Deep Purple Anthocyanin):
            # Vỏ tím có anthocyanin bão hòa cao, b* giảm mạnh (< 22.0) hoặc Hue tím (< 8 hoặc >= 140)
            m_purple = (~m_green) & (
                ((bv < 22.0) & (av >= 16.0)) |
                ((av >= 18.0) & ((hv < 8.0) | (hv >= 140.0))) |
                (av >= 30.0)
            )
            
            # 3. MÀU ĐỎ (Red / Orange-Red):
            # Vỏ đỏ có a* cao (>= 10.0) nhưng b* vẫn còn cao (>= 22.0 do còn sắc tố carotenoid) và Hue [8, 20]
            m_red = (~m_green) & (~m_purple) & (
                (av >= 8.0) |
                ((hv < 18.0) & (av >= 3.0))
            )
            
            # 4. VÀNG / CAM (Carotenoid):
            # Vùng chuyển tiếp còn lại
            m_yellow = (~m_green) & (~m_purple) & (~m_red)
            
            pct_g = float(np.sum(m_green)) / eff_px * 100.0
            pct_y = float(np.sum(m_yellow)) / eff_px * 100.0
            pct_r = float(np.sum(m_red)) / eff_px * 100.0
            pct_p = float(np.sum(m_purple)) / eff_px * 100.0
            
            # Tính độ chín tổng hợp
            # Green (0%) + Yellow (15%) + Red (60%) + Purple (100%)
            r_val = (0.0 * pct_g) + (0.18 * pct_y) + (0.65 * pct_r) + (1.00 * pct_p)
            
            g_list.append(pct_g)
            y_list.append(pct_y)
            r_list.append(pct_r)
            p_list.append(pct_p)
            rip_list.append(r_val)
            
        rows.append({
            "Folder": f_name,
            "Màu Xanh (%)": f"{np.mean(g_list):.1f}%",
            "Vàng/Cam (%)": f"{np.mean(y_list):.1f}%",
            "Màu Đỏ (%)": f"{np.mean(r_list):.1f}%",
            "Đỏ Tím/Tím (%)": f"{np.mean(p_list):.1f}%",
            "Độ Chín R (%)": f"{np.mean(rip_list):.1f}%"
        })
        
    df = pd.DataFrame(rows)
    print("\n================ KẾT QUẢ ĐO ĐẠC 4 THÀNH PHẦN MÀU SINH HỌC CHUẨN XÁC ================")
    print(df.to_string(index=False))

if __name__ == "__main__":
    test_calibrated_4_pigments()
