import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from test_4_pigments import segment_fruit_robust

def test_rigorous_quantiles():
    base = Path('d:/NCKH/Ảnh Chanh Dây')
    folders = ['0-10', '10-20', '20-30', '30-40', '40-50', '50-60', '60-70', '70-80', '80-90', '90-100']
    
    # 4-color decomposition based on actual camera spectrometry:
    # 1. GREEN: Hue >= 22 and a* <= 2.0 (Chlorophyll)
    # 2. YELLOW: Hue in [14, 22] or (a* in [-1.0, 10.0] and b* >= 18.0 and Hue >= 13) (Carotenoid)
    # 3. RED: Hue in [7, 14] or (a* in [10.0, 28.0] and b* >= 22.0) (Red Anthocyanin)
    # 4. PURPLE: Hue < 7 or Hue >= 140 or (a* >= 22.0 and b* < 22.0) or a* >= 32.0 (Deep Purple Anthocyanin)
    
    rows = []
    for f_idx, f_name in enumerate(folders, 1):
        f_p = base / f_name
        if not f_p.exists(): continue
        jpgs = list(f_p.glob('*.JPG')) + list(f_p.glob('*.jpg'))
        
        g_all, y_all, r_all, p_all, rip_all = [], [], [], [], []
        for p in jpgs[:20]:
            img = cv2.imdecode(np.frombuffer(p.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
            if img is None: continue
            f_mask, _ = segment_fruit_robust(img)
            if f_mask is None: continue
            
            f_px = (f_mask == 255)
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            
            h = hsv[:, :, 0][f_px].astype(np.float32)
            s = hsv[:, :, 1][f_px].astype(np.float32)
            v = hsv[:, :, 2][f_px].astype(np.float32)
            
            a = lab[:, :, 1][f_px].astype(np.float32) - 128.0
            b = lab[:, :, 2][f_px].astype(np.float32) - 128.0
            
            glare = (v >= 235) & (s <= 35)
            valid = ~glare
            if np.sum(valid) == 0: valid = np.ones_like(h, dtype=bool)
            
            hv, av, bv = h[valid], a[valid], b[valid]
            tot = float(len(hv))
            
            m_green = (av <= -1.0) | ((hv >= 21.0) & (av <= 3.0))
            m_purple = (~m_green) & (
                ((bv < 22.0) & (av >= 20.0)) |
                ((av >= 18.0) & ((hv < 7.0) | (hv >= 140.0))) |
                (av >= 31.0)
            )
            m_red = (~m_green) & (~m_purple) & (
                (av >= 8.0) |
                ((hv < 16.0) & (av >= 3.0))
            )
            m_yellow = (~m_green) & (~m_purple) & (~m_red)
            
            pct_g = np.sum(m_green) / tot * 100.0
            pct_y = np.sum(m_yellow) / tot * 100.0
            pct_r = np.sum(m_red) / tot * 100.0
            pct_p = np.sum(m_purple) / tot * 100.0
            
            # Continuous Ripeness based on anthocyanin accumulation index:
            # 0% ripeness: Green=100%
            # 50% ripeness: Yellow + Red ~ 70%, Purple ~ 15%
            # 100% ripeness: Purple=75%+, Red=20%
            # Formula:
            rip = (0.0 * pct_g) + (0.15 * pct_y) + (0.58 * pct_r) + (1.00 * pct_p)
            
            g_all.append(pct_g)
            y_all.append(pct_y)
            r_all.append(pct_r)
            p_all.append(pct_p)
            rip_all.append(rip)
            
        rows.append({
            "Folder": f_name,
            "Target": f_idx,
            "Mean_Green_%": f"{np.mean(g_all):.1f}%",
            "Mean_Yellow_%": f"{np.mean(y_all):.1f}%",
            "Mean_Red_%": f"{np.mean(r_all):.1f}%",
            "Mean_Purple_%": f"{np.mean(p_all):.1f}%",
            "Mean_Ripeness_R_%": f"{np.mean(rip_all):.1f}%"
        })
        
    df = pd.DataFrame(rows)
    print("\n================ PHÂN TÍCH QUANG HỌC 4 MÀU VÀ ĐỘ CHÍN LIÊN TỤC ================")
    print(df.to_string(index=False))

if __name__ == "__main__":
    test_rigorous_quantiles()
