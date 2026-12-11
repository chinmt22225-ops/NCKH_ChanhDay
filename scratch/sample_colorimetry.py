import sys
import os
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from test_4_pigments import segment_fruit_robust

def sample_peel_colorimetry():
    base = Path('d:/NCKH/Ảnh Chanh Dây')
    folders = ['0-10', '10-20', '20-30', '40-50', '60-70', '90-100']
    
    for f_name in folders:
        f_p = base / f_name
        if not f_p.exists(): continue
        jpgs = list(f_p.glob('*.JPG')) + list(f_p.glob('*.jpg'))
        if not jpgs: continue
        
        img = cv2.imdecode(np.frombuffer(jpgs[0].read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        f_mask, _ = segment_fruit_robust(img)
        if f_mask is None: continue
        
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        
        f_px = (f_mask == 255)
        h = hsv[:, :, 0][f_px]
        s = hsv[:, :, 1][f_px]
        v = hsv[:, :, 2][f_px]
        
        l = lab[:, :, 0][f_px]
        a = lab[:, :, 1][f_px].astype(np.float32) - 128.0
        b = lab[:, :, 2][f_px].astype(np.float32) - 128.0
        
        print(f"\n--- FOLDER {f_name} ({jpgs[0].name}) ---")
        print(f"Hue:  mean={np.mean(h):.1f}, min={np.min(h)}, max={np.max(h)}, median={np.median(h):.1f}")
        print(f"Sat:  mean={np.mean(s):.1f}, min={np.min(s)}, max={np.max(s)}, median={np.median(s):.1f}")
        print(f"Val:  mean={np.mean(v):.1f}, min={np.min(v)}, max={np.max(v)}, median={np.median(v):.1f}")
        print(f"a*:   mean={np.mean(a):.1f}, min={np.min(a):.1f}, max={np.max(a):.1f}, median={np.median(a):.1f}")
        print(f"b*:   mean={np.mean(b):.1f}, min={np.min(b):.1f}, max={np.max(b):.1f}, median={np.median(b):.1f}")
        print(f"L*:   mean={np.mean(l):.1f}, min={np.min(l):.1f}, max={np.max(l):.1f}, median={np.median(l):.1f}")

if __name__ == "__main__":
    sample_peel_colorimetry()
