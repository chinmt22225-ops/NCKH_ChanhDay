import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from test_4_pigments import segment_fruit_robust

def inspect_pixel_distributions():
    base = Path('d:/NCKH/Ảnh Chanh Dây')
    folders = ['0-10', '20-30', '40-50', '60-70', '80-90', '90-100']
    
    for f_name in folders:
        f_p = base / f_name
        if not f_p.exists(): continue
        jpgs = list(f_p.glob('*.JPG')) + list(f_p.glob('*.jpg'))
        if not jpgs: continue
        
        # sample 5 images from folder
        a_all, b_all, h_all = [], [], []
        for p in jpgs[:5]:
            img = cv2.imdecode(np.frombuffer(p.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
            if img is None: continue
            f_mask, _ = segment_fruit_robust(img)
            if f_mask is None: continue
            
            f_px = (f_mask == 255)
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            
            h = hsv[:, :, 0][f_px]
            a = lab[:, :, 1][f_px].astype(np.float32) - 128.0
            b = lab[:, :, 2][f_px].astype(np.float32) - 128.0
            
            a_all.extend(a[::50])
            b_all.extend(b[::50])
            h_all.extend(h[::50])
            
        a_arr = np.array(a_all)
        b_arr = np.array(b_all)
        h_arr = np.array(h_all)
        
        print(f"\n=== FOLDER {f_name} (Total sampled pixels: {len(a_arr)}) ===")
        print(f"a* percentiles: 10%={np.percentile(a_arr, 10):.1f}, 25%={np.percentile(a_arr, 25):.1f}, 50%={np.percentile(a_arr, 50):.1f}, 75%={np.percentile(a_arr, 75):.1f}, 90%={np.percentile(a_arr, 90):.1f}")
        print(f"b* percentiles: 10%={np.percentile(b_arr, 10):.1f}, 25%={np.percentile(b_arr, 25):.1f}, 50%={np.percentile(b_arr, 50):.1f}, 75%={np.percentile(b_arr, 75):.1f}, 90%={np.percentile(b_arr, 90):.1f}")
        print(f"Hue percentiles: 10%={np.percentile(h_arr, 10):.1f}, 25%={np.percentile(h_arr, 25):.1f}, 50%={np.percentile(h_arr, 50):.1f}, 75%={np.percentile(h_arr, 75):.1f}, 90%={np.percentile(h_arr, 90):.1f}")

if __name__ == "__main__":
    inspect_pixel_distributions()
