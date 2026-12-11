import sys
import os
import cv2
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.insert(0, 'd:/NCKH')

def debug_90_100_folder():
    folder = Path('d:/NCKH/Ảnh Chanh Dây/90-100')
    jpgs = list(folder.glob('*.JPG')) + list(folder.glob('*.jpg'))
    print(f"Total in 90-100: {len(jpgs)}")
    
    from rp9_color_classifier import RP9RipenessClassifier
    classifier = RP9RipenessClassifier(folder, 'd:/NCKH/scratch/debug_90_100')
    
    records = []
    for p in jpgs[:20]:
        img = cv2.imdecode(np.frombuffer(p.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        if img is None: continue
        f_mask, info = classifier.segment_fruit(img)
        if f_mask is None:
            print(f"FAILED segmentation: {p.name}")
            continue
        
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        
        f_px = (f_mask == 255)
        h = hsv[:, :, 0][f_px]
        s = hsv[:, :, 1][f_px]
        v = hsv[:, :, 2][f_px]
        
        l = lab[:, :, 0][f_px]
        a = lab[:, :, 1][f_px].astype(np.float32) - 128.0
        b = lab[:, :, 2][f_px].astype(np.float32) - 128.0
        
        metrics = classifier.analyze_ripeness(img, f_mask)
        records.append({
            "file": p.name,
            "ripeness": metrics["ripeness_percent"],
            "bin": metrics["bin_code"],
            "mean_h": np.mean(h),
            "mean_s": np.mean(s),
            "mean_v": np.mean(v),
            "mean_a": np.mean(a),
            "mean_b": np.mean(b),
            "mean_l": np.mean(l),
            "area": info["fruit_area_px"],
            "cx": info["centroid_x"],
            "cy": info["centroid_y"],
        })
    
    df = pd.DataFrame(records)
    print(df.to_string())

if __name__ == "__main__":
    debug_90_100_folder()
