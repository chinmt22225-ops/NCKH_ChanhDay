import sys
import os
import cv2
import numpy as np
from pathlib import Path

if sys.platform.startswith("win"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

def analyze_sample_images():
    base = Path('d:/NCKH/Ảnh Chanh Dây')
    folders = sorted([f for f in base.iterdir() if f.is_dir()])
    print("Found folders:", len(folders))
    
    for folder in folders:
        jpgs = list(folder.glob('*.JPG')) + list(folder.glob('*.jpg'))
        print(f"\n================ Folder: {folder.name} (Total: {len(jpgs)} imgs) ================")
        if not jpgs:
            continue
        # Take 3 samples from this folder
        sample_imgs = jpgs[:3]
        for img_p in sample_imgs:
            # Read image safely
            img_bytes = img_p.read_bytes()
            img_arr = np.frombuffer(img_bytes, dtype=np.uint8)
            img = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)
            if img is None:
                print(f"Failed to read {img_p.name}")
                continue
            
            H, W = img.shape[:2]
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            blurred = cv2.GaussianBlur(gray, (9, 9), 0)
            otsu_val, _ = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            floor_val = max(28, int(otsu_val * 0.80))
            _, binary = cv2.threshold(blurred, floor_val, 255, cv2.THRESH_BINARY)
            
            k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
            binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k_open, iterations=2)
            binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k_close, iterations=2)
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if not contours:
                print(f"{img_p.name}: No contours found!")
                continue
            
            best_cnt = max(contours, key=cv2.contourArea)
            fruit_mask = np.zeros((H, W), dtype=np.uint8)
            cv2.drawContours(fruit_mask, [best_cnt], -1, 255, thickness=cv2.FILLED)
            
            fruit_px = (fruit_mask == 255)
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            
            h = hsv[:, :, 0][fruit_px]
            s = hsv[:, :, 1][fruit_px]
            v = hsv[:, :, 2][fruit_px]
            
            l = lab[:, :, 0][fruit_px]
            a = lab[:, :, 1][fruit_px].astype(np.float32) - 128.0
            b = lab[:, :, 2][fruit_px].astype(np.float32) - 128.0
            
            print(f"File: {img_p.name} | Resolution: {W}x{H} | Fruit Area: {np.sum(fruit_px)} px")
            print(f"  HSV Mean: H={np.mean(h):.1f} (std={np.std(h):.1f}), S={np.mean(s):.1f}, V={np.mean(v):.1f}")
            print(f"  LAB Mean: L={np.mean(l):.1f}, a*={np.mean(a):.1f} (std={np.std(a):.1f}), b*={np.mean(b):.1f} (std={np.std(b):.1f})")
            print(f"  Hue Quantiles [10%, 25%, 50%, 75%, 90%]: {np.quantile(h, [0.1, 0.25, 0.5, 0.75, 0.9])}")
            print(f"  a* Quantiles  [10%, 25%, 50%, 75%, 90%]: {np.quantile(a, [0.1, 0.25, 0.5, 0.75, 0.9])}")
            print(f"  b* Quantiles  [10%, 25%, 50%, 75%, 90%]: {np.quantile(b, [0.1, 0.25, 0.5, 0.75, 0.9])}")

if __name__ == "__main__":
    analyze_sample_images()
