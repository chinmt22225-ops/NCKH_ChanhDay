import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def inspect_fruit_images():
    base = Path('d:/NCKH/Ảnh Chanh Dây')
    sample_files = [
        base / '0-10' / 'IMG_3471.JPG',
        base / '30-40' / 'IMG_3003.JPG',
        base / '50-60' / 'IMG_2960.JPG',
        base / '70-80' / 'IMG_2906.JPG',
        base / '90-100' / 'IMG_2768.JPG',
        base / 'Đo lần 2' / 'IMG_3558.JPG',
        base / 'Đo lần 2' / 'IMG_3559.JPG',
    ]
    
    for p in sample_files:
        if not p.exists():
            continue
        img = cv2.imdecode(np.frombuffer(p.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        H, W = img.shape[:2]
        
        # Save a small thumbnail for inspection
        thumb = cv2.resize(img, (600, 400))
        out_p = Path('d:/NCKH/scratch') / f'thumb_{p.parent.name}_{p.name}'
        cv2.imwrite(str(out_p), thumb)
        print(f"Saved thumbnail for {p.parent.name}/{p.name}: {W}x{H} -> {out_p}")

if __name__ == "__main__":
    inspect_fruit_images()
