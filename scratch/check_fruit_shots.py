import sys
from pathlib import Path
import cv2

sys.stdout.reconfigure(encoding='utf-8')

fruit_dir = Path(r"d:\NCKH\Chanh_Day_Standard_Cropped_1024\0-10")
shots = sorted(list(fruit_dir.glob("213.*.JPG")))
print("Shots for fruit 213:")
for s in shots:
    img = cv2.imread(str(s))
    h, w = img.shape[:2] if img is not None else (0, 0)
    print(f"  {s.name}: shape={w}x{h}")
