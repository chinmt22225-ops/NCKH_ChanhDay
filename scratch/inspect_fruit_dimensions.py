import sys
from pathlib import Path
import cv2
import numpy as np

sys.stdout.reconfigure(encoding='utf-8')

crop_dir = Path("Chanh_Day_Standard_Cropped_1024")
# pick 5 fruits from different folders
fruit_dirs = list(crop_dir.iterdir())

for bdir in fruit_dirs[:5]:
    files = sorted(list(bdir.glob("*.JPG")))
    if not files: continue
    # get first fruit
    fid = files[0].name.split('.')[0]
    fruit_files = [f for f in files if f.name.startswith(f"{fid}.")]
    print(f"\nFruit {fid} in {bdir.name}: {len(fruit_files)} shots")
    for f in fruit_files:
        img = cv2.imread(str(f))
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 30, 255, cv2.THRESH_BINARY)
        cnts, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            c = max(cnts, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(c)
            # fit ellipse
            if len(c) >= 5:
                (ecx, ecy), (d1, d2), angle = cv2.fitEllipse(c)
                major = max(d1, d2)
                minor = min(d1, d2)
            else:
                major, minor = max(w, h), min(w, h)
            print(f"  {f.name}: bbox=(w={w}, h={h}), major={major:.1f}, minor={minor:.1f}, area={cv2.contourArea(c):.0f}")
