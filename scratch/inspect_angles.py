import cv2
import numpy as np
from pathlib import Path

# Let's inspect fruit 121 and 213 in Chanh_Day_Standard_Cropped_1024
for fid in ['121', '213']:
    files = sorted(list(Path("Chanh_Day_Standard_Cropped_1024").glob(f"**/{fid}.*.JPG")))
    print(f"\nFruit {fid}: {len(files)} files")
    for f in files:
        img = cv2.imread(str(f))
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 30, 255, cv2.THRESH_BINARY)
        cnts, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            cnt = max(cnts, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(cnt)
            print(f"  {f.name}: bounding_box w={w}, h={h}, aspect_ratio={w/h:.3f}, area={cv2.contourArea(cnt)}")
