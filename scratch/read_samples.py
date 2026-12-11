import sys
from pathlib import Path
import cv2
import numpy as np

sys.stdout.reconfigure(encoding='utf-8')

for name in ['sample_Đo_1_IMG_2198.JPG', 'sample_Đo_2_IMG_3720.JPG', 'sample_Đo_3_IMG_3878.JPG', 'sample_Đo_4_IMG_4614.JPG']:
    p = Path(r'd:\NCKH') / name
    if p.exists():
        raw = p.read_bytes()
        im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        print(name, im.shape if im is not None else 'None')
