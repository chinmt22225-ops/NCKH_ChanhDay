import os
import sys
from pathlib import Path
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')

# Check crop folder and raw folder
crop_dir = Path("Chanh_Day_Standard_Cropped_1024")
raw_dir = Path("Ảnh Chanh Dây")

print(f"crop_dir exists: {crop_dir.exists()}")
print(f"raw_dir exists: {raw_dir.exists()}")

if crop_dir.exists():
    crop_imgs = list(crop_dir.rglob("*.JPG")) + list(crop_dir.rglob("*.jpg"))
    print(f"Total cropped images: {len(crop_imgs)}")

if raw_dir.exists():
    raw_imgs = list(raw_dir.rglob("*.JPG")) + list(raw_dir.rglob("*.jpg"))
    print(f"Total raw images: {len(raw_imgs)}")

# Read CSV
df_106 = pd.read_csv('scratch/morphological_correlation_106_fruits.csv')
print(f"Total fruits in CSV: {len(df_106)}")
print(df_106.head(3))
