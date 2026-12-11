import pandas as pd
from pathlib import Path
from collections import Counter
import sys

sys.stdout.reconfigure(encoding='utf-8')

p_crop = Path("Chanh_Day_Standard_Cropped_1024")
BINS = ["0-10", "10-20", "20-30", "30-40", "40-50", "50-60", "60-70", "70-80", "80-90", "90-100"]

df_106 = pd.read_csv("scratch/morphological_correlation_106_fruits.csv")

print(f"{'Bin':<10} | {'Số Quả':<8} | {'Tổng Ảnh':<10} | {'Train (80%)':<12} | {'Val (20%)':<10}")
print("-" * 60)

total_fruits = 0
total_images = 0
total_train = 0
total_val = 0

for b in BINS:
    # fruits in CSV
    n_fruits = len(df_106[df_106["Group"].str.strip() == b])
    # images in folder
    b_dir = p_crop / b
    imgs = list(b_dir.glob("*.JPG"))
    n_imgs = len(imgs)
    
    n_val = max(1, int(round(n_imgs * 0.20)))
    n_train = n_imgs - n_val
    
    total_fruits += n_fruits
    total_images += n_imgs
    total_train += n_train
    total_val += n_val
    
    print(f"{b:<10} | {n_fruits:<8} | {n_imgs:<10} | {n_train:<12} | {n_val:<10}")

print("-" * 60)
print(f"{'TỔNG CỘNG':<10} | {total_fruits:<8} | {total_images:<10} | {total_train:<12} | {total_val:<10}")
