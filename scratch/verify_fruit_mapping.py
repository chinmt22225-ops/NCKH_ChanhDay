import pandas as pd
from pathlib import Path
import sys

sys.stdout.reconfigure(encoding='utf-8')

df = pd.read_csv('scratch/morphological_correlation_106_fruits.csv')
crop_dir = Path("Chanh_Day_Standard_Cropped_1024")

found = 0
missing = []
for idx, row in df.iterrows():
    stt = int(row['STT'])
    grp = str(row['Group']).strip()
    
    # Look for files matching STT in crop_dir
    # Filenames typically look like: <stt>.<angle>.<seq>.JPG, e.g. 121.03.2770.JPG
    matches = list(crop_dir.glob(f"**/{stt}.*.JPG")) + list(crop_dir.glob(f"**/{stt}.*.jpg"))
    if not matches:
        matches = list(crop_dir.glob(f"**/*STT{stt}*"))
    
    if matches:
        found += 1
        # Check if shot 03 exists
        shot_03 = [m for m in matches if f"{stt}.03." in m.name]
    else:
        missing.append((stt, grp))

print(f"Mapped: {found}/{len(df)} fruits found in {crop_dir}")
if missing:
    print(f"Missing {len(missing)} fruits: {missing[:5]}")
