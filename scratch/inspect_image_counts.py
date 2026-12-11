import os
import sys
from pathlib import Path
from collections import Counter

sys.stdout.reconfigure(encoding='utf-8')

# Let's inspect all folders
p_crop = Path("Chanh_Day_Standard_Cropped_1024")
p_raw = Path("Ảnh Chanh Dây")

print("=== INSPECTING Chanh_Day_Standard_Cropped_1024 ===")
crop_files = list(p_crop.rglob("*.JPG")) + list(p_crop.rglob("*.jpg"))
print(f"Total files: {len(crop_files)}")
crop_by_dir = Counter()
for f in crop_files:
    crop_by_dir[f.parent.name] += 1
for d, c in sorted(crop_by_dir.items()):
    print(f"  {d}: {c} files")

print("\n=== INSPECTING Ảnh Chanh Dây ===")
raw_files = list(p_raw.rglob("*.JPG")) + list(p_raw.rglob("*.jpg"))
print(f"Total files: {len(raw_files)}")
raw_by_dir = Counter()
for f in raw_files:
    # Get top level inside Ảnh Chanh Dây
    rel = f.relative_to(p_raw)
    top_folder = rel.parts[0] if len(rel.parts) > 1 else 'root'
    raw_by_dir[top_folder] += 1
for d, c in sorted(raw_by_dir.items()):
    print(f"  {d}: {c} files")
