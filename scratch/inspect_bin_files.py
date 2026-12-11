import os
import sys
from pathlib import Path
from collections import Counter

sys.stdout.reconfigure(encoding='utf-8')

p_crop = Path("Chanh_Day_Standard_Cropped_1024")

# Look at 0-10 folder
bin_0_10 = list((p_crop / "0-10").glob("*"))
print(f"Total files in 0-10: {len(bin_0_10)}")
print("Sample files in 0-10:")
for f in bin_0_10[:15]:
    print(" ", f.name)

# Let's check how many unique fruit IDs and how many files per fruit ID
fruits = Counter()
for f in bin_0_10:
    name = f.name
    # e.g. 213.01.3471.JPG
    parts = name.split('.')
    fid = parts[0]
    fruits[fid] += 1

print(f"\nUnique fruits in 0-10: {len(fruits)}")
for fid, count in sorted(fruits.items()):
    print(f"  Fruit {fid}: {count} files")
