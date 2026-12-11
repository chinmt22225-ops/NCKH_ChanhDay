import json
import sys

sys.stdout.reconfigure(encoding='utf-8')

with open('scratch/nm2_files.json', 'r', encoding='utf-8') as f:
    files = json.load(f)

cr1_files = [f for f in files if f.startswith("CR1/") or f.startswith("CR1\\")]
suffixes = set()
for f in cr1_files:
    if f.endswith('_CR1.png'):
        name = f.split('\\')[-1].split('/')[-1]
        parts = name.split('_')
        # name is e.g. 0-10_STT213_213.03.3473_CR1.png
        fruit_img = parts[2]
        suffixes.add(fruit_img.split('.')[1] if '.' in fruit_img else fruit_img)

print(f"Shot IDs used in CR1: {suffixes}")
