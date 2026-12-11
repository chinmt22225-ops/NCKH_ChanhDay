import json
import sys

sys.stdout.reconfigure(encoding='utf-8')

with open('scratch/nm2_files.json', 'r', encoding='utf-8') as f:
    files = json.load(f)

for sub in ['CR1', 'CR2', 'height', 'volume']:
    sub_files = [f for f in files if f.startswith(f"{sub}/") or f.startswith(f"{sub}\\")]
    print(f"\nSubfolder {sub} has {len(sub_files)} files. First 3:")
    for sf in sub_files[:3]:
        print(f"  {sf}")
