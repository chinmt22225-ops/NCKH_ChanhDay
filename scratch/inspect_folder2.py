import json
import sys
from collections import Counter

sys.stdout.reconfigure(encoding='utf-8')

with open('scratch/folder2_files.json', 'r', encoding='utf-8') as f:
    files = json.load(f)

print(f"Total files in folder2: {len(files)}")
root_files = []
subdirs = Counter()
for item in files:
    if isinstance(item, dict):
        p = item.get('path', item.get('name', ''))
        name = item.get('name', '')
    else:
        p = str(item)
        name = p.split('/')[-1]
    if '/' in p:
        sub = p.split('/')[0]
        subdirs[sub] += 1
    else:
        root_files.append(name)

print("\nSubdirectories and file counts:")
for s, c in subdirs.items():
    print(f"  {s}/ : {c} files")

print(f"\nRoot files ({len(root_files)}):")
for f in sorted(root_files):
    print(f"  - {f}")
