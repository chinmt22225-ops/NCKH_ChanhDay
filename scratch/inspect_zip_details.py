import zipfile
import sys
from collections import Counter
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')

zip_p = Path("scratch/check_zip_file.zip")
with zipfile.ZipFile(zip_p, 'r') as zf:
    infolist = zf.infolist()
    print(f"Total entries: {len(infolist)}")
    
    subdirs = Counter()
    root_files = []
    
    for info in infolist:
        name = info.filename
        if '/' in name or '\\' in name:
            sub = name.replace('\\', '/').split('/')[0]
            subdirs[sub] += 1
        else:
            root_files.append((name, info.date_time, info.file_size))

print("\nSubdirectories and counts:")
for s, c in sorted(subdirs.items()):
    print(f"  {s}: {c} files")

print(f"\nRoot files ({len(root_files)}):")
for name, dt, sz in root_files:
    print(f"  - {name:<45} | {dt} | {sz:>10d} bytes")
