import gdown
import json
import sys

sys.stdout.reconfigure(encoding='utf-8')

folder_id = '1nm2ew1Nc3U6bAthj_I1l_NEeUQ2tb_U4'
print(f"Scanning folder {folder_id}...")
files = gdown.download_folder(id=folder_id, skip_download=True)
results = []
if files:
    for f in files:
        p = getattr(f, 'path', str(f))
        results.append(p)

print(f"Total items found: {len(results)}")
with open('scratch/nm2_files.json', 'w', encoding='utf-8') as out:
    json.dump(results, out, indent=2, ensure_ascii=False)

# Analyze hierarchy
subdirs = {}
root_files = []
for p in results:
    parts = p.replace('\\', '/').split('/')
    if len(parts) > 1:
        d = parts[0]
        subdirs[d] = subdirs.get(d, 0) + 1
    else:
        root_files.append(p)

print("Subdirs:")
for d, count in subdirs.items():
    print(f"  {d}: {count} files")

print("Root files:")
for f in root_files:
    print(f"  {f}")
