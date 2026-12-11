import sys, os, pandas as pd
sys.stdout.reconfigure(encoding='utf-8')

targets = ['120.15', '127.47', '90.04', '104.67']
for root, dirs, files in os.walk("d:\\NCKH"):
    if any(k in root for k in ['.git', 'Chanh_Day', 'Ảnh', '__pycache__']):
        continue
    for f in files:
        p = os.path.join(root, f)
        if 'Bang_1' in f or 'Bang_2' in f: continue
        try:
            with open(p, 'r', encoding='utf-8', errors='ignore') as fp:
                c = fp.read()
                for t in targets:
                    if t in c:
                        print(f"Found {t} in {p}")
        except Exception:
            pass
