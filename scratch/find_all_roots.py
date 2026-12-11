import sys, os, pandas as pd
sys.stdout.reconfigure(encoding='utf-8')

# Search across C:\Users\ADMIN for 58.59
targets = ['58.59', '52.64', '59.79', '61.16']

# Let's check user's brain logs and recent files
search_roots = [
    r"d:\NCKH",
    r"C:\Users\ADMIN\.gemini\antigravity\brain",
    r"C:\Users\ADMIN\Desktop",
    r"C:\Users\ADMIN\Downloads",
    r"C:\Users\ADMIN\Documents"
]

for sroot in search_roots:
    if not os.path.exists(sroot): continue
    for root, dirs, files in os.walk(sroot):
        if any(k in root for k in ['.git', 'Chanh_Day', 'Ảnh', '__pycache__', 'tempmediaStorage']):
            continue
        for f in files:
            p = os.path.join(root, f)
            if 'Bang_1' in f or 'Bang_2' in f: continue
            try:
                # check size < 10MB
                if os.path.getsize(p) < 10 * 1024 * 1024:
                    with open(p, 'r', encoding='utf-8', errors='ignore') as fp:
                        c = fp.read()
                        if '58.59' in c and '52.64' in c:
                            print(f"Found in: {p}")
            except Exception:
                pass
