import sys, os, pandas as pd
sys.stdout.reconfigure(encoding='utf-8')

target = 58.59
for root, dirs, files in os.walk("d:\\NCKH"):
    if any(k in root for k in ['.git', 'Chanh_Day', 'Ảnh', '__pycache__']):
        continue
    for f in files:
        p = os.path.join(root, f)
        if 'Bang_1' in f or 'Bang_2' in f: continue
        if f.endswith(('.xlsx', '.csv')):
            try:
                if f.endswith('.xlsx'):
                    xl = pd.ExcelFile(p)
                    for s in xl.sheet_names:
                        df = pd.read_excel(p, sheet_name=s)
                        if (df == target).any().any():
                            print(f"Found {target} in {p} [{s}]")
                else:
                    df = pd.read_csv(p)
                    if (df == target).any().any():
                        print(f"Found {target} in {p}")
            except Exception:
                pass
        elif f.endswith(('.py', '.ipynb', '.json', '.txt', '.md')):
            try:
                with open(p, 'r', encoding='utf-8', errors='ignore') as fp:
                    if '58.59' in fp.read():
                        print(f"Found 58.59 in text: {p}")
            except Exception:
                pass
