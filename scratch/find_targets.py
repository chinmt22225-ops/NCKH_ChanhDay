import sys, os, pandas as pd
sys.stdout.reconfigure(encoding='utf-8')

param_dir = os.path.join("d:\\NCKH", "Parameter_Ground truth & Predict")
b1_param = pd.read_excel(os.path.join(param_dir, "Bang_1_Ground_Truth_106_qua.xlsx"))

# Let's search across all .xlsx, .csv in d:\NCKH to find where Height=65.86 or Volume=109.77 appears!
targets = [65.86, 109.77, 62.70, 110.96]

for root, dirs, files in os.walk("d:\\NCKH"):
    if any(k in root for k in ['.git', 'Chanh_Day', 'Ảnh', '__pycache__', 'Parameter_Ground truth']):
        continue
    for f in files:
        if f.endswith(('.xlsx', '.csv')):
            p = os.path.join(root, f)
            try:
                if f.endswith('.xlsx'):
                    xl = pd.ExcelFile(p)
                    for s in xl.sheet_names:
                        df = pd.read_excel(p, sheet_name=s)
                        for t in targets:
                            if (df == t).any().any():
                                print(f"Found {t} in {p} [{s}]")
                else:
                    df = pd.read_csv(p)
                    for t in targets:
                        if (df == t).any().any():
                            print(f"Found {t} in {p}")
            except Exception:
                pass
