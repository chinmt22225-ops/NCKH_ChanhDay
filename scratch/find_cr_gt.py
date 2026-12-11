import sys, os, pandas as pd
sys.stdout.reconfigure(encoding='utf-8')

for root, dirs, files in os.walk("d:\\NCKH"):
    if any(k in root for k in ['.git', 'Chanh_Day', 'Ảnh', '__pycache__']):
        continue
    for f in files:
        if f.endswith('.xlsx'):
            p = os.path.join(root, f)
            try:
                xl = pd.ExcelFile(p)
                for s in xl.sheet_names:
                    df = pd.read_excel(p, sheet_name=s)
                    if 'CR_GroundTruth (mm)' in df.columns:
                        print(f"File {p} [{s}] has CR_GroundTruth (mm), shape={df.shape}")
                        if 'CR_Predict (mm)' in df.columns:
                            print(f"  --> ALSO has CR_Predict (mm)!")
            except Exception:
                pass
