import sys
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')

for p in [r'd:\NCKH\parameter\data.xlsx', r'd:\NCKH\RP9_Section7_Morphology_GroundTruth_Comparison_Latest.xlsx']:
    try:
        print("="*60)
        print("Inspecting:", p)
        xl = pd.ExcelFile(p)
        print("Sheets:", xl.sheet_names)
        for s in xl.sheet_names:
            df = pd.read_excel(p, sheet_name=s)
            print(f"Sheet '{s}' shape: {df.shape}")
            print(f"Columns: {df.columns.tolist()[:15]}")
            print(df.head(2))
    except Exception as e:
        print("Error reading", p, ":", e)
