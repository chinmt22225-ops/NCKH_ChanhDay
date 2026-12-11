import sys, os, pandas as pd
sys.stdout.reconfigure(encoding='utf-8')

p1 = os.path.join("d:\\NCKH", "Parameter_Ground truth & Predict", "Bang_1_Ground_Truth_106_qua.xlsx")
b1 = pd.read_excel(p1)

# Check all columns in b1
print("b1 head:")
print(b1.head(5).to_string())

# Let's check RP9_Ket_Qua_Trich_Xuat_Moi\RP9_Fruit_Inference_and_Feature_Extraction_Complete.xlsx
p_full = r"d:\NCKH\RP9_Ket_Qua_Trich_Xuat_Moi\RP9_Fruit_Inference_and_Feature_Extraction_Complete.xlsx"
if os.path.exists(p_full):
    xl = pd.ExcelFile(p_full)
    print("Sheets in full:", xl.sheet_names)
    for s in xl.sheet_names:
        df = pd.read_excel(p_full, sheet_name=s)
        print(f"Sheet {s} columns: {df.columns.tolist()[:8]}")
