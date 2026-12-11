import sys
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')
df = pd.read_csv(r'd:\NCKH\RP9_Ket_Qua_Trich_Xuat_Moi\comparison_10class_vs_5class_ldl.csv')
for col in df.columns:
    print(f"{col}: {df[col].tolist()}")
