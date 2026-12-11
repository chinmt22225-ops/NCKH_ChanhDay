import sys, os, pandas as pd
sys.stdout.reconfigure(encoding='utf-8')

p = r"d:\NCKH\RP9_Inference_Results\RP9_Fruit_Level_Summary.csv"
df = pd.read_csv(p)
print("Columns:", df.columns.tolist())
m = df[df.astype(str).apply(lambda col: col.str.contains('65.86', na=False)).any(axis=1)]
print("Rows matching 65.86:")
print(m)
