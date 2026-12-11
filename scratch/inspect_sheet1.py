import sys
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')
p = r'd:\NCKH\parameter\data.xlsx'
df = pd.read_excel(p, sheet_name='1. Đối Sánh Chi Tiết', header=4)
print("Columns in Sheet 1:")
for i, col in enumerate(df.columns):
    print(f"  {i}: {col}")
print("\nFirst 3 rows:")
print(df.head(3))
