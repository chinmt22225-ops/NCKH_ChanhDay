import sys, os, pandas as pd
sys.stdout.reconfigure(encoding='utf-8')

p = r"d:\NCKH\parameter\data.xlsx"
df = pd.read_excel(p, sheet_name="1. Đối Sánh Chi Tiết", header=4)
print("data.xlsx columns:", df.columns.tolist())
print(df[['STT', 'Fruit ID', 'Ngưỡng (Bin)', 'CR1 (mm)', 'CR2 (mm)', 'CR TB (mm)', 'Height (mm)', 'Volume (mL)', 'CR1 CV (mm)', 'Height CV (mm)', 'Volume CV (mL)']].dropna(subset=['Fruit ID']).head(15).to_string())
print("\nTail:")
print(df[['STT', 'Fruit ID', 'Ngưỡng (Bin)', 'CR1 (mm)', 'CR2 (mm)', 'CR TB (mm)', 'Height (mm)', 'Volume (mL)', 'CR1 CV (mm)', 'Height CV (mm)', 'Volume CV (mL)']].dropna(subset=['Fruit ID']).tail(15).to_string())
