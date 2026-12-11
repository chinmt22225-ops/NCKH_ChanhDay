import sys
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')
p = r'd:\NCKH\parameter\data.xlsx'
df = pd.read_excel(p, sheet_name='1. Đối Sánh Chi Tiết', header=4)
for fid in [121, 159, 174, 180, 181, 213]:
    sub = df[df['Fruit ID'] == fid]
    if len(sub) > 0:
        print(sub[['Fruit ID', 'Ngưỡng (Bin)', 'CR1 (mm)', 'CR2 (mm)', 'Height (mm)', 'Volume (mL)']])
