import sys
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')
p = r'd:\NCKH\parameter\data.xlsx'

for sheet in ['1. Đối Sánh Chi Tiết', '2. Tổng Hợp Thống Kê', '3. Thống Kê Theo Ngưỡng', '4. Thông Số Cấu Hình']:
    print(f"\n--- SHEET: {sheet} ---")
    df = pd.read_excel(p, sheet_name=sheet, header=None)
    for r in range(min(10, len(df))):
        row_vals = [str(x) if pd.notna(x) else "" for x in df.iloc[r].tolist()[:10]]
        print(f"Row {r}: {' | '.join(row_vals)}")
