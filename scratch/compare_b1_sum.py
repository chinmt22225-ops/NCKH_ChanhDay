import sys, os, pandas as pd
sys.stdout.reconfigure(encoding='utf-8')

p1 = os.path.join("d:\\NCKH", "Parameter_Ground truth & Predict", "Bang_1_Ground_Truth_106_qua.xlsx")
b1 = pd.read_excel(p1)

# Let's check RP9_Fruit_Level_Summary.csv
summary_p = r"d:\NCKH\RP9_Inference_Results\RP9_Fruit_Level_Summary.csv"
if os.path.exists(summary_p):
    df_sum = pd.read_csv(summary_p)
    print("df_sum columns:", df_sum.columns.tolist())
    print("\ndf_sum for fruit 121:")
    print(df_sum[df_sum['Fruit_ID'] == 121][['Fruit_ID', 'Chieu_Rong_TB_mm', 'Chieu_Cao_TB_mm', 'The_Tich_Uoc_Tinh_mL']])
    print("\ndf_sum for fruit 213:")
    print(df_sum[df_sum['Fruit_ID'] == 213][['Fruit_ID', 'Chieu_Rong_TB_mm', 'Chieu_Cao_TB_mm', 'The_Tich_Uoc_Tinh_mL']])

# Compare with b1 row 0:
print("\nb1 row 0:")
print(b1.iloc[0])
print("\nb1 row 92 (Fruit_ID 213 in b1):")
print(b1.iloc[92])
