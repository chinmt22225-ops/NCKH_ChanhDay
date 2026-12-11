import sys, os, pandas as pd
from scipy import stats
sys.stdout.reconfigure(encoding='utf-8')

# Source 1: parameter/data.xlsx
p_data = r"d:\NCKH\parameter\data.xlsx"
df_data = pd.read_excel(p_data, sheet_name="1. Đối Sánh Chi Tiết", header=4).dropna(subset=['Fruit ID']).copy()
df_data['Fruit_ID'] = df_data['Fruit ID'].astype(int)

# Source 2: RP9_Ket_Qua_Moi_Cap_Nhat
p_b1_csv = r"d:\NCKH\RP9_Ket_Qua_Moi_Cap_Nhat\Bang_1_Ground_Truth_106_qua.csv"
p_b2_csv = r"d:\NCKH\RP9_Ket_Qua_Moi_Cap_Nhat\Bang_2_Predict_Thị_Giac_May_Tinh_106_qua.csv"
df_b1_csv = pd.read_csv(p_b1_csv)
df_b2_csv = pd.read_csv(p_b2_csv)

print("df_data length:", len(df_data))
print("df_b1_csv length:", len(df_b1_csv))
print("df_b2_csv length:", len(df_b2_csv))

# Let's check correlation between df_b1_csv (GT) and df_b2_csv (Predict)
for m, gt_c, pred_c in [('CR', 'CR_GroundTruth (mm)', 'CR_Predict (mm)'),
                        ('Height', 'Height_GroundTruth (mm)', 'Height_Predict (mm)'),
                        ('Volume', 'Volume_GroundTruth (mL)', 'Volume_Predict (mL)')]:
    r, p = stats.pearsonr(df_b1_csv[gt_c], df_b2_csv[pred_c])
    print(f"df_b1_csv vs df_b2_csv {m}: r = {r:.4f}, R2 = {r**2:.4f}, p = {p:.2e}")
