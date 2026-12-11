import sys, os, pandas as pd
sys.stdout.reconfigure(encoding='utf-8')

p_param = os.path.join("d:\\NCKH", "Parameter_Ground truth & Predict", "Bang_1_Ground_Truth_106_qua.xlsx")
b1 = pd.read_excel(p_param)

p_csv = r"d:\NCKH\RP9_Ket_Qua_Moi_Cap_Nhat\Bang_1_Ground_Truth_106_qua.csv"
b1_csv = pd.read_csv(p_csv)

print("b1 columns:", b1.columns.tolist())
print("b1_csv columns:", b1_csv.columns.tolist())

# Let's check summary statistics of b1 vs b1_csv
print("\nb1 describe:")
print(b1[['CR_GroundTruth (mm)', 'Height_GroundTruth (mm)', 'Volume_GroundTruth (mL)']].describe())

print("\nb1_csv describe:")
print(b1_csv[['CR_GroundTruth (mm)', 'Height_GroundTruth (mm)', 'Volume_GroundTruth (mL)']].describe())
