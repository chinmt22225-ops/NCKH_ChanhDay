import sys, os, pandas as pd
sys.stdout.reconfigure(encoding='utf-8')

p1 = os.path.join("d:\\NCKH", "Parameter_Ground truth & Predict", "Bang_1_Ground_Truth_106_qua.xlsx")
b1 = pd.read_excel(p1)

print("Correlation between columns in Bang 1:")
print(b1[['CR_GroundTruth (mm)', 'CR_Predict (mm)', 'Height_GroundTruth (mm)', 'Volume_GroundTruth (mL)']].corr())

# What is CR_Predict in Bang 1 vs Bang 2?
p2 = os.path.join("d:\\NCKH", "Parameter_Ground truth & Predict", "Bang_2_Predict_Thị_Giac_May_Tinh_106_qua.xlsx")
b2 = pd.read_excel(p2)
print("Is CR_Predict identical in Bang 1 and Bang 2?", b1['CR_Predict (mm)'].equals(b2['CR_Predict (mm)']))
