import sys, os, pandas as pd
sys.stdout.reconfigure(encoding='utf-8')

p2 = os.path.join("d:\\NCKH", "Parameter_Ground truth & Predict", "Bang_2_Predict_Thị_Giac_May_Tinh_106_qua.xlsx")
b2 = pd.read_excel(p2)
print("b2 describe:")
print(b2[['CR_Predict (mm)', 'Height_Predict (mm)', 'Volume_Predict (mL)']].describe())
