import sys, os, pandas as pd
sys.stdout.reconfigure(encoding='utf-8')

p2 = os.path.join("d:\\NCKH", "Parameter_Ground truth & Predict", "Bang_2_Predict_Thị_Giac_May_Tinh_106_qua.xlsx")
b2 = pd.read_excel(p2)

# Check if best_shot_height in RP9_Ket_Qua_Moi_Cap_Nhat matches b2
p2_capnhat = r"d:\NCKH\RP9_Ket_Qua_Moi_Cap_Nhat\Bang_2_Predict_Thị_Giac_May_Tinh_106_qua.csv"
if os.path.exists(p2_capnhat):
    df_capnhat = pd.read_csv(p2_capnhat)
    print("Compare b2 and df_capnhat for fruit 121:")
    print("b2 row 0 (Fruit 121):")
    print(b2.iloc[0])
    print("\ncapnhat row 0 (Fruit 121):")
    print(df_capnhat.iloc[0])
