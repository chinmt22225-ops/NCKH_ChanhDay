import sys, os, pandas as pd
sys.stdout.reconfigure(encoding='utf-8')

param_dir = os.path.join("d:\\NCKH", "Parameter_Ground truth & Predict")
b1_param = pd.read_excel(os.path.join(param_dir, "Bang_1_Ground_Truth_106_qua.xlsx"))
b2_param = pd.read_excel(os.path.join(param_dir, "Bang_2_Predict_Thị_Giac_May_Tinh_106_qua.xlsx"))

b1_csv = pd.read_csv("d:\\NCKH\\RP9_Ket_Qua_Moi_Cap_Nhat\\Bang_1_Ground_Truth_106_qua.csv")
b2_csv = pd.read_csv("d:\\NCKH\\RP9_Ket_Qua_Moi_Cap_Nhat\\Bang_2_Predict_Thị_Giac_May_Tinh_106_qua.csv")

print("b1_param head 3:")
print(b1_param.head(3))

print("\nb1_csv head 3:")
print(b1_csv.head(3))

print("\nb1_param tail 3:")
print(b1_param.tail(3))

print("\nb1_csv tail 3:")
print(b1_csv.tail(3))
