import sys, os, pandas as pd
sys.stdout.reconfigure(encoding='utf-8')

p_param = os.path.join("d:\\NCKH", "Parameter_Ground truth & Predict", "Bang_2_Predict_Thị_Giac_May_Tinh_106_qua.xlsx")
df_param = pd.read_excel(p_param)

p_bao_cao = r"d:\NCKH\RP9_Ket_Qua_Moi_Cap_Nhat\RP9_Bao_Cao_Khoa_Hoc_Cap_Nhat_Toan_Dien.xlsx"
df_bc6 = pd.read_excel(p_bao_cao, sheet_name="6. Chi Tiết 106 Quả Predict")

# Check if df_param rows match ANY rows in df_bc6
print("Checking overlap of CR_Predict:")
common_cr = set(df_param['CR_Predict (mm)']).intersection(set(df_bc6['CR_Predict (mm)']))
print("Number of common CR_Predict values:", len(common_cr))
