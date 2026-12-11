import sys, os, pandas as pd
sys.stdout.reconfigure(encoding='utf-8')

p_param = os.path.join("d:\\NCKH", "Parameter_Ground truth & Predict", "Bang_2_Predict_Thị_Giac_May_Tinh_106_qua.xlsx")
df_param = pd.read_excel(p_param)

p_bao_cao = r"d:\NCKH\RP9_Ket_Qua_Moi_Cap_Nhat\RP9_Bao_Cao_Khoa_Hoc_Cap_Nhat_Toan_Dien.xlsx"
df_bc6 = pd.read_excel(p_bao_cao, sheet_name="6. Chi Tiết 106 Quả Predict")
df_bc7 = pd.read_excel(p_bao_cao, sheet_name="7. Chi Tiết 106 Quả GT")

print("=== df_param (Parameter_Ground truth & Predict Table 2) head 5 ===")
print(df_param.head(5).to_string())

print("\n=== df_bc6 (Bao Cao Khoa Hoc Sheet 6 Predict) head 5 ===")
print(df_bc6.head(5).to_string())

print("\n=== df_bc7 (Bao Cao Khoa Hoc Sheet 7 GT) head 5 ===")
print(df_bc7.head(5).to_string())
