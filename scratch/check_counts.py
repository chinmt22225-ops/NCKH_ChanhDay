import sys, os, pandas as pd
sys.stdout.reconfigure(encoding='utf-8')

p1 = os.path.join("d:\\NCKH", "Parameter_Ground truth & Predict", "Bang_1_Ground_Truth_106_qua.xlsx")
b1 = pd.read_excel(p1)
p2 = os.path.join("d:\\NCKH", "Parameter_Ground truth & Predict", "Bang_2_Predict_Thị_Giac_May_Tinh_106_qua.xlsx")
b2 = pd.read_excel(p2)

print("b1 Fruit_IDs:", b1['Fruit_ID'].tolist())
print("\nb1 Ngưỡng_10_Lớp counts:")
print(b1['Ngưỡng_10_Lớp'].value_counts()[['0-10', '10-20', '20-30', '30-40', '40-50', '50-60', '60-70', '70-80', '80-90', '90-100']])
