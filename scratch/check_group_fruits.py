import sys, os, pandas as pd
sys.stdout.reconfigure(encoding='utf-8')

p_b1_csv = r"d:\NCKH\RP9_Ket_Qua_Moi_Cap_Nhat\Bang_1_Ground_Truth_106_qua.csv"
p_b2_csv = r"d:\NCKH\RP9_Ket_Qua_Moi_Cap_Nhat\Bang_2_Predict_Thị_Giac_May_Tinh_106_qua.csv"
df_b1 = pd.read_csv(p_b1_csv)
df_b2 = pd.read_csv(p_b2_csv)

print("df_b1 Fruit_ID set == set(range(121, 227)):", set(df_b1['Fruit_ID']) == set(range(121, 227)))
print("df_b2 Fruit_ID set == set(range(121, 227)):", set(df_b2['Fruit_ID']) == set(range(121, 227)))

# Check Ngưỡng_10_Lớp for all fruits in df_b1:
order_10 = ['0-10', '10-20', '20-30', '30-40', '40-50', '50-60', '60-70', '70-80', '80-90', '90-100']
for grp in order_10:
    fruits = df_b1[df_b1['Ngưỡng_10_Lớp'] == grp]['Fruit_ID'].tolist()
    print(f"Group {grp} ({len(fruits)} fruits): {fruits}")
