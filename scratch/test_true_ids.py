import sys, os, pandas as pd, numpy as np
from scipy import stats
sys.stdout.reconfigure(encoding='utf-8')

p1 = os.path.join("d:\\NCKH", "Parameter_Ground truth & Predict", "Bang_1_Ground_Truth_106_qua.xlsx")
b1 = pd.read_excel(p1)
p2 = os.path.join("d:\\NCKH", "Parameter_Ground truth & Predict", "Bang_2_Predict_Thị_Giac_May_Tinh_106_qua.xlsx")
b2 = pd.read_excel(p2)

# folder_ids flattened:
folder_ids = {
    '0-10': [213, 214, 215, 216, 217, 218, 219, 220, 221, 222, 223, 224, 225, 226],
    '10-20': [181, 182, 183, 184, 185, 186, 187, 188, 189, 190, 191, 192, 193, 194, 195, 196],
    '20-30': [180, 197, 198, 199, 200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212],
    '30-40': [174, 175, 176, 177, 178, 179],
    '40-50': [159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173],
    '50-60': [152, 153, 154, 155, 156, 157, 158],
    '60-70': [145, 146, 147, 148, 149, 150, 151],
    '70-80': [143, 144],
    '80-90': [132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142],
    '90-100': [121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131]
}

class_ordered_ids = []
for fld in ['0-10', '10-20', '20-30', '30-40', '40-50', '50-60', '60-70', '70-80', '80-90', '90-100']:
    class_ordered_ids.extend(folder_ids[fld])

# What if b1 and b2 Fruit_ID is actually class_ordered_ids?
b1_corrected = b1.copy()
b1_corrected['True_Fruit_ID'] = class_ordered_ids

# Now let's compare with parameter/data.xlsx!
data_p = r"d:\NCKH\parameter\data.xlsx"
df_data = pd.read_excel(data_p, sheet_name="1. Đối Sánh Chi Tiết", header=4).dropna(subset=['Fruit ID']).copy()
df_data['Fruit_ID'] = df_data['Fruit ID'].astype(int)

# Let's merge b1_corrected with df_data on True_Fruit_ID
merged = pd.merge(b1_corrected, df_data, left_on='True_Fruit_ID', right_on='Fruit_ID', suffixes=('_b1', '_data'))
print("Merged length:", len(merged))

# Compare Ground Truth values!
print("\nComparing CR_GroundTruth (b1) vs CR1 (data) when Fruit_ID = True_Fruit_ID:")
print("CR b1:", merged['CR_GroundTruth (mm)'].head(5).tolist())
print("CR data:", merged['CR1 (mm)'].head(5).tolist())
print("Height b1:", merged['Height_GroundTruth (mm)'].head(5).tolist())
print("Height data:", merged['Height (mm)'].head(5).tolist())
print("Volume b1:", merged['Volume_GroundTruth (mL)'].head(5).tolist())
print("Volume data:", merged['Volume (mL)'].head(5).tolist())

r_cr, _ = stats.pearsonr(merged['CR_GroundTruth (mm)'], merged['CR1 (mm)'])
r_h, _ = stats.pearsonr(merged['Height_GroundTruth (mm)'], merged['Height (mm)'])
print(f"\nPearson r (b1 GT vs data GT): CR={r_cr:.4f}, Height={r_h:.4f}")
