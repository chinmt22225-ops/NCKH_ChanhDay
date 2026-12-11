import sys, os, pandas as pd, numpy as np
from scipy import stats
sys.stdout.reconfigure(encoding='utf-8')

p1 = os.path.join("d:\\NCKH", "Parameter_Ground truth & Predict", "Bang_1_Ground_Truth_106_qua.xlsx")
b1 = pd.read_excel(p1)
p2 = os.path.join("d:\\NCKH", "Parameter_Ground truth & Predict", "Bang_2_Predict_Thị_Giac_May_Tinh_106_qua.xlsx")
b2 = pd.read_excel(p2)

# In Chanh_Day_Standard_Cropped_1024, the folder to fruit ID mapping is:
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

# Notice: if we flatten folder_ids in order 0-10, 10-20, ..., 90-100:
class_ordered_ids = []
for fld in ['0-10', '10-20', '20-30', '30-40', '40-50', '50-60', '60-70', '70-80', '80-90', '90-100']:
    class_ordered_ids.extend(folder_ids[fld])

print("class_ordered_ids length:", len(class_ordered_ids))
print("First 14 ids (class 0-10):", class_ordered_ids[:14])
print("Last 11 ids (class 90-100):", class_ordered_ids[-11:])
