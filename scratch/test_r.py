import sys, os, pandas as pd, numpy as np
from scipy import stats
sys.stdout.reconfigure(encoding='utf-8')

p1 = os.path.join("d:\\NCKH", "Parameter_Ground truth & Predict", "Bang_1_Ground_Truth_106_qua.xlsx")
b1 = pd.read_excel(p1)
p2 = os.path.join("d:\\NCKH", "Parameter_Ground truth & Predict", "Bang_2_Predict_Thị_Giac_May_Tinh_106_qua.xlsx")
b2 = pd.read_excel(p2)

# Check correlation between GT in b1 and Predict in b2
print("Current b1 GT vs b2 Predict:")
for metric in ['CR', 'Height', 'Volume']:
    gt_col = f'{metric}_GroundTruth (mm)' if metric != 'Volume' else 'Volume_GroundTruth (mL)'
    pred_col = f'{metric}_Predict (mm)' if metric != 'Volume' else 'Volume_Predict (mL)'
    r, p = stats.pearsonr(b1[gt_col], b2[pred_col])
    print(f"  {metric}: r = {r:.4f}")
