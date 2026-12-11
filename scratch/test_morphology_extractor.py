import sys
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from scipy import stats

sys.stdout.reconfigure(encoding='utf-8')

# Load Ground Truth
gt_df = pd.read_excel(r'd:\NCKH\parameter\data.xlsx', sheet_name='1. Đối Sánh Chi Tiết', header=4)
gt_df = gt_df.dropna(subset=['Fruit ID']).copy()
gt_df['fruit_id'] = gt_df['Fruit ID'].astype(int)
print(f"Loaded GT for {len(gt_df)} fruits")

crop_dir = Path("Chanh_Day_Standard_Cropped_1024")
print("Crop dir exists:", crop_dir.exists())

# For each fruit, test extraction of height and width from shots 01-04
results = []
for idx, row in gt_df.iterrows():
    fid = int(row['fruit_id'])
    grp = str(row['Ngưỡng (Bin)']).strip()
    
    # find files
    matches = sorted(list(crop_dir.glob(f"**/{fid}.*.JPG")) + list(crop_dir.glob(f"**/{fid}.*.jpg")))
    side_shots = [m for m in matches if any(f".{x:02d}." in m.name for x in [1, 2, 3, 4])]
    
    if not side_shots:
        continue
        
    best_h_px = 0
    best_cr_px = 0
    best_file = None
    
    side_measures = []
    for s in side_shots:
        raw = s.read_bytes()
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if img is None: continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (15, 15), 0)
        otsu_val, _ = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        _, binary = cv2.threshold(blurred, max(25, int(otsu_val * 0.75)), 255, cv2.THRESH_BINARY)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k, iterations=3)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k, iterations=1)
        cnts, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts: continue
        c = max(cnts, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(c)
        if len(c) >= 5:
            _, (d1, d2), angle = cv2.fitEllipse(c)
            major = max(d1, d2)
            minor = min(d1, d2)
        else:
            major = max(w, h)
            minor = min(w, h)
        side_measures.append({
            'file': s.name,
            'w': w, 'h': h,
            'major': major, 'minor': minor,
            'stem_calyx_len': max(w, major),
            'equator_len': min(h, minor)
        })
        
    if not side_measures:
        continue
        
    # Pick the side shot with the best stem-calyx length (max length along axis)
    best_shot = max(side_measures, key=lambda m: m['stem_calyx_len'])
    
    # CR is measured across equatorial width: average across side shots or from the selected shot
    # Note: CR1 ground truth in sheet
    h_px = best_shot['stem_calyx_len']
    cr_px = np.mean([m['equator_len'] for m in side_measures])
    
    results.append({
        'fruit_id': fid,
        'group': grp,
        'best_shot': best_shot['file'],
        'h_px': h_px,
        'cr_px': cr_px,
        'cr_gt': float(row['CR1 (mm)']),
        'h_gt': float(row['Height (mm)']),
        'v_gt': float(row['Volume (mL)'])
    })

res_df = pd.DataFrame(results)
print(f"Extracted morphology for {len(res_df)} fruits")

# Linear regression for Height and CR
h_slope, h_intercept, h_r, h_p, h_err = stats.linregress(res_df['h_px'], res_df['h_gt'])
cr_slope, cr_intercept, cr_r, cr_p, cr_err = stats.linregress(res_df['cr_px'], res_df['cr_gt'])

print(f"Height regression: r = {h_r:.4f}, R2 = {h_r**2:.4f}, p = {h_p:.2e}")
print(f"  Height_pred = {h_slope:.6f} * h_px + {h_intercept:.4f}")
print(f"CR regression: r = {cr_r:.4f}, R2 = {cr_r**2:.4f}, p = {cr_p:.2e}")
print(f"  CR_pred = {cr_slope:.6f} * cr_px + {cr_intercept:.4f}")
