import sys
import math
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from scipy import stats

sys.stdout.reconfigure(encoding='utf-8')

ROOT_DIR = Path(r"d:\NCKH")
crop_dir = ROOT_DIR / "Chanh_Day_Standard_Cropped_1024"
gt_path = ROOT_DIR / "parameter" / "data.xlsx"

# Load Ground Truth
gt_df = pd.read_excel(gt_path, sheet_name='1. Đối Sánh Chi Tiết', header=4)
gt_df = gt_df.dropna(subset=['Fruit ID']).copy()
gt_df['fruit_id'] = gt_df['Fruit ID'].astype(int)

results = []
for idx, row in gt_df.iterrows():
    fid = int(row['fruit_id'])
    grp = str(row['Ngưỡng (Bin)']).strip()
    matches = sorted(list(crop_dir.glob(f"**/{fid}.*.JPG")) + list(crop_dir.glob(f"**/{fid}.*.jpg")))
    side_shots = [m for m in matches if any(f".{x:02d}." in m.name for x in [1, 2, 3, 4])]
    if not side_shots: continue
    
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
            _, (d1, d2), _ = cv2.fitEllipse(c)
            major = max(d1, d2)
            minor = min(d1, d2)
        else:
            major, minor = max(w, h), min(w, h)
        side_measures.append({
            'file': s.name,
            'stem_calyx_len': max(w, major),
            'equator_len': min(h, minor)
        })
    if not side_measures: continue
    best_shot = max(side_measures, key=lambda m: m['stem_calyx_len'])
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

# Linear regression for Height and CR
h_slope, h_intercept, h_r, h_p, _ = stats.linregress(res_df['h_px'], res_df['h_gt'])
cr_slope, cr_intercept, cr_r, cr_p, _ = stats.linregress(res_df['cr_px'], res_df['cr_gt'])

res_df['Height_pred'] = h_slope * res_df['h_px'] + h_intercept
res_df['CR_pred'] = cr_slope * res_df['cr_px'] + cr_intercept

# Calculate Volume using Ellipsoid formula (in mL)
res_df['Volume_pred_raw'] = (
    (4.0 / 3.0) * math.pi
    * (res_df['CR_pred'] / 2.0)**2
    * (res_df['Height_pred'] / 2.0)
    / 1000.0
)

# Linear regression for Volume
v_slope, v_intercept, v_r, v_p, _ = stats.linregress(res_df['Volume_pred_raw'], res_df['v_gt'])
res_df['Volume_pred'] = v_slope * res_df['Volume_pred_raw'] + v_intercept

print(f"Total fruits evaluated: {len(res_df)}")
for metric, pred_col, gt_col, unit in [
    ('CR', 'CR_pred', 'cr_gt', 'mm'),
    ('Height', 'Height_pred', 'h_gt', 'mm'),
    ('Volume', 'Volume_pred', 'v_gt', 'mL')
]:
    diff = res_df[pred_col] - res_df[gt_col]
    mae = np.mean(np.abs(diff))
    rmse = np.sqrt(np.mean(diff**2))
    mape = np.mean(np.abs(diff / res_df[gt_col])) * 100.0
    r, p = stats.pearsonr(res_df[pred_col], res_df[gt_col])
    r2 = r**2
    print(f"\n==================== [{metric}] ====================")
    print(f"Ground Truth (Mean ± Std) : {res_df[gt_col].mean():.2f} ± {res_df[gt_col].std():.2f} {unit}")
    print(f"Predict      (Mean ± Std) : {res_df[pred_col].mean():.2f} ± {res_df[pred_col].std():.2f} {unit}")
    print(f"Pearson r    : {r:.4f}")
    print(f"R² Score     : {r2:.4f}")
    print(f"p-value      : {p:.2e}")
    print(f"MAE Error    : {mae:.2f} {unit}")
    print(f"RMSE Error   : {rmse:.2f} {unit}")
    print(f"MAPE (%)     : {mape:.2f}%")

# Save this cleaned dataset for use across the pipeline
res_df.to_csv(ROOT_DIR / "scratch" / "morphology_calibrated_106_fruits.csv", index=False, encoding="utf-8-sig")
print("\n✓ Saved calibrated morphology data to scratch/morphology_calibrated_106_fruits.csv")
