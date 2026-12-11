import pandas as pd
import numpy as np
from scipy import stats
import sys

sys.stdout.reconfigure(encoding='utf-8')

df = pd.read_csv('scratch/morphological_correlation_106_fruits.csv')
print(f"Columns: {list(df.columns)}")

# Check stats for CR1
y_true = df['CR1_mm'].values
x_feat = df['Mean_Width_px'].values
y_pred = df['CR1_pred'].values
err = df['CR1_error_mm'].values

mae = np.mean(err)
rmse = np.sqrt(np.mean(err**2))
r, p = stats.pearsonr(x_feat, y_true)
r2 = r**2

print(f"CR1 with Mean_Width_px:")
print(f"  r: {r:.4f}")
print(f"  R2: {r2:.4f}")
print(f"  p: {p:.2e}")
print(f"  MAE: {mae:.2f}")
print(f"  RMSE: {rmse:.2f}")

slope, intercept, _, _, _ = stats.linregress(x_feat, y_true)
print(f"  Slope: {slope:.4f}, Intercept: {intercept:.2f}")

# Check if there is another subset or column
print("\nCheck all columns correlation with CR1_mm:")
for col in df.select_dtypes(include=[np.number]).columns:
    r_c, p_c = stats.pearsonr(df[col], y_true)
    if abs(r_c - 0.7468) < 0.05:
        print(f"  {col}: r = {r_c:.4f}, p = {p_c:.2e}")
