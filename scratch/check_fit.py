import pandas as pd
import numpy as np

df = pd.read_csv(r"d:\NCKH\RP9_Correlation_Maps\morphological_correlation_106_fruits.csv")
print("df shape:", df.shape)
print("df head:")
print(df[['STT', 'Group', 'CR1_mm', 'Height_mm', 'Volume_ml', 'Mean_Width_px', 'Mean_Height_px', 'CR1_pred', 'Height_pred', 'Volume_pred']].head(5))

# check linear regression between Mean_Width_px and CR1_pred
for p, pred_col, px_col in [('CR1', 'CR1_pred', 'Mean_Width_px'), ('Height', 'Height_pred', 'Mean_Height_px'), ('Volume', 'Volume_pred', 'Mean_Volume_px')]:
    ratio = df[pred_col] / df[px_col]
    diff = df[pred_col] - df[px_col]
    print(f"{p}: pred vs px: correlation = {df[pred_col].corr(df[px_col]):.4f}")
    # fit linreg
    slope, intercept = np.polyfit(df[px_col], df[pred_col], 1)
    print(f"  {pred_col} = {slope:.6f} * {px_col} + {intercept:.6f}")
