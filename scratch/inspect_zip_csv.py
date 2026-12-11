import zipfile
import pandas as pd
import io
import sys

sys.stdout.reconfigure(encoding='utf-8')

zip_p = "scratch/check_zip_file.zip"
with zipfile.ZipFile(zip_p, 'r') as zf:
    csv_bytes = zf.read("morphological_correlation_106_fruits.csv")
    df = pd.read_csv(io.BytesIO(csv_bytes))

print(f"Shape of CSV inside zip: {df.shape}")
print("Columns:", list(df.columns))

print("\nGroup value counts in CSV inside zip:")
print(df["Group"].value_counts())

print("\nCheck STT 121 (Group 90-100):")
row121 = df[df["STT"] == 121]
print(row121[["STT", "Group", "CR1_mm", "CR2_mm", "Height_mm", "Volume_ml", "CR1_pred", "CR1_error_mm"]])

print("\nCheck summary stats:")
for col in ["CR1_mm", "CR1_pred", "CR1_error_mm", "Volume_ml", "Volume_pred", "Volume_error_ml"]:
    print(f"  {col:<18}: mean = {df[col].mean():.2f}, min = {df[col].min():.2f}, max = {df[col].max():.2f}")
