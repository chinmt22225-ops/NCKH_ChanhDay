import zipfile
import pandas as pd
import io
import sys

sys.stdout.reconfigure(encoding='utf-8')

with zipfile.ZipFile("scratch/check_zip_file.zip", 'r') as zf:
    df_zip = pd.read_csv(io.BytesIO(zf.read("morphological_correlation_106_fruits.csv")))

df_orig = pd.read_csv("scratch/morphological_correlation_106_fruits.csv")

diff_cols = []
for col in df_zip.columns:
    if col in df_orig.columns:
        if not df_zip[col].equals(df_orig[col]):
            diff_cols.append(col)
    else:
        diff_cols.append(f"NEW: {col}")

print("Differences in CSV columns between user zip and reference CSV:", diff_cols)
if not diff_cols:
    print("CSV contents are 100% IDENTICAL to the reference 106 fruits dataset!")
else:
    print("Sample differences:")
    for col in diff_cols:
        diff_mask = df_zip[col] != df_orig[col]
        print(f"  Column {col}: {diff_mask.sum()} mismatched rows")
