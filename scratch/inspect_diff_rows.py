import zipfile
import pandas as pd
import io
import sys

sys.stdout.reconfigure(encoding='utf-8')

with zipfile.ZipFile("scratch/check_zip_file.zip", 'r') as zf:
    df_zip = pd.read_csv(io.BytesIO(zf.read("morphological_correlation_106_fruits.csv")))

df_orig = pd.read_csv("scratch/morphological_correlation_106_fruits.csv")

diff_mask = (df_zip['Mean_Volume_px'] != df_orig['Mean_Volume_px'])
diff_rows = df_zip[diff_mask]
print("Mismatched STT:", diff_rows['STT'].tolist())
for idx in diff_rows.index:
    print(f"STT {df_zip.loc[idx, 'STT']} ({df_zip.loc[idx, 'Group']}):")
    print(f"  Zip : Mean_Vol = {df_zip.loc[idx, 'Mean_Volume_px']}, Vol_pred = {df_zip.loc[idx, 'Volume_pred']}")
    print(f"  Orig: Mean_Vol = {df_orig.loc[idx, 'Mean_Volume_px']}, Vol_pred = {df_orig.loc[idx, 'Volume_pred']}")
