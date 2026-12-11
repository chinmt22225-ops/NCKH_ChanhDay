import sys
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')
df = pd.read_csv(r'd:\NCKH\scratch\drive_downloads\test_predictions_detailed.csv')
print("Columns:", df.columns.tolist())
print(df.head(2))
if 'true_class' in df.columns:
    print(df['true_class'].value_counts().sort_index())
