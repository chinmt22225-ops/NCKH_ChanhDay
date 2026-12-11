import sys
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')
df = pd.read_csv(r'd:\NCKH\scratch\drive_downloads\test_predictions_detailed.csv')
for c in range(5):
    sub = df[df['true_class'] == c]
    paths = sub['path'].head(3).tolist()
    print(f"Class {c} ({len(sub)} samples):")
    for p in paths:
        print("  ", p.split('/')[-2:])
