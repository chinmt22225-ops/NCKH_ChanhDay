import sys
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')

for p in [
    r'd:\NCKH\scratch\drive_downloads\test_predictions_detailed.csv',
    r'd:\NCKH\scratch\drive_downloads\comparison_10class_vs_5class_ldl.csv',
    r'd:\NCKH\RP9_Ket_Qua_Trich_Xuat_Moi\comparison_10class_vs_5class_ldl.csv'
]:
    try:
        df = pd.read_csv(p)
        print("="*60)
        print("File:", p)
        print("Shape:", df.shape)
        print(df.head(5))
        if 'true_label' in df.columns or 'true_class' in df.columns or 'True_Class' in df.columns:
            col = [c for c in df.columns if 'true' in c.lower()][0]
            print("Value counts for", col, ":")
            print(df[col].value_counts().sort_index())
    except Exception as e:
        print("Error reading", p, ":", e)
