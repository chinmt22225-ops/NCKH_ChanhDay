import sys
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')

for p in [r'd:\NCKH\RP9_Ket_Qua_Trich_Xuat_Moi\history_10class.csv', r'd:\NCKH\RP9_Ket_Qua_Trich_Xuat_Moi\history_5class.csv']:
    df = pd.read_csv(p)
    print("="*60)
    print("File:", p)
    print("Shape:", df.shape)
    print(df.tail(5))
