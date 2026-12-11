import sys, os, pandas as pd
sys.stdout.reconfigure(encoding='utf-8')

p_full = r"d:\NCKH\RP9_Ket_Qua_Trich_Xuat_Moi\RP9_Fruit_Inference_and_Feature_Extraction_Complete.xlsx"
df_morph = pd.read_excel(p_full, sheet_name='Morphology_Metrics')
print("Morphology_Metrics head:")
print(df_morph.head(10).to_string())

# Group by fruit_id
grp = df_morph.groupby('fruit_id').agg({
    'width_mm': 'mean',
    'height_mm': 'mean',
    'est_volume_ml': 'mean'
}).reset_index()
print("\nGrouped by fruit_id:")
print(grp.head(10).to_string())
