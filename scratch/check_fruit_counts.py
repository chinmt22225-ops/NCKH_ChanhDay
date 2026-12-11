import sys
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')

p = r'd:\NCKH\RP9_Ket_Qua_Trich_Xuat_Moi\all_fruits_predictions_both_systems.csv'
df = pd.read_csv(p)

print("Unique fruits count total:", df['fruit_id'].nunique())

# Fruit counts per folder / class
fruit_per_folder = df.groupby('folder')['fruit_id'].nunique()
print("\nUnique fruits per 10-class folder:")
print(fruit_per_folder)

fruit_per_class5 = df.groupby('true_class_5')['fruit_id'].nunique()
print("\nUnique fruits per 5-class:")
print(fruit_per_class5)

# Also check how many images per fruit in 80-90 and 90-100
for folder in ['80-90', '90-100']:
    sub = df[df['folder'] == folder]
    print(f"\nFolder {folder}: {len(sub)} images, {sub['fruit_id'].nunique()} fruits")
    img_per_fruit = sub.groupby('fruit_id').size()
    print(img_per_fruit.value_counts())
    print("Fruits with non-6 images:", img_per_fruit[img_per_fruit != 6])
