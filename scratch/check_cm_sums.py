import sys
import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix

sys.stdout.reconfigure(encoding='utf-8')

# Let's inspect all_fruits_predictions_both_systems.csv
p = r'd:\NCKH\RP9_Ket_Qua_Trich_Xuat_Moi\all_fruits_predictions_both_systems.csv'
df = pd.read_csv(p)

print("Columns:", df.columns.tolist())

# Check 10-class true vs pred
print("\n--- 10-CLASS CONFUSION MATRIX (All 639 images) ---")
cm10 = confusion_matrix(df['true_class_10'], df['pred_class_10'], labels=list(range(10)))
print(cm10)
print("Row sums (Ground truth counts per class):", cm10.sum(axis=1))
print("Col sums (Predicted counts per class):", cm10.sum(axis=0))
print("Total images:", cm10.sum())

print("\n--- 5-CLASS CONFUSION MATRIX (All 639 images) ---")
cm5 = confusion_matrix(df['true_class_5'], df['pred_class_5'], labels=list(range(5)))
print(cm5)
print("Row sums (Ground truth counts per class):", cm5.sum(axis=1))
print("Col sums (Predicted counts per class):", cm5.sum(axis=0))
print("Total images:", cm5.sum())

# Now let's check: In 10-class, class 8 (80-90) has row sum: cm10.sum(axis=1)[8]
# and class 9 (90-100) has row sum: cm10.sum(axis=1)[9]
print("\n10-class GT row sum class 8 (80-90):", cm10.sum(axis=1)[8])
print("10-class GT row sum class 9 (90-100):", cm10.sum(axis=1)[9])
print("Sum of class 8 + class 9 GT:", cm10.sum(axis=1)[8] + cm10.sum(axis=1)[9])
print("5-class GT row sum class 4 (80-100):", cm5.sum(axis=1)[4])

# What about the predicted col sums?
print("10-class Pred col sum class 8 (80-90):", cm10.sum(axis=0)[8])
print("10-class Pred col sum class 9 (90-100):", cm10.sum(axis=0)[9])
print("Sum of class 8 + class 9 Pred:", cm10.sum(axis=0)[8] + cm10.sum(axis=0)[9])
print("5-class Pred col sum class 4 (80-100):", cm5.sum(axis=0)[4])
