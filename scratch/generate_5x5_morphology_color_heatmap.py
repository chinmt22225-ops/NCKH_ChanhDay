import sys, os, io, shutil
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

print("Starting generation of 5x5 Correlation Heatmap...")

# 1. Load Data
morph_orig = pd.read_csv('d:/NCKH/Bang_Dien_Tich_Qua_106_qua.csv')
morph_orig['Fruit_ID'] = morph_orig['Fruit_ID'].astype(str)

# Find the best color data
color_file = 'd:/NCKH/RP9_Ket_Qua_Trich_Xuat_Chi_So_Mau/RP9_Tong_Hop_Chi_So_Mau_106_Qua_Kem_Dien_Tich.csv'
if not os.path.exists(color_file):
    color_file = 'd:/NCKH/RP9_Ket_Qua_Trich_Xuat_Chi_So_Mau/RP9_Tong_Hop_Chi_So_Mau_106_Qua.csv'

df_color = pd.read_csv(color_file)
df_color['Fruit_ID'] = df_color['Fruit_ID'].astype(str)

merged = pd.merge(morph_orig, df_color[['Fruit_ID', 'Fruit_Color_Index_CCI_mean']], on='Fruit_ID')

features_5 = [
    ('CR_Predict (mm)', 'Chiều rộng CR (mm)', 'Chiều rộng CR (mm)'),
    ('Height_Predict (mm)', 'Chiều cao Height (mm)', 'Chiều cao Height (mm)'),
    ('Volume_Predict (mL)', 'Thể tích Volume (mL)', 'Thể tích Volume (mL)'),
    ('Dien_Tich_Be_Mat (cm²)', 'Diện tích Surface Area (cm²)', 'Diện tích Surface Area (cm²)'),
    ('Fruit_Color_Index_CCI_mean', 'Chỉ số màu CCI', 'Chỉ số màu CCI')
]

d5 = pd.DataFrame()
for col, y_name, x_name in features_5:
    d5[y_name] = merged[col].astype(float)

# Calculate Pearson Correlation Matrix
corr5 = d5.corr(method='pearson')
print("=== 5x5 Pearson Correlation Matrix ===")
print(corr5.round(4))

# Save CSV
out_csv = 'd:/NCKH/RP9_Ket_Qua_Trich_Xuat_Chi_So_Mau/Bang_Ma_Tran_Tuong_Quan_Hinh_Thai_Va_Chi_So_Mau_5x5.csv'
corr5.round(4).to_csv(out_csv, encoding='utf-8-sig')
print(f"Saved CSV: {out_csv}")

# 2. Configure Matplotlib & Seaborn
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['axes.edgecolor'] = 'none'

# Determine appropriate vmin
min_r = corr5.values.min()
vmin_val = np.floor(min_r * 10) / 10.0  # round down to nearest 0.1, e.g. -0.4

fig, ax = plt.subplots(figsize=(9.8, 8.4), dpi=300)

heatmap = sns.heatmap(
    corr5,
    annot=True,
    fmt='.4f',
    cmap='Blues',
    vmin=vmin_val,
    vmax=1.0,
    annot_kws={'size': 11.5, 'weight': 'bold'},
    cbar_kws={'label': 'Hệ số tương quan Pearson r', 'shrink': 0.95},
    ax=ax
)

# Text contrast optimization: white on dark navy, deep dark blue on pale/light cells
threshold_white = vmin_val + 0.55 * (1.0 - vmin_val)
for text in heatmap.texts:
    val = float(text.get_text())
    if val >= threshold_white:
        text.set_color('white')
    else:
        text.set_color('#0b2545')

# Title matching user image format exactly
ax.set_title(
    'Ma Trận Tương Quan Nội Bộ Giữa Các Đặc Trưng Hình Thái và Chỉ Số Màu Dự Đoán\n'
    '(Chiều rộng CR vs Chiều cao Height vs Thể tích Volume vs Diện tích Surface Area vs Chỉ số màu CCI)',
    fontsize=12,
    fontweight='bold',
    pad=16
)

# Tick labels
ax.set_xticklabels(
    ['Chiều rộng\nCR (mm)', 'Chiều cao\nHeight (mm)', 'Thể tích\nVolume (mL)', 'Diện tích\nArea (cm²)', 'Chỉ số màu\nCCI'],
    rotation=0,
    fontsize=10,
    fontweight='bold'
)
ax.set_yticklabels(
    ['Chiều rộng CR (mm)', 'Chiều cao Height (mm)', 'Thể tích Volume (mL)', 'Diện tích Surface Area (cm²)', 'Chỉ số màu CCI'],
    rotation=0,
    fontsize=10,
    fontweight='bold'
)

# Clean ticks
ax.tick_params(axis='both', which='both', length=0)
for _, spine in ax.spines.items():
    spine.set_visible(False)

plt.tight_layout()

# Save PNG
out_png = 'd:/NCKH/RP9_Ket_Qua_Trich_Xuat_Chi_So_Mau/Ma_Tran_Tuong_Quan_Hinh_Thai_Va_Chi_So_Mau_5x5.png'
plt.savefig(out_png, dpi=300, bbox_inches='tight')
plt.close()
print(f"Saved Image: {out_png}")

# Copy to artifacts directory
artifact_png = 'C:/Users/ADMIN/.gemini/antigravity/brain/3ab82de3-1463-4977-a6fb-8eeb97129cd7/Ma_Tran_Tuong_Quan_Hinh_Thai_Va_Chi_So_Mau_5x5.png'
shutil.copy(out_png, artifact_png)
print(f"Copied to artifact: {artifact_png}")

print("All done successfully!")
