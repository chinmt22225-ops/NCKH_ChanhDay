import sys, os, io, shutil
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

print("Starting morphometric integration...")

# 1. Load data
morph_path = 'd:/NCKH/Bang_Dien_Tich_Qua_106_qua.csv'
color_106_path = 'd:/NCKH/RP9_Ket_Qua_Trich_Xuat_Chi_So_Mau/RP9_Tong_Hop_Chi_So_Mau_106_Qua.csv'

df_morph = pd.read_csv(morph_path)
df_color_106 = pd.read_csv(color_106_path)

df_morph['Fruit_ID'] = df_morph['Fruit_ID'].astype(str)
df_color_106['Fruit_ID'] = df_color_106['Fruit_ID'].astype(str)

morph_sub = df_morph[['Fruit_ID', 'Dien_Tich_Be_Mat (cm²)', 'Dien_Tich_Be_Mat (mm²)', 
                      'Dien_Tich_Hinh_Chieu_2D (cm²)', 'Duong_Kinh_Dg (mm)', 
                      'Ty_So_Thuon_Dai_EI', 'Do_Cau_Psi (%)', 'Dang_Hinh_Thai']]

# 2. Merge
df_merged_106 = pd.merge(df_color_106, morph_sub, on='Fruit_ID', how='left')

def safe_save_csv(df, path):
    try:
        df.to_csv(path, index=False, encoding='utf-8-sig')
        print(f"Saved: {path}")
        return path
    except PermissionError:
        base, ext = os.path.splitext(path)
        fallback = f"{base}_Kem_Dien_Tich{ext}"
        df.to_csv(fallback, index=False, encoding='utf-8-sig')
        print(f"Original locked by Excel! Saved fallback: {fallback}")
        return fallback

out_csv = safe_save_csv(df_merged_106, 'd:/NCKH/RP9_Ket_Qua_Trich_Xuat_Chi_So_Mau/RP9_Tong_Hop_Chi_So_Mau_106_Qua.csv')

# 3. Compute 4-variable correlation
data = pd.DataFrame({
    'Chieu_Rong_CR_mm': df_morph['CR_Predict (mm)'].astype(float),
    'Chieu_Cao_Height_mm': df_morph['Height_Predict (mm)'].astype(float),
    'The_Tich_Volume_mL': df_morph['Volume_Predict (mL)'].astype(float),
    'Dien_Tich_Be_Mat_cm2': df_morph['Dien_Tich_Be_Mat (cm²)'].astype(float)
})

labels_map = {
    'Chieu_Rong_CR_mm': 'Chiều Rộng (CR, mm)',
    'Chieu_Cao_Height_mm': 'Chiều Cao (Height, mm)',
    'The_Tich_Volume_mL': 'Thể Tích (Volume, mL)',
    'Dien_Tich_Be_Mat_cm2': 'Diện Tích Bề Mặt (Surface Area, cm²)'
}

col_keys = list(data.columns)
records = []
for i in range(len(col_keys)):
    for j in range(i+1, len(col_keys)):
        k1 = col_keys[i]
        k2 = col_keys[j]
        v1 = labels_map[k1]
        v2 = labels_map[k2]
        
        r, p_p = stats.pearsonr(data[k1], data[k2])
        rho, p_s = stats.spearmanr(data[k1], data[k2])
        slope, intercept, r_val, p_val, std_err = stats.linregress(data[k1], data[k2])
        
        # Allometric power law: ln(y) = ln(a) + b*ln(x) -> y = a * x^b
        log_x = np.log(data[k1])
        log_y = np.log(data[k2])
        slope_log, intercept_log, r_log, p_log, std_err_log = stats.linregress(log_x, log_y)
        a_power = np.exp(intercept_log)
        b_power = slope_log
        
        records.append({
            'Bien_X': v1,
            'Bien_Y': v2,
            'Pearson_r': round(r, 4),
            'R2_Tuyen_Tinh': round(r**2, 4),
            'Pearson_p_value': f'{p_p:.2e}',
            'Spearman_rho': round(rho, 4),
            'Spearman_p_value': f'{p_s:.2e}',
            'Phuong_Trinh_Tuyen_Tinh': f'{k2} = {slope:.4f} * {k1} + ({intercept:.4f})',
            'Phuong_Trinh_Allometric_Luy_Thua': f'{k2} = {a_power:.4f} * ({k1})^{b_power:.4f}',
            'R2_Luy_Thua': round(r_log**2, 4),
            'Danh_Gia': 'Tương quan cực mạnh (Allometric)' if abs(r) > 0.9 else 'Tương quan mạnh'
        })

df_corr_report = pd.DataFrame(records)
df_corr_report.to_csv('d:/NCKH/RP9_Ket_Qua_Trich_Xuat_Chi_So_Mau/RP9_Ma_Tran_Tuong_Quan_Hinh_Thai_4_Bien.csv', index=False, encoding='utf-8-sig')
print("Saved RP9_Ma_Tran_Tuong_Quan_Hinh_Thai_4_Bien.csv!")

# 4. Generate Plot
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
fig, axes = plt.subplots(2, 3, figsize=(18, 11), dpi=300)
pairs = [
    (col_keys[0], col_keys[1], axes[0, 0]),
    (col_keys[0], col_keys[2], axes[0, 1]),
    (col_keys[0], col_keys[3], axes[0, 2]),
    (col_keys[1], col_keys[2], axes[1, 0]),
    (col_keys[1], col_keys[3], axes[1, 1]),
    (col_keys[2], col_keys[3], axes[1, 2])
]

colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']

for idx, (k1, k2, ax) in enumerate(pairs):
    r, p_p = stats.pearsonr(data[k1], data[k2])
    rho, _ = stats.spearmanr(data[k1], data[k2])
    
    sns.regplot(x=k1, y=k2, data=data, ax=ax, color=colors[idx],
                scatter_kws={'alpha': 0.7, 's': 45, 'edgecolors': 'black'},
                line_kws={'color': '#d62728' if colors[idx] != '#d62728' else '#1f77b4', 'linewidth': 2})
    
    ax.set_title(f"{labels_map[k1].split('(')[0].strip()} vs {labels_map[k2].split('(')[0].strip()}\nPearson r = {r:.4f} (R² = {r**2:.4f}, p < 0.001)", fontsize=11, fontweight='bold', pad=8)
    ax.set_xlabel(labels_map[k1], fontsize=10)
    ax.set_ylabel(labels_map[k2], fontsize=10)
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.text(0.05, 0.88, f"Spearman ρ = {rho:.4f}\nN = 106 quả độc lập", transform=ax.transAxes,
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.85, edgecolor='gray'), fontsize=9)

plt.suptitle('MA TRẬN HỒI QUY VÀ ĐỐI CHUẨN TƯƠNG QUAN HÌNH THÁI HỌC 4 BIẾN (106 QUẢ CHANH DÂY)\n(Chiều Rộng - Chiều Cao - Thể Tích - Diện Tích Bề Mặt)',
             fontsize=14, fontweight='bold', y=0.99)
plt.tight_layout()
fig_path = 'd:/NCKH/RP9_Ket_Qua_Trich_Xuat_Chi_So_Mau/RP9_Tuong_Quan_Hinh_Thai_4_Bien.png'
plt.savefig(fig_path, bbox_inches='tight')
plt.close()
print("Saved plot to:", fig_path)

# Copy to artifacts directory
artifact_dir = 'C:/Users/ADMIN/.gemini/antigravity/brain/3ab82de3-1463-4977-a6fb-8eeb97129cd7'
shutil.copy(fig_path, os.path.join(artifact_dir, 'RP9_Tuong_Quan_Hinh_Thai_4_Bien.png'))

# 5. Update Excel workbook
excel_path = 'd:/NCKH/RP9_Ket_Qua_Trich_Xuat_Chi_So_Mau/RP9_So_Cai_Chi_So_Mau_Toan_Dien_106_Qua.xlsx'
wb = openpyxl.load_workbook(excel_path)

hdr_font = Font(name='Calibri', size=11, bold=True, color='FFFFFF')
hdr_fill = PatternFill(start_color='1F4E79', end_color='1F4E79', fill_type='solid')
border = Border(left=Side(style='thin', color='D9D9D9'),
                right=Side(style='thin', color='D9D9D9'),
                top=Side(style='thin', color='D9D9D9'),
                bottom=Side(style='thin', color='D9D9D9'))

# Update Sheet 2
if '2. Tổng Hợp 106 Quả' in wb.sheetnames:
    del wb['2. Tổng Hợp 106 Quả']

ws2 = wb.create_sheet('2. Tổng Hợp 106 Quả', 1)
cols2 = list(df_merged_106.columns)
ws2.append(cols2)
for cell in ws2[1]:
    cell.font = hdr_font
    cell.fill = hdr_fill
    cell.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)

for r_idx, row in df_merged_106.iterrows():
    row_vals = [None if pd.isna(v) else v for v in row.tolist()]
    ws2.append(row_vals)
    for c_idx in range(1, len(cols2)+1):
        ws2.cell(row=r_idx+2, column=c_idx).border = border

# Add Sheet 6: Tương Quan Hình Thái 4 Biến
if '6. Tương Quan Hình Thái 4 Biến' in wb.sheetnames:
    del wb['6. Tương Quan Hình Thái 4 Biến']

ws6 = wb.create_sheet('6. Tương Quan Hình Thái 4 Biến')
hdr6_fill = PatternFill(start_color='2E75B6', end_color='2E75B6', fill_type='solid')

# Pearson table
data_labeled = data.rename(columns=labels_map)
pearson_matrix = data_labeled.corr(method='pearson').round(4)
ws6.append(['A. MA TRẬN HỆ SỐ TƯƠNG QUAN TUYẾN TÍNH PEARSON (r) GIỮA 4 BIẾN HÌNH THÁI (N = 106 QUẢ ĐỘC LẬP)'])
ws6.cell(row=1, column=1).font = Font(name='Calibri', size=13, bold=True, color='1F4E79')

p_out = pearson_matrix.reset_index().rename(columns={'index': 'Đặc Trưng Hình Thái'})
ws6.append(list(p_out.columns))
for cell in ws6[ws6.max_row]:
    cell.font = hdr_font
    cell.fill = hdr6_fill
    cell.alignment = Alignment(horizontal='center')

for _, r in p_out.iterrows():
    ws6.append(r.tolist())

ws6.append([])
ws6.append(['B. BẢNG PHÂN TÍCH HỒI QUY VÀ ĐỐI CHUẨN ĐỘNG HỌC HÌNH THÁI (ALLOMETRIC SCALING MODELS)'])
ws6.cell(row=ws6.max_row, column=1).font = Font(name='Calibri', size=13, bold=True, color='1F4E79')

ws6.append(list(df_corr_report.columns))
for cell in ws6[ws6.max_row]:
    cell.font = hdr_font
    cell.fill = hdr6_fill
    cell.alignment = Alignment(horizontal='center')

for _, r in df_corr_report.iterrows():
    ws6.append(r.tolist())

for ws in [ws2, ws6]:
    for col in ws.columns:
        max_len = max(len(str(cell.value or '')) for cell in col)
        col_letter = get_column_letter(col[0].column)
        ws.column_dimensions[col_letter].width = min(max(max_len + 3, 12), 40)

try:
    wb.save(excel_path)
    print(f"Successfully saved master Excel: {excel_path}")
except PermissionError:
    fallback_excel = 'd:/NCKH/RP9_Ket_Qua_Trich_Xuat_Chi_So_Mau/RP9_So_Cai_Chi_So_Mau_Toan_Dien_106_Qua_Kem_Hinh_Thai.xlsx'
    wb.save(fallback_excel)
    print(f"Original Excel locked! Saved fallback Excel: {fallback_excel}")

