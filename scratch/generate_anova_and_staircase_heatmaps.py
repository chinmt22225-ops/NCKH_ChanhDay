import sys, os, io, shutil
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from scipy import stats
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

print("Starting ANOVA and Staircase Correlation Analysis...")

# 1. Load Data
csv_path = 'd:/NCKH/RP9_Ket_Qua_Trich_Xuat_Chi_So_Mau/RP9_Tong_Hop_Chi_So_Mau_106_Qua_Kem_Dien_Tich.csv'
if not os.path.exists(csv_path):
    csv_path = 'd:/NCKH/RP9_Ket_Qua_Trich_Xuat_Chi_So_Mau/RP9_Tong_Hop_Chi_So_Mau_106_Qua.csv'

df = pd.read_csv(csv_path)

# 5 Target Variables
var_keys = [
    ('Chỉ số màu (CCI)', 'Fruit_Color_Index_CCI_mean'),
    ('Chiều rộng CR (mm)', 'Chieu_Rong_CR_mm_mean'),
    ('Chiều cao Height (mm)', 'Chieu_Cao_Height_mm_mean'),
    ('Thể tích Volume (mL)', 'The_Tich_Volume_mL_mean'),
    ('Diện tích bề mặt (cm²)', 'Dien_Tich_Be_Mat (cm²)')
]

# 2. Compute One-Way ANOVA
def run_one_way_anova(group_col, group_name):
    rows = []
    groups_data = [g for _, g in df.groupby(group_col)]
    k = len(groups_data)
    N = len(df)
    
    for label, col in var_keys:
        samples = [g[col].dropna().values for g in groups_data]
        f_stat, p_val = stats.f_oneway(*samples)
        
        all_vals = df[col].dropna().values
        grand_mean = np.mean(all_vals)
        ss_between = sum(len(s) * (np.mean(s) - grand_mean)**2 for s in samples)
        ss_total = sum((x - grand_mean)**2 for x in all_vals)
        ss_within = ss_total - ss_between
        
        df_between = k - 1
        df_within = N - k
        ms_between = ss_between / df_between if df_between > 0 else 0
        ms_within = ss_within / df_within if df_within > 0 else 0
        eta_sq = ss_between / ss_total if ss_total > 0 else 0
        
        sig = '***' if p_val < 0.001 else ('**' if p_val < 0.01 else ('*' if p_val < 0.05 else 'ns'))
        
        rows.append({
            'Hệ_Ngưỡng': group_name,
            'Đặc_Trưng': label,
            'SS_Between': round(ss_between, 2),
            'df_Between': df_between,
            'MS_Between': round(ms_between, 2),
            'SS_Within': round(ss_within, 2),
            'df_Within': df_within,
            'MS_Within': round(ms_within, 2),
            'F_Statistic': round(f_stat, 4),
            'p_value': f'{p_val:.2e}',
            'Eta_Squared_η²': round(eta_sq, 4),
            'Mức_Ý_Nghĩa': sig,
            'Kết_Luận': 'Khác biệt cực kỳ có ý nghĩa (p < 0.001)' if p_val < 0.001 else 'Không khác biệt'
        })
    return pd.DataFrame(rows)

df_anova_10 = run_one_way_anova('Phan_Lop_Name_10', '10 Ngưỡng Độ Chín')
df_anova_5 = run_one_way_anova('Phan_Lop_Name_5', '5 Ngưỡng Thương Mại')
df_anova_combined = pd.concat([df_anova_10, df_anova_5], ignore_index=True)

anova_csv_path = 'd:/NCKH/RP9_Ket_Qua_Trich_Xuat_Chi_So_Mau/RP9_Bang_Phan_Tich_ANOVA_10_vs_5_Nguong.csv'
df_anova_combined.to_csv(anova_csv_path, index=False, encoding='utf-8-sig')
print(f"Saved ANOVA table: {anova_csv_path}")

# 3. Custom Colormap matching User's Image perfectly
# Red -> Peach -> White -> Lavender -> Royal Violet/Blue
colors = [
    (0.00, '#e53935'), # Red (-1.0)
    (0.25, '#fb8c00'), # Orange/peach (-0.5)
    (0.50, '#ffffff'), # White (0.0)
    (0.70, '#9fa8da'), # Lavender (+0.4)
    (0.85, '#5c6bc0'), # Slate blue (+0.7)
    (1.00, '#283593')  # Deep royal blue (+1.0)
]
custom_diverging = LinearSegmentedColormap.from_list('CustomDiverging', [(pos, col) for pos, col in colors])

# 4. Function to render Staircase Triangular Heatmap
def plot_staircase_correlation(data_df, title_text, output_file):
    n_vars = len(var_keys)
    n_rows = n_vars - 1
    n_cols = n_vars - 1
    
    # Calculate correlation and p-values
    r_matrix = np.zeros((n_rows, n_cols))
    p_matrix = np.zeros((n_rows, n_cols))
    
    for r in range(n_rows):
        v1_col = var_keys[r][1]
        for c in range(r, n_cols):
            v2_col = var_keys[c + 1][1]
            r_val, p_val = stats.pearsonr(data_df[v1_col], data_df[v2_col])
            r_matrix[r, c] = r_val
            p_matrix[r, c] = p_val

    fig, ax = plt.subplots(figsize=(8.2, 8.2), dpi=300)
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')
    
    ax.set_xlim(0, n_cols)
    ax.set_ylim(0, n_rows)
    
    # Draw cells
    for r in range(n_rows):
        for c in range(r, n_cols):
            val = r_matrix[r, c]
            pval = p_matrix[r, c]
            
            sig = '***' if pval < 0.001 else ('**' if pval < 0.01 else ('*' if pval < 0.05 else 'ns'))
            
            # Map value to color [-1, 1] -> [0, 1]
            norm_val = (val + 1.0) / 2.0
            bg_color = custom_diverging(norm_val)
            
            # Draw rectangle
            rect = Rectangle((c, r), 1, 1, facecolor=bg_color, edgecolor='white', lw=1.5)
            ax.add_patch(rect)
            
            # Text color
            text_color = 'white' if (val >= 0.55 or val <= -0.6) else '#111827'
            
            ax.text(c + 0.5, r + 0.62, f'{val:.2f}', ha='center', va='center',
                    fontsize=12, fontweight='bold', color=text_color)
            ax.text(c + 0.5, r + 0.35, sig, ha='center', va='center',
                    fontsize=11, fontweight='bold', color=text_color)
            
    # Set tick labels
    x_labels = [var_keys[i+1][0] for i in range(n_cols)]
    y_labels = [var_keys[i][0] for i in range(n_rows)]
    
    ax.set_xticks([i + 0.5 for i in range(n_cols)])
    ax.set_xticklabels(x_labels, rotation=45, ha='right', fontsize=11, fontweight='medium', color='#1f2937')
    
    ax.set_yticks([i + 0.5 for i in range(n_rows)])
    ax.set_yticklabels(y_labels, fontsize=11, fontweight='medium', color='#1f2937')
    ax.yaxis.tick_right()
    
    # Remove all spines
    for _, spine in ax.spines.items():
        spine.set_visible(False)
    ax.tick_params(axis='both', which='both', length=0)
    
    # Horizontal Colorbar on Top-Left
    cbar_ax = fig.add_axes([0.10, 0.78, 0.26, 0.032])
    norm = matplotlib.colors.Normalize(vmin=-1.0, vmax=1.0)
    cb = matplotlib.colorbar.ColorbarBase(cbar_ax, cmap=custom_diverging, norm=norm, orientation='horizontal')
    cb.set_ticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    cb.ax.set_xticklabels(['-1.0', '-0.5', '0.0', '0.5', '1.0'], fontsize=9)
    cb.ax.set_title("Pearson's\nCorrelation", fontsize=10.5, pad=6, fontweight='bold', color='#111827')
    cb.outline.set_visible(False)
    
    # Footnote
    fig.text(0.5, 0.015, 'ns p >= 0.05; * p < 0.05; ** p < 0.01; and *** p < 0.001',
             ha='center', fontsize=10, style='italic', color='#374151')
    
    plt.suptitle(title_text, fontsize=13, fontweight='bold', y=0.98, color='#0f172a')
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.94])
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Generated: {output_file}")

# 5. Generate Figures for:
# A. 10 Ngưỡng
df_10 = df.groupby('Phan_Lop_Name_10')[[f[1] for f in var_keys]].mean().reset_index()
out_10 = 'd:/NCKH/RP9_Ket_Qua_Trich_Xuat_Chi_So_Mau/RP9_Ma_Tran_Tuong_Quan_Bac_Thang_10_Nguong.png'
plot_staircase_correlation(df_10, 'MA TRẬN TƯƠNG QUAN BẬC THANG HỆ 10 NGƯỠNG ĐỘ CHÍN (RP9)', out_10)

# B. 5 Ngưỡng
df_5 = df.groupby('Phan_Lop_Name_5')[[f[1] for f in var_keys]].mean().reset_index()
out_5 = 'd:/NCKH/RP9_Ket_Qua_Trich_Xuat_Chi_So_Mau/RP9_Ma_Tran_Tuong_Quan_Bac_Thang_5_Nguong.png'
plot_staircase_correlation(df_5, 'MA TRẬN TƯƠNG QUAN BẬC THANG HỆ 5 NGƯỠNG THƯƠNG MẠI (RP9)', out_5)

# C. Toàn bộ 106 quả
out_106 = 'd:/NCKH/RP9_Ket_Qua_Trich_Xuat_Chi_So_Mau/RP9_Ma_Tran_Tuong_Quan_Bac_Thang_106_Qua.png'
plot_staircase_correlation(df, 'MA TRẬN TƯƠNG QUAN BẬC THANG 106 QUẢ CHANH DÂY ĐỘC LẬP (RP9)', out_106)

# D. 2-Panel Side-by-Side Comparison (10 vs 5 Ngưỡng)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7.8), dpi=300)
fig.patch.set_facecolor('white')

def draw_staircase_on_axis(ax, data_df, panel_letter, panel_name):
    n_vars = len(var_keys)
    n_rows = n_vars - 1
    n_cols = n_vars - 1
    
    r_matrix = np.zeros((n_rows, n_cols))
    p_matrix = np.zeros((n_rows, n_cols))
    for r in range(n_rows):
        v1_col = var_keys[r][1]
        for c in range(r, n_cols):
            v2_col = var_keys[c + 1][1]
            r_val, p_val = stats.pearsonr(data_df[v1_col], data_df[v2_col])
            r_matrix[r, c] = r_val
            p_matrix[r, c] = p_val
            
    ax.set_xlim(0, n_cols)
    ax.set_ylim(0, n_rows)
    for r in range(n_rows):
        for c in range(r, n_cols):
            val = r_matrix[r, c]
            pval = p_matrix[r, c]
            sig = '***' if pval < 0.001 else ('**' if pval < 0.01 else ('*' if pval < 0.05 else 'ns'))
            norm_val = (val + 1.0) / 2.0
            bg_color = custom_diverging(norm_val)
            rect = Rectangle((c, r), 1, 1, facecolor=bg_color, edgecolor='white', lw=1.5)
            ax.add_patch(rect)
            text_color = 'white' if (val >= 0.55 or val <= -0.6) else '#111827'
            ax.text(c + 0.5, r + 0.62, f'{val:.2f}', ha='center', va='center',
                    fontsize=11.5, fontweight='bold', color=text_color)
            ax.text(c + 0.5, r + 0.35, sig, ha='center', va='center',
                    fontsize=10.5, fontweight='bold', color=text_color)
            
    x_labels = [var_keys[i+1][0] for i in range(n_cols)]
    y_labels = [var_keys[i][0] for i in range(n_rows)]
    ax.set_xticks([i + 0.5 for i in range(n_cols)])
    ax.set_xticklabels(x_labels, rotation=45, ha='right', fontsize=10, fontweight='medium')
    ax.set_yticks([i + 0.5 for i in range(n_rows)])
    ax.set_yticklabels(y_labels, fontsize=10, fontweight='medium')
    ax.yaxis.tick_right()
    for _, spine in ax.spines.items():
        spine.set_visible(False)
    ax.tick_params(axis='both', which='both', length=0)
    ax.set_title(f'({panel_letter}) {panel_name}', fontsize=12, fontweight='bold', pad=12)

draw_staircase_on_axis(ax1, df_10, 'A', 'Hệ Thống Phân Định 10 Ngưỡng Sinh Lý')
draw_staircase_on_axis(ax2, df_5, 'B', 'Hệ Thống Phân Định 5 Ngưỡng Thương Mại')

# Shared Colorbar on Top Left
cbar_ax = fig.add_axes([0.08, 0.82, 0.16, 0.028])
norm = matplotlib.colors.Normalize(vmin=-1.0, vmax=1.0)
cb = matplotlib.colorbar.ColorbarBase(cbar_ax, cmap=custom_diverging, norm=norm, orientation='horizontal')
cb.set_ticks([-1.0, -0.5, 0.0, 0.5, 1.0])
cb.ax.set_xticklabels(['-1.0', '-0.5', '0.0', '0.5', '1.0'], fontsize=8.5)
cb.ax.set_title("Pearson's Correlation", fontsize=9.5, pad=5, fontweight='bold')
cb.outline.set_visible(False)

fig.text(0.5, 0.015, 'ns p >= 0.05; * p < 0.05; ** p < 0.01; and *** p < 0.001',
         ha='center', fontsize=10.5, style='italic', color='#374151')

plt.suptitle('ĐỐI CHUẨN TƯƠNG QUAN BẬC THANG VÀ Ý NGHĨA THỐNG KÊ (ANOVA):\nHỆ 10 NGƯỠNG ĐỘ CHÍN VS HỆ 5 NGƯỠNG THƯƠNG MẠI',
             fontsize=13, fontweight='bold', y=0.98)
plt.tight_layout(rect=[0, 0.03, 1, 0.93])

out_comparison = 'd:/NCKH/RP9_Ket_Qua_Trich_Xuat_Chi_So_Mau/RP9_So_Sanh_Tuong_Quan_Bac_Thang_10_vs_5_Nguong.png'
plt.savefig(out_comparison, dpi=300, bbox_inches='tight')
plt.close()
print(f"Generated comparison figure: {out_comparison}")

# 6. Copy all to Artifacts Directory
artifact_dir = 'C:/Users/ADMIN/.gemini/antigravity/brain/3ab82de3-1463-4977-a6fb-8eeb97129cd7'
for img_name in ['RP9_Ma_Tran_Tuong_Quan_Bac_Thang_10_Nguong.png',
                 'RP9_Ma_Tran_Tuong_Quan_Bac_Thang_5_Nguong.png',
                 'RP9_Ma_Tran_Tuong_Quan_Bac_Thang_106_Qua.png',
                 'RP9_So_Sanh_Tuong_Quan_Bac_Thang_10_vs_5_Nguong.png']:
    shutil.copy(os.path.join('d:/NCKH/RP9_Ket_Qua_Trich_Xuat_Chi_So_Mau', img_name),
                os.path.join(artifact_dir, img_name))

# 7. Update Excel Workbook with Sheet 7
excel_path = 'd:/NCKH/RP9_Ket_Qua_Trich_Xuat_Chi_So_Mau/RP9_So_Cai_Chi_So_Mau_Toan_Dien_106_Qua.xlsx'
try:
    wb = openpyxl.load_workbook(excel_path)
    sheet_title = '7. Phân Tích ANOVA 10 vs 5'
    if sheet_title in wb.sheetnames:
        del wb[sheet_title]
    ws = wb.create_sheet(sheet_title)
    
    ws.append(['BẢNG PHÂN TÍCH PHƯƠNG SAI MỘT NHÂN TỐ (ONE-WAY ANOVA): 10 NGƯỠNG VS 5 NGƯỠNG'])
    ws.cell(row=1, column=1).font = Font(name='Calibri', size=13, bold=True, color='1F4E79')
    
    hdr_font = Font(name='Calibri', size=11, bold=True, color='FFFFFF')
    hdr_fill = PatternFill(start_color='1F4E79', end_color='1F4E79', fill_type='solid')
    
    cols = list(df_anova_combined.columns)
    ws.append(cols)
    for cell in ws[ws.max_row]:
        cell.font = hdr_font
        cell.fill = hdr_fill
        cell.alignment = Alignment(horizontal='center', vertical='center')
        
    for _, row in df_anova_combined.iterrows():
        ws.append(row.tolist())
        
    for col in ws.columns:
        max_len = max(len(str(cell.value or '')) for cell in col)
        col_letter = get_column_letter(col[0].column)
        ws.column_dimensions[col_letter].width = min(max(max_len + 3, 12), 40)
        
    wb.save(excel_path)
    print("Successfully updated Excel workbook with Sheet 7!")
except Exception as e:
    print(f"Excel save note: {e}")

print("ANOVA & Staircase Heatmap Generation Finished Successfully!")
