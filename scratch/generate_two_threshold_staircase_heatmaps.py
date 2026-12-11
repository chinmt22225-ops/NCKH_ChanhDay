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

print("Starting Generation of 2 Separate Staircase Heatmaps with All 5 Variables on Both Axes...")

# 1. Load Data
csv_path = 'd:/NCKH/RP9_Ket_Qua_Trich_Xuat_Chi_So_Mau/RP9_Tong_Hop_Chi_So_Mau_106_Qua_Kem_Dien_Tich.csv'
if not os.path.exists(csv_path):
    csv_path = 'd:/NCKH/RP9_Ket_Qua_Trich_Xuat_Chi_So_Mau/RP9_Tong_Hop_Chi_So_Mau_106_Qua.csv'

df = pd.read_csv(csv_path)

# Map 5-class names to clean standard format (0-20%, 20-40%, ..., 80-100%)
map_5 = {
    '0-20% (Xanh)': '0-20%',
    '20-40% (Ửng tím)': '20-40%',
    '40-60% (Nửa chín)': '40-60%',
    '60-80% (Chín tới)': '60-80%',
    '80-100% (Chín muồi)': '80-100%'
}
df['Group_5'] = df['Phan_Lop_Name_5'].map(map_5)
df['Group_10'] = df['Phan_Lop_Name_10']

# 5 Target Variables - Exactly as requested
features = [
    ('Chiều rộng CR (mm)', 'Chieu_Rong_CR_mm_mean'),
    ('Chiều cao Height (mm)', 'Chieu_Cao_Height_mm_mean'),
    ('Thể tích Volume (mL)', 'The_Tich_Volume_mL_mean'),
    ('Diện tích bề mặt (cm²)', 'Dien_Tich_Be_Mat (cm²)'),
    ('Chỉ số màu CCI', 'Fruit_Color_Index_CCI_mean')
]

# 2. ANOVA Calculations
def compute_comprehensive_anova(group_col, group_name):
    records = []
    groups = [g for _, g in df.groupby(group_col)]
    k = len(groups)
    N = len(df)
    
    for label, col in features:
        samples = [g[col].dropna().values for g in groups]
        f_stat, p_val = stats.f_oneway(*samples)
        
        all_vals = df[col].dropna().values
        gm = np.mean(all_vals)
        ss_b = sum(len(s) * (np.mean(s) - gm)**2 for s in samples)
        ss_t = sum((x - gm)**2 for x in all_vals)
        ss_w = ss_t - ss_b
        
        df_b = k - 1
        df_w = N - k
        ms_b = ss_b / df_b if df_b > 0 else 0
        ms_w = ss_w / df_w if df_w > 0 else 0
        eta_sq = ss_b / ss_t if ss_t > 0 else 0
        
        sig = '***' if p_val < 0.001 else ('**' if p_val < 0.01 else ('*' if p_val < 0.05 else 'ns'))
        
        records.append({
            'Hệ Thống': group_name,
            'Đặc Trưng': label,
            'Số Nhóm (k)': k,
            'F-Statistic': round(f_stat, 4),
            'p-value': f'{p_val:.2e}',
            'Eta-Squared (η²)': round(eta_sq, 4),
            'df (Between, Within)': f'({df_b}, {df_w})',
            'MS Between': round(ms_b, 2),
            'MS Within': round(ms_w, 2),
            'Mức Ý Nghĩa': sig
        })
    return pd.DataFrame(records)

df_anova_10 = compute_comprehensive_anova('Group_10', '10 Ngưỡng (0-10, ..., 90-100%)')
df_anova_5 = compute_comprehensive_anova('Group_5', '5 Ngưỡng (0-20, ..., 80-100%)')
df_anova_master = pd.concat([df_anova_10, df_anova_5], ignore_index=True)

anova_out_csv = 'd:/NCKH/RP9_Ket_Qua_Trich_Xuat_Chi_So_Mau/RP9_Bang_So_Sanh_ANOVA_10_vs_5_Nguong.csv'
df_anova_master.to_csv(anova_out_csv, index=False, encoding='utf-8-sig')
print(f"Saved ANOVA Master CSV: {anova_out_csv}")

# Group Means and Standard Deviations
mean_10_df = df.groupby('Group_10')[[f[1] for f in features]].agg(['mean', 'std']).round(2)
mean_5_df = df.groupby('Group_5')[[f[1] for f in features]].agg(['mean', 'std']).round(2)

# 3. Custom Colormap matching sample image perfectly
colors = [
    (0.00, '#e53935'), # Red (-1.0)
    (0.25, '#fb8c00'), # Orange/peach (-0.5)
    (0.50, '#ffffff'), # White (0.0)
    (0.70, '#9fa8da'), # Lavender (+0.4)
    (0.85, '#5c6bc0'), # Slate blue (+0.7)
    (1.00, '#283593')  # Deep royal blue (+1.0)
]
custom_diverging = LinearSegmentedColormap.from_list('CustomDiverging', [(pos, col) for pos, col in colors])

# 4. Function to render 5x5 Staircase Triangular Heatmap with ALL 5 variables on both axes
def generate_staircase_5x5(data_df, title_main, out_file):
    n = len(features) # 5 variables
    
    # Compute 5x5 correlation and p-values
    r_mat = np.zeros((n, n))
    p_mat = np.zeros((n, n))
    
    for i in range(n):
        c1 = features[i][1]
        for j in range(n):
            c2 = features[j][1]
            if i == j:
                r_mat[i, j] = 1.00
                p_mat[i, j] = 0.00
            else:
                r_val, p_val = stats.pearsonr(data_df[c1], data_df[c2])
                r_mat[i, j] = r_val
                p_mat[i, j] = p_val
                
    fig, ax = plt.subplots(figsize=(9.2, 9.2), dpi=300)
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')
    
    ax.set_xlim(0, n)
    ax.set_ylim(0, n)
    
    # Draw staircase lower-right triangle: row r from 0 to n-1, col c from r to n-1
    for r in range(n):
        for c in range(r, n):
            val = r_mat[r, c]
            pval = p_mat[r, c]
            
            if r == c:
                sig = '***'
                bg_color = custom_diverging(1.0) # Deep Blue for 1.00
                text_color = 'white'
                val_str = '1.00'
            else:
                sig = '***' if pval < 0.001 else ('**' if pval < 0.01 else ('*' if pval < 0.05 else 'ns'))
                norm_val = (val + 1.0) / 2.0
                bg_color = custom_diverging(norm_val)
                text_color = 'white' if (val >= 0.55 or val <= -0.6) else '#111827'
                val_str = f'{val:.2f}'
                
            rect = Rectangle((c, r), 1, 1, facecolor=bg_color, edgecolor='white', lw=1.8)
            ax.add_patch(rect)
            
            ax.text(c + 0.5, r + 0.62, val_str, ha='center', va='center',
                    fontsize=12.5, fontweight='bold', color=text_color)
            ax.text(c + 0.5, r + 0.35, sig, ha='center', va='center',
                    fontsize=11.5, fontweight='bold', color=text_color)
            
    # Labels for all 5 variables on both axes
    var_labels = [f[0] for f in features]
    
    ax.set_xticks([i + 0.5 for i in range(n)])
    ax.set_xticklabels(var_labels, rotation=45, ha='right', fontsize=11, fontweight='medium', color='#111827')
    
    ax.set_yticks([i + 0.5 for i in range(n)])
    ax.set_yticklabels(var_labels, fontsize=11, fontweight='medium', color='#111827')
    ax.yaxis.tick_right()
    
    for _, spine in ax.spines.items():
        spine.set_visible(False)
    ax.tick_params(axis='both', which='both', length=0)
    
    # Horizontal Colorbar at Top-Left
    cbar_ax = fig.add_axes([0.10, 0.81, 0.25, 0.028])
    norm = matplotlib.colors.Normalize(vmin=-1.0, vmax=1.0)
    cb = matplotlib.colorbar.ColorbarBase(cbar_ax, cmap=custom_diverging, norm=norm, orientation='horizontal')
    cb.set_ticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    cb.ax.set_xticklabels(['-1.0', '-0.5', '0.0', '0.5', '1.0'], fontsize=9.5)
    cb.ax.set_title("Pearson's Correlation", fontsize=11, pad=6, fontweight='bold', color='#111827')
    cb.outline.set_visible(False)
    
    # Footnote
    fig.text(0.5, 0.015, 'ns p >= 0.05; * p < 0.05; ** p < 0.01; and *** p < 0.001',
             ha='center', fontsize=10.5, style='italic', color='#374151')
    
    plt.suptitle(title_main, fontsize=13.5, fontweight='bold', y=0.98, color='#0f172a')
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.94])
    plt.savefig(out_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Generated: {out_file}")

# 5. Generate the 2 Separate Images as requested:
# IMAGE 1: Hệ 10 Ngưỡng (0-10, 10-20, ..., 90-100)
df_10_mean = df.groupby('Group_10')[[f[1] for f in features]].mean().reset_index()
out_img_10 = 'd:/NCKH/RP9_Ket_Qua_Trich_Xuat_Chi_So_Mau/RP9_Ma_Tran_Tuong_Quan_Bac_Thang_He_10_Nguong_Du_5_Truc.png'
generate_staircase_5x5(df_10_mean, 'MA TRẬN TƯƠNG QUAN BẬC THANG HỆ 10 NGƯỠNG ĐỘ CHÍN (0-10% ĐẾN 90-100%)\n(Đầy đủ 5 Đặc trưng trên Trục Hoành và Trục Tung)', out_img_10)

# IMAGE 2: Hệ 5 Ngưỡng (0-20, 20-40, ..., 80-100)
df_5_mean = df.groupby('Group_5')[[f[1] for f in features]].mean().reset_index()
out_img_5 = 'd:/NCKH/RP9_Ket_Qua_Trich_Xuat_Chi_So_Mau/RP9_Tuong_Quan_Bac_Thang_He_5_Nguong_Du_5_Truc.png'
generate_staircase_5x5(df_5_mean, 'MA TRẬN TƯƠNG QUAN BẬC THANG HỆ 5 NGƯỠNG THƯƠNG MẠI (0-20% ĐẾN 80-100%)\n(Đầy đủ 5 Đặc trưng trên Trục Hoành và Trục Tung)', out_img_5)

# Copy to Artifacts
artifact_dir = 'C:/Users/ADMIN/.gemini/antigravity/brain/3ab82de3-1463-4977-a6fb-8eeb97129cd7'
shutil.copy(out_img_10, os.path.join(artifact_dir, 'RP9_Ma_Tran_Tuong_Quan_Bac_Thang_He_10_Nguong_Du_5_Truc.png'))
shutil.copy(out_img_5, os.path.join(artifact_dir, 'RP9_Tuong_Quan_Bac_Thang_He_5_Nguong_Du_5_Truc.png'))

# 6. Update Master Excel Workbook with Dedicated Sheet
excel_path = 'd:/NCKH/RP9_Ket_Qua_Trich_Xuat_Chi_So_Mau/RP9_So_Cai_Chi_So_Mau_Toan_Dien_106_Qua.xlsx'
try:
    wb = openpyxl.load_workbook(excel_path)
    sheet_title = '7. ANOVA 10 vs 5 Ngưỡng'
    if sheet_title in wb.sheetnames:
        del wb[sheet_title]
    ws = wb.create_sheet(sheet_title)
    
    ws.append(['BẢNG SO SÁNH PHÂN TÍCH PHƯƠNG SAI (ONE-WAY ANOVA): 10 NGƯỠNG VS 5 NGƯỠNG'])
    ws.cell(row=1, column=1).font = Font(name='Calibri', size=13, bold=True, color='1F4E79')
    
    hdr_font = Font(name='Calibri', size=11, bold=True, color='FFFFFF')
    hdr_fill = PatternFill(start_color='1F4E79', end_color='1F4E79', fill_type='solid')
    
    cols = list(df_anova_master.columns)
    ws.append(cols)
    for cell in ws[ws.max_row]:
        cell.font = hdr_font
        cell.fill = hdr_fill
        cell.alignment = Alignment(horizontal='center', vertical='center')
        
    for _, row in df_anova_master.iterrows():
        ws.append(row.tolist())
        
    for col in ws.columns:
        max_len = max(len(str(cell.value or '')) for cell in col)
        col_letter = get_column_letter(col[0].column)
        ws.column_dimensions[col_letter].width = min(max(max_len + 3, 12), 40)
        
    wb.save(excel_path)
    print("Successfully updated Excel workbook with ANOVA sheet!")
except Exception as e:
    print(f"Excel note: {e}")

print("All tasks completed successfully!")
