import os
import sys
import math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

sys.stdout.reconfigure(encoding='utf-8')

# Directories
root_dir = Path(r"d:\NCKH")
out_excel_dir = root_dir / "Parameter_Ground truth & Predict"
out_excel_dir.mkdir(parents=True, exist_ok=True)

# 1. Load validated data sources
p_b1_csv = root_dir / "RP9_Ket_Qua_Moi_Cap_Nhat" / "Bang_1_Ground_Truth_106_qua.csv"
p_b2_csv = root_dir / "RP9_Ket_Qua_Moi_Cap_Nhat" / "Bang_2_Predict_Thị_Giac_May_Tinh_106_qua.csv"

df_b1_raw = pd.read_csv(p_b1_csv)
df_b2_raw = pd.read_csv(p_b2_csv)

# Ripeness 10-bin order
order_10 = ['0-10', '10-20', '20-30', '30-40', '40-50', '50-60', '60-70', '70-80', '80-90', '90-100']

# Sort both datasets: Category order, then Fruit_ID ascending
df_b1_raw['cat'] = pd.Categorical(df_b1_raw['Ngưỡng_10_Lớp'], categories=order_10, ordered=True)
df_b1_sorted = df_b1_raw.sort_values(['cat', 'Fruit_ID']).reset_index(drop=True)

df_b2_raw['cat'] = pd.Categorical(df_b2_raw['Ngưỡng_10_Lớp'], categories=order_10, ordered=True)
df_b2_sorted = df_b2_raw.sort_values(['cat', 'Fruit_ID']).reset_index(drop=True)

# Format Table 1: Remove STT, remove CR_Predict (mm)
cols_t1 = ['Fruit_ID', 'Ngưỡng_10_Lớp', 'Ngưỡng_5_Lớp', 'CR_GroundTruth (mm)', 'Height_GroundTruth (mm)', 'Volume_GroundTruth (mL)']
df_t1 = df_b1_sorted[cols_t1].copy()

# Format Table 2: Remove STT
cols_t2 = ['Fruit_ID', 'Ngưỡng_10_Lớp', 'Ngưỡng_5_Lớp', 'Ảnh_Đo_Chiều_Cao_Cuống_Nhụy', 'CR_Predict (mm)', 'Height_Predict (mm)', 'Volume_Predict (mL)']
df_t2 = df_b2_sorted[cols_t2].copy()

# Table 3: Scientific correlation statistics
corr_rows = []
for p_name, gt_col, pred_col, unit in [
    ('Chiều rộng (CR)', 'CR_GroundTruth (mm)', 'CR_Predict (mm)', 'mm'),
    ('Chiều cao (Height)', 'Height_GroundTruth (mm)', 'Height_Predict (mm)', 'mm'),
    ('Thể tích (Volume)', 'Volume_GroundTruth (mL)', 'Volume_Predict (mL)', 'mL')
]:
    diff = df_t2[pred_col] - df_t1[gt_col]
    mae = np.mean(np.abs(diff))
    rmse = np.sqrt(np.mean(diff**2))
    mape = np.mean(np.abs(diff / df_t1[gt_col])) * 100.0
    r, p_val = stats.pearsonr(df_t2[pred_col], df_t1[gt_col])
    corr_rows.append({
        'Thông số Hình thái học': p_name,
        'Đơn vị': unit,
        'Ground Truth (Mean ± Std)': f"{df_t1[gt_col].mean():.2f} ± {df_t1[gt_col].std():.2f}",
        'Dự đoán CV (Mean ± Std)': f"{df_t2[pred_col].mean():.2f} ± {df_t2[pred_col].std():.2f}",
        'Hệ số Pearson r': round(r, 4),
        'Hệ số Xác định R²': round(r**2, 4),
        'p-value': f"{p_val:.2e}",
        'Sai số Tuyệt đối MAE': round(mae, 2),
        'Sai số Toàn phương RMSE': round(rmse, 2),
        'Sai số Tương đối MAPE (%)': f"{mape:.2f}%"
    })
df_t3 = pd.DataFrame(corr_rows)

print("=== TABLE 1 SHAPE & HEAD ===")
print(df_t1.shape)
print(df_t1.head(3))

print("\n=== TABLE 2 SHAPE & HEAD ===")
print(df_t2.shape)
print(df_t2.head(3))

print("\n=== TABLE 3 CORRELATION ===")
print(df_t3.to_string())

# Helper function to style Excel workbooks with professional look
def save_styled_excel(df, file_path, sheet_name, title_header):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = sheet_name
    ws.views.sheetView[0].showGridLines = True
    
    # Fonts & Fills
    header_fill = PatternFill(start_color="1F497D", end_color="1F497D", fill_type="solid") # Navy blue
    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    data_font = Font(name="Calibri", size=11)
    bold_font = Font(name="Calibri", size=11, bold=True)
    
    thin_side = Side(border_style="thin", color="D9D9D9")
    thick_bottom = Side(border_style="medium", color="1F497D")
    border_data = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)
    border_header = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thick_bottom)
    
    # Write header
    headers = list(df.columns)
    ws.append(headers)
    
    for col_idx, col_name in enumerate(headers, 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = border_header
    ws.row_dimensions[1].height = 28
    
    # Write data
    for r_idx, row in df.iterrows():
        row_vals = list(row)
        ws.append(row_vals)
        cur_row = r_idx + 2
        ws.row_dimensions[cur_row].height = 20
        
        # Zebra striping
        row_fill = PatternFill(start_color="F2F5F9", end_color="F2F5F9", fill_type="solid") if r_idx % 2 == 1 else PatternFill(fill_type=None)
        
        for col_idx, val in enumerate(row_vals, 1):
            cell = ws.cell(row=cur_row, column=col_idx)
            cell.font = data_font
            cell.border = border_data
            if row_fill.fill_type:
                cell.fill = row_fill
            
            # Alignments & Formats
            col_name = headers[col_idx - 1]
            if isinstance(val, (int, np.integer)):
                cell.alignment = Alignment(horizontal="center", vertical="center")
            elif isinstance(val, (float, np.floating)):
                cell.alignment = Alignment(horizontal="right", vertical="center")
                cell.number_format = "0.00"
            elif any(k in col_name for k in ['Fruit_ID', 'Ngưỡng', 'Ảnh']):
                cell.alignment = Alignment(horizontal="center", vertical="center")
            else:
                cell.alignment = Alignment(horizontal="left", vertical="center")
                
    # Auto-fit column widths
    for col_idx, col_name in enumerate(headers, 1):
        col_letter = get_column_letter(col_idx)
        max_len = max(len(str(col_name)), max(len(str(val)) for val in df[col_name])) + 4
        ws.column_dimensions[col_letter].width = max(max_len, 14)
        
    wb.save(file_path)
    print(f"✓ Saved styled Excel: {file_path}")

# Save Table 1 & Table 2
t1_path = out_excel_dir / "Bang_1_Ground_Truth_106_qua.xlsx"
t2_path = out_excel_dir / "Bang_2_Predict_Thị_Giac_May_Tinh_106_qua.xlsx"
t3_path = out_excel_dir / "Bang_3_Tương_Quan_GroundTruth_vs_Predict.xlsx"

save_styled_excel(df_t1, t1_path, "Bang_1_Ground_Truth_106_qua", "BẢNG 1: THÔNG SỐ GROUND TRUTH 106 QUẢ CHANH DÂY")
save_styled_excel(df_t2, t2_path, "Bang_2_Predict_Thị_Giac_May_Tin", "BẢNG 2: THÔNG SỐ DỰ ĐOÁN THỊ GIÁC MÁY TÍNH 106 QUẢ")
save_styled_excel(df_t3, t3_path, "Bang_3_Tương_Quan_GT_vs_Predict", "BẢNG 3: ĐỐI SÁNH TƯƠNG QUAN KHOA HỌC GROUND TRUTH VS PREDICT")

# Also save CSV copies for convenience
df_t1.to_csv(out_excel_dir / "Bang_1_Ground_Truth_106_qua.csv", index=False, encoding="utf-8-sig")
df_t2.to_csv(out_excel_dir / "Bang_2_Predict_Thị_Giac_May_Tinh_106_qua.csv", index=False, encoding="utf-8-sig")
df_t3.to_csv(out_excel_dir / "Bang_3_Tương_Quan_GroundTruth_vs_Predict.csv", index=False, encoding="utf-8-sig")
print("✓ Saved all CSV copies!")
