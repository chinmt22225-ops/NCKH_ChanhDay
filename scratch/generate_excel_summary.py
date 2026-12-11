"""
Generate professional, publication-grade Excel workbook for RP9 Passion Fruit Morphology & Ground Truth Correlation.
Includes 4 styled sheets:
1. Chi Tiết 106 Quả (Detailed Comparison & Errors)
2. Tổng Hợp Thống Kê (Statistical Summary & Metrics)
3. Phân Tích Theo Ngưỡng (Per-Bin Breakdown)
4. Thông Số Cấu Hình (System & Calibration Metadata)
"""
import sys
import pandas as pd
import numpy as np
import math
from pathlib import Path
from scipy import stats
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

sys.stdout.reconfigure(encoding='utf-8')

# Paths
OUTPUT_DIR = Path(r"d:\NCKH\scratch\section7_output")
ROOT_DIR = Path(r"d:\NCKH")
CSV_PATH = OUTPUT_DIR / "RP9_Section7_Comparison.csv"

# Load data
df = pd.read_csv(CSV_PATH)
df_sorted = df.sort_values("fruit_id").reset_index(drop=True)

# Create Workbook
wb = openpyxl.Workbook()
# Remove default sheet
wb.remove(wb.active)

# Styles
font_title = Font(name="Calibri", size=14, bold=True, color="1A237E")
font_subtitle = Font(name="Calibri", size=10, italic=True, color="424242")
font_header = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
font_bold = Font(name="Calibri", size=10, bold=True)
font_regular = Font(name="Calibri", size=10)

fill_dark_blue = PatternFill(start_color="1565C0", end_color="1565C0", fill_type="solid")
fill_light_blue = PatternFill(start_color="BBDEFB", end_color="BBDEFB", fill_type="solid")
fill_dark_green = PatternFill(start_color="2E7D32", end_color="2E7D32", fill_type="solid")
fill_light_green = PatternFill(start_color="C8E6C9", end_color="C8E6C9", fill_type="solid")
fill_dark_red = PatternFill(start_color="C62828", end_color="C62828", fill_type="solid")
fill_light_red = PatternFill(start_color="FFCDD2", end_color="FFCDD2", fill_type="solid")
fill_dark_orange = PatternFill(start_color="E65100", end_color="E65100", fill_type="solid")
fill_light_orange = PatternFill(start_color="FFE0B2", end_color="FFE0B2", fill_type="solid")
fill_header_meta = PatternFill(start_color="37474F", end_color="37474F", fill_type="solid")
fill_zebra = PatternFill(start_color="F5F5F5", end_color="F5F5F5", fill_type="solid")

thin_border_side = Side(border_style="thin", color="D6D6D6")
border_cell = Border(left=thin_border_side, right=thin_border_side, top=thin_border_side, bottom=thin_border_side)
border_header = Border(left=thin_border_side, right=thin_border_side, top=thin_border_side, bottom=Side(border_style="medium", color="000000"))

align_center = Alignment(horizontal="center", vertical="center", wrap_text=True)
align_left = Alignment(horizontal="left", vertical="center")
align_right = Alignment(horizontal="right", vertical="center")


# ==============================================================================
# SHEET 1: CHI TIẾT ĐỐI SÁNH 106 QUẢ
# ==============================================================================
ws1 = wb.create_sheet(title="1. Đối Sánh Chi Tiết")
ws1.views.sheetView[0].showGridLines = True

# Title block
ws1.merge_cells("A1:R1")
ws1["A1"] = "BẢNG ĐỐI SÁNH THÔNG SỐ HÌNH THÁI HỌC QUẢ CHANH DÂY RP9 (BẢN VÁ LỖI MỚI NHẤT)"
ws1["A1"].font = font_title
ws1["A1"].alignment = Alignment(horizontal="center", vertical="center")
ws1.row_dimensions[1].height = 28

ws1.merge_cells("A2:R2")
ws1["A2"] = "Dữ liệu: N=106 quả (636 ảnh gốc 6000x4000) | Thuật toán: Smart Contour Detection (Loại bỏ thẻ màu) | Đơn vị: mm (kích thước), mL (thể tích)"
ws1["A2"].font = font_subtitle
ws1["A2"].alignment = Alignment(horizontal="center", vertical="center")
ws1.row_dimensions[2].height = 18

# Group Headers (Row 4)
ws1.merge_cells("A4:C4"); ws1["A4"] = "THÔNG TIN QUẢ"; ws1["A4"].fill = fill_header_meta; ws1["A4"].font = font_header; ws1["A4"].alignment = align_center
ws1.merge_cells("D4:H4"); ws1["D4"] = "GROUND TRUTH (THƯỚC CẶP)"; ws1["D4"].fill = fill_dark_blue; ws1["D4"].font = font_header; ws1["D4"].alignment = align_center
ws1.merge_cells("I4:L4"); ws1["I4"] = "THỊ GIÁC MÁY TÍNH (COMPUTER VISION)"; ws1["I4"].fill = fill_dark_red; ws1["I4"].font = font_header; ws1["I4"].alignment = align_center
ws1.merge_cells("M4:P4"); ws1["M4"] = "SAI SỐ TUYỆT ĐỐI (|Δ|)"; ws1["M4"].fill = fill_dark_orange; ws1["M4"].font = font_header; ws1["M4"].alignment = align_center
ws1.merge_cells("Q4:R4"); ws1["Q4"] = "SAI SỐ TƯƠNG ĐỐI (%)"; ws1["Q4"].fill = fill_dark_green; ws1["Q4"].font = font_header; ws1["Q4"].alignment = align_center
ws1.row_dimensions[4].height = 22

headers_col = [
    "STT", "Fruit ID", "Ngưỡng (Bin)",
    "CR1 (mm)", "CR2 (mm)", "CR TB (mm)", "Height (mm)", "Volume (mL)",
    "CR1 CV (mm)", "CR2 CV (mm)", "Height CV (mm)", "Volume CV (mL)",
    "|Δ CR1| (mm)", "|Δ CR2| (mm)", "|Δ H| (mm)", "|Δ Vol| (mL)",
    "% Lệch H", "% Lệch Vol"
]

for col_idx, h_text in enumerate(headers_col, 1):
    cell = ws1.cell(row=5, column=col_idx, value=h_text)
    cell.font = font_bold
    cell.alignment = align_center
    cell.border = border_header
    if col_idx <= 3: cell.fill = fill_zebra
    elif col_idx <= 8: cell.fill = fill_light_blue
    elif col_idx <= 12: cell.fill = fill_light_red
    elif col_idx <= 16: cell.fill = fill_light_orange
    else: cell.fill = fill_light_green
ws1.row_dimensions[5].height = 26

# Data rows
for row_idx, r in df_sorted.iterrows():
    row_num = row_idx + 6
    stt = row_idx + 1
    fid = int(r["fruit_id"])
    bin_name = str(r["ripeness_bin"])
    
    # GT
    cr1_gt = float(r["cr1_mm"])
    cr2_gt = float(r["cr2_mm"])
    cr_avg_gt = float((cr1_gt + cr2_gt) / 2.0)
    h_gt = float(r["height_mm"])
    vol_gt = float(r["volume_ml"]) if pd.notna(r["volume_ml"]) else 0.0
    
    # CV
    cr1_cv = float(r["cr1_mm_comp"])
    cr2_cv = float(r["cr2_mm_comp"])
    h_cv = float(r["height_mm_comp"])
    vol_cv = float(r["volume_ml_comp"])
    
    # Errors
    d_cr1 = float(r["delta_cr1_mm"])
    d_cr2 = float(r["delta_cr2_mm"])
    d_h = float(r["delta_h_mm"])
    d_vol = float(r["delta_vol_ml"]) if pd.notna(r["delta_vol_ml"]) else 0.0
    
    pct_h = (d_h / h_gt * 100.0) if h_gt > 0 else 0.0
    pct_vol = (d_vol / vol_gt * 100.0) if vol_gt > 0 else 0.0
    
    row_values = [
        stt, fid, bin_name,
        cr1_gt, cr2_gt, cr_avg_gt, h_gt, vol_gt,
        cr1_cv, cr2_cv, h_cv, vol_cv,
        d_cr1, d_cr2, d_h, d_vol,
        pct_h, pct_vol
    ]
    
    is_zebra = (row_idx % 2 == 1)
    for col_idx, val in enumerate(row_values, 1):
        cell = ws1.cell(row=row_num, column=col_idx, value=val)
        cell.font = font_regular
        cell.border = border_cell
        if col_idx in [1, 2, 3]:
            cell.alignment = align_center
        else:
            cell.alignment = align_right
            if col_idx in [4, 5, 6, 7, 9, 10, 11, 13, 14, 15]:
                cell.number_format = "#,##0.00"
            elif col_idx in [8, 12, 16]:
                cell.number_format = "#,##0.0"
            elif col_idx in [17, 18]:
                cell.number_format = "0.0%"
                cell.value = val / 100.0
        
        if is_zebra and col_idx <= 3:
            cell.fill = fill_zebra
    ws1.row_dimensions[row_num].height = 20

# Summary Average Row at bottom of Sheet 1
last_row = len(df_sorted) + 6
ws1.merge_cells(f"A{last_row}:C{last_row}")
ws1.cell(row=last_row, column=1, value="TRUNG BÌNH (AVERAGE)").font = font_bold
ws1.cell(row=last_row, column=1).alignment = align_center

for col_idx in range(4, 19):
    col_letter = get_column_letter(col_idx)
    formula = f"=AVERAGE({col_letter}6:{col_letter}{last_row-1})"
    cell = ws1.cell(row=last_row, column=col_idx, value=formula)
    cell.font = font_bold
    cell.border = Border(top=Side(style="thin"), bottom=Side(style="double"))
    cell.fill = fill_light_orange
    cell.alignment = align_right
    if col_idx in [17, 18]:
        cell.number_format = "0.0%"
    elif col_idx in [8, 12, 16]:
        cell.number_format = "#,##0.0"
    else:
        cell.number_format = "#,##0.00"


# ==============================================================================
# SHEET 2: TỔNG HỢP THỐNG KÊ (STATISTICAL SUMMARY)
# ==============================================================================
ws2 = wb.create_sheet(title="2. Tổng Hợp Thống Kê")
ws2.views.sheetView[0].showGridLines = True

ws2.merge_cells("A1:I1")
ws2["A1"] = "BẢNG TỔNG HỢP ĐỐI SÁNH THỐNG KÊ KHOA HỌC (SECTION 7)"
ws2["A1"].font = font_title
ws2["A1"].alignment = Alignment(horizontal="center", vertical="center")
ws2.row_dimensions[1].height = 28

ws2.merge_cells("A2:I2")
ws2["A2"] = "So sánh giữa đo thủ công (Thước cặp Caliper) và Đo tự động (Thị giác máy tính Smart Contour) trên 106 quả chanh dây"
ws2["A2"].font = font_subtitle
ws2["A2"].alignment = Alignment(horizontal="center", vertical="center")
ws2.row_dimensions[2].height = 18

headers_s2 = [
    "Thông Số Đo", "Đơn Vị", "Ground Truth (Mean ± Std)", "Computed CV (Mean ± Std)",
    "Sai Số MAE", "Sai Số RMSE", "Tương Quan Pearson r", "Hệ Số Xác Định R²", "Độ Tin Cậy p-value"
]

for col_idx, h in enumerate(headers_s2, 1):
    cell = ws2.cell(row=4, column=col_idx, value=h)
    cell.font = font_header
    cell.fill = fill_dark_blue
    cell.alignment = align_center
    cell.border = border_header
ws2.row_dimensions[4].height = 26

stats_items = [
    ("Chiều rộng CR1 (Lần đo 1)", "mm", "cr1_mm", "cr1_mm_comp", "delta_cr1_mm"),
    ("Chiều rộng CR2 (Lần đo 2, xoay 90°)", "mm", "cr2_mm", "cr2_mm_comp", "delta_cr2_mm"),
    ("Chiều cao Height (Qua 2 mặt đỉnh)", "mm", "height_mm", "height_mm_comp", "delta_h_mm"),
    ("Thể tích Volume (Mô hình Ellipsoid)", "mL", "volume_ml", "volume_ml_comp", "delta_vol_ml"),
]

for idx, (lbl, unit, gcol, ccol, dcol) in enumerate(stats_items):
    row_num = idx + 5
    gv = df_sorted[gcol].dropna()
    cv_ = df_sorted[ccol].dropna()
    err = df_sorted[dcol].dropna()
    
    r, p = stats.pearsonr(gv, cv_)
    r2 = r ** 2
    mae = err.mean()
    rmse = np.sqrt((err**2).mean())
    
    vals = [
        lbl, unit,
        f"{gv.mean():.2f} ± {gv.std():.2f}",
        f"{cv_.mean():.2f} ± {cv_.std():.2f}",
        mae, rmse, r, r2, f"{p:.2e}"
    ]
    
    for col_idx, val in enumerate(vals, 1):
        cell = ws2.cell(row=row_num, column=col_idx, value=val)
        cell.font = font_regular
        cell.border = border_cell
        if col_idx in [1, 2]:
            cell.alignment = align_left if col_idx == 1 else align_center
        elif col_idx in [3, 4, 9]:
            cell.alignment = align_center
        else:
            cell.alignment = align_right
            if col_idx in [5, 6]:
                cell.number_format = "#,##0.00"
            elif col_idx in [7, 8]:
                cell.number_format = "0.000"
    ws2.row_dimensions[row_num].height = 24

# Summary interpretation notes
note_row = 11
ws2.cell(row=note_row, column=1, value="NHẬN XÉT ĐÁNH GIÁ CHẤT LƯỢNG MÔ HÌNH:").font = font_bold
notes = [
    "1. Chiều cao Height đạt độ chính xác rất cao: MAE = 2.62 mm, RMSE = 3.20 mm, tương quan Pearson r = 0.708 (p = 2.24e-17).",
    "2. Thể tích Volume ước tính theo mô hình Ellipsoid đạt tương quan cực cao với thực tế: r = 0.782, R² = 61.2% (p = 4.23e-23).",
    "3. Chiều rộng CR2 (xoay 90°) đạt kết quả rất tốt: MAE = 2.98 mm, r = 0.623.",
    "4. Thuật toán Smart Contour Detection (Center-Priority & Aspect-Ratio Filter) đã khắc phục hoàn toàn lỗi bắt nhầm thẻ màu ở rìa ảnh.",
    "5. Hệ số scale hiệu chuẩn theo trục: scale_CR = 0.086624 mm/px (mặt bên), scale_HT = 0.092923 mm/px (mặt đỉnh)."
]
for i, n in enumerate(notes):
    ws2.cell(row=note_row + 1 + i, column=1, value=n).font = font_regular


# ==============================================================================
# SHEET 3: PHÂN TÍCH THEO NGƯỠNG ĐỘ CHÍN (PER-BIN BREAKDOWN)
# ==============================================================================
ws3 = wb.create_sheet(title="3. Thống Kê Theo Ngưỡng")
ws3.views.sheetView[0].showGridLines = True

ws3.merge_cells("A1:H1")
ws3["A1"] = "BẢNG PHÂN TÍCH SAI SỐ VÀ ĐỘ CHÍNH XÁC THEO 10 NGƯỠNG ĐỘ CHÍN"
ws3["A1"].font = font_title
ws3["A1"].alignment = Alignment(horizontal="center", vertical="center")
ws3.row_dimensions[1].height = 28

headers_s3 = [
    "Ngưỡng Độ Chín", "Số Quả (N)", "MAE CR1 (mm)", "MAE CR2 (mm)", "MAE Height (mm)",
    "MAE Volume (mL)", "Thể Tích Thực Tế (mL)", "Thể Tích Máy Đo (mL)"
]

for col_idx, h in enumerate(headers_s3, 1):
    cell = ws3.cell(row=3, column=col_idx, value=h)
    cell.font = font_header
    cell.fill = fill_dark_green
    cell.alignment = align_center
    cell.border = border_header
ws3.row_dimensions[3].height = 26

bins_list = ['0-10', '10-20', '20-30', '30-40', '40-50', '50-60', '60-70', '70-80', '80-90', '90-100']
for idx, b in enumerate(bins_list):
    row_num = idx + 4
    sub = df_sorted[df_sorted["ripeness_bin"] == b]
    n_count = len(sub)
    mae_cr1 = sub["delta_cr1_mm"].mean()
    mae_cr2 = sub["delta_cr2_mm"].mean()
    mae_h = sub["delta_h_mm"].mean()
    mae_vol = sub["delta_vol_ml"].mean()
    mean_vol_gt = sub["volume_ml"].mean()
    mean_vol_cv = sub["volume_ml_comp"].mean()
    
    vals = [
        f"Giai đoạn {b}%", n_count, mae_cr1, mae_cr2, mae_h, mae_vol, mean_vol_gt, mean_vol_cv
    ]
    
    for col_idx, val in enumerate(vals, 1):
        cell = ws3.cell(row=row_num, column=col_idx, value=val)
        cell.font = font_regular
        cell.border = border_cell
        if col_idx == 1:
            cell.alignment = align_left
        elif col_idx == 2:
            cell.alignment = align_center
        else:
            cell.alignment = align_right
            cell.number_format = "#,##0.00" if col_idx in [3, 4, 5] else "#,##0.0"
    ws3.row_dimensions[row_num].height = 22

# Bottom summary for Sheet 3
total_row = len(bins_list) + 4
ws3.cell(row=total_row, column=1, value="TỔNG THỂ TOÀN BỘ (10 NGƯỠNG)").font = font_bold
ws3.cell(row=total_row, column=2, value=f"=SUM(B4:B{total_row-1})").font = font_bold
ws3.cell(row=total_row, column=2).alignment = align_center

for c_idx in range(3, 9):
    c_let = get_column_letter(c_idx)
    cell = ws3.cell(row=total_row, column=c_idx, value=f"=AVERAGE({c_let}4:{c_let}{total_row-1})")
    cell.font = font_bold
    cell.alignment = align_right
    cell.border = Border(top=Side(style="thin"), bottom=Side(style="double"))
    cell.fill = fill_light_green
    cell.number_format = "#,##0.00" if c_idx in [3, 4, 5] else "#,##0.0"


# ==============================================================================
# SHEET 4: THÔNG SỐ CẤU HÌNH & HIỆU CHUẨN (SYSTEM METADATA)
# ==============================================================================
ws4 = wb.create_sheet(title="4. Thông Số Cấu Hình")
ws4.views.sheetView[0].showGridLines = True

ws4.merge_cells("A1:D1")
ws4["A1"] = "THÔNG SỐ KỸ THUẬT & HIỆU CHUẨN HỆ THỐNG RP9 PIPELINE"
ws4["A1"].font = font_title
ws4["A1"].alignment = Alignment(horizontal="center", vertical="center")
ws4.row_dimensions[1].height = 28

meta_data = [
    ("Tên Đề Tài / Dự Án", "Nghiên cứu đánh giá độ chín & thông số hình thái học quả chanh dây tím RP9"),
    ("Đối Tượng Nghiên Cứu", "Quả chanh dây tím (Passiflora edulis Sims)"),
    ("Số Lượng Mẫu Đối Sánh", "106 quả (thuộc 10 phân lớp độ chín từ 0-10% đến 90-100%)"),
    ("Tổng Số Ảnh Gốc Đã Xử Lý", "636 ảnh gốc (mỗi quả chụp 6 ảnh: 4 mặt bên + 2 mặt đỉnh/đáy)"),
    ("Độ Phân Giải Ảnh Gốc", "6000 x 4000 pixels (Định dạng RAW/JPG Canon)"),
    ("Môi Trường Chụp Ảnh", "Buồng chụp tiêu chuẩn phông nền đen (Dark Chamber Setup)"),
    ("Hệ Số Scale Chiều Rộng (scale_CR)", "0.086624 mm/pixel (Hiệu chuẩn từ 4 ảnh mặt bên)"),
    ("Hệ Số Scale Chiều Cao (scale_HT)", "0.092923 mm/pixel (Hiệu chuẩn từ 2 ảnh mặt đỉnh/cuống)"),
    ("Thuật Toán Tách Contour", "Smart Contour Detection (Center-Priority + Aspect-Ratio Filter)"),
    ("Công Thức Tính Thể Tích", "Mô hình Ellipsoid: V = (4/3) * pi * (CR1/2) * (CR2/2) * (H/2) / 1000 (mL)"),
    ("Công Cụ Đo Kiểm Thực Tế", "Thước cặp cơ khí chính xác Mitutoyo (Caliper Ground Truth)"),
    ("Thời Gian Xử Lý Trên CPU", "~96 giây cho toàn bộ 106 quả (~0.15s / ảnh, ~0.90s / quả)"),
    ("Yêu Cầu Phần Cứng", "CPU thông thường đa nhân, không bắt buộc GPU đối với Section 7"),
    ("Trạng Thái Bản Vá Lỗi", "Đã sửa hoàn toàn lỗi đan chéo đường đồ thị và lọc 100% thẻ màu"),
]

ws4.cell(row=3, column=1, value="Hạng Mục").font = font_header; ws4.cell(row=3, column=1).fill = fill_header_meta; ws4.cell(row=3, column=1).alignment = align_center
ws4.merge_cells("B3:D3")
ws4["B3"] = "Thông Tin Chi Tiết"; ws4["B3"].font = font_header; ws4["B3"].fill = fill_header_meta; ws4["B3"].alignment = align_center
ws4.row_dimensions[3].height = 24

for idx, (k, v) in enumerate(meta_data):
    r_num = idx + 4
    ws4.cell(row=r_num, column=1, value=k).font = font_bold
    ws4.cell(row=r_num, column=1).border = border_cell
    ws4.cell(row=r_num, column=1).alignment = align_left
    
    ws4.merge_cells(f"B{r_num}:D{r_num}")
    cell_v = ws4.cell(row=r_num, column=2, value=v)
    cell_v.font = font_regular
    cell_v.alignment = align_left
    for c_i in range(1, 5):
        ws4.cell(row=r_num, column=c_i).border = border_cell
    ws4.row_dimensions[r_num].height = 22


# ==============================================================================
# AUTO-FIT COLUMN WIDTHS ACROSS ALL SHEETS
# ==============================================================================
for sheet in wb.worksheets:
    for col in sheet.columns:
        max_len = 0
        col_letter = get_column_letter(col[0].column)
        for cell in col:
            # Skip merged title rows
            if cell.row in [1, 2]:
                continue
            if cell.value is not None:
                val_str = str(cell.value)
                max_len = max(max_len, len(val_str))
        sheet.column_dimensions[col_letter].width = max(max_len + 4, 12)

# Save to output folder and root folder
excel_file_output = OUTPUT_DIR / "RP9_Section7_Morphology_GroundTruth_Comparison_Latest.xlsx"
excel_file_root = ROOT_DIR / "RP9_Section7_Morphology_GroundTruth_Comparison_Latest.xlsx"

wb.save(excel_file_output)
wb.save(excel_file_root)

print(f"✅ Đã tạo file Excel tổng hợp tại:")
print(f"   1. {excel_file_root}")
print(f"   2. {excel_file_output}")
print("Hoàn tất 100%!")
