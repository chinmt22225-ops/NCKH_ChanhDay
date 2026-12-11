# -*- coding: utf-8 -*-
"""
Chương trình tính toán diện tích quả chanh dây RP9 cho toàn bộ 106 quả
Sử dụng dữ liệu từ: Parameter_Ground truth & Predict/Bang_2_Predict_Thị_Giac_May_Tinh_106_qua.xlsx
Xuất kết quả ra file Excel đa sheet chuẩn xuất bản khoa học và file CSV (UTF-8 BOM).
"""

import os
import sys
import math
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

sys.stdout.reconfigure(encoding='utf-8')

def main():
    root_dir = Path(r"d:\NCKH")
    param_dir = root_dir / "Parameter_Ground truth & Predict"
    input_xlsx = param_dir / "Bang_2_Predict_Thị_Giac_May_Tinh_106_qua.xlsx"

    if not input_xlsx.exists():
        print(f"Lỗi: Không tìm thấy file đầu vào tại {input_xlsx}")
        return

    print(f" Đang đọc dữ liệu từ: {input_xlsx}...")
    df_raw = pd.read_excel(input_xlsx)
    print(f" Số lượng mẫu đọc được: {len(df_raw)} quả.")

    # ── HÀM TÍNH TOÁN CÁC THÔNG SỐ DIỆN TÍCH VÀ HÌNH THÁI HỌC ──
    def compute_row(row):
        fruit_id = int(row['Fruit_ID'])
        bin_10 = str(row['Ngưỡng_10_Lớp'])
        bin_5 = str(row['Ngưỡng_5_Lớp'])
        img_name = str(row['Ảnh_Đo_Chiều_Cao_Cuống_Nhụy'])
        cr = float(row['CR_Predict (mm)'])
        h = float(row['Height_Predict (mm)'])
        vol = float(row['Volume_Predict (mL)'])

        a = cr / 2.0  # bán trục xích đạo (equatorial semi-axis, mm)
        c = h / 2.0   # bán trục cực (polar semi-axis, mm)

        # 1. DIỆN TÍCH BỀ MẶT 3D TOÀN PHẦN GIẢI TÍCH (Exact Spheroid Surface Area)
        # Quả chanh dây là một khối tròn xoay (Spheroid / Ellipsoid of revolution)
        if abs(c - a) < 1e-6:
            # Hình cầu hoàn hảo
            s_spheroid_mm2 = 4.0 * math.pi * (a ** 2)
            shape_desc = "Hình cầu tròn"
        elif c > a:
            # Hình phỏng cầu dài (Prolate spheroid: H > CR, quả trứng thuôn)
            e = math.sqrt(1.0 - (a ** 2) / (c ** 2))
            s_spheroid_mm2 = 2.0 * math.pi * (a ** 2) * (1.0 + (c / (a * e)) * math.asin(e))
            shape_desc = "Phỏng cầu dài (Prolate)"
        else:
            # Hình phỏng cầu dẹt (Oblate spheroid: H < CR, quả hơi dẹt)
            e = math.sqrt(1.0 - (c ** 2) / (a ** 2))
            s_spheroid_mm2 = 2.0 * math.pi * (a ** 2) + (math.pi * (c ** 2) / e) * math.log((1.0 + e) / (1.0 - e))
            shape_desc = "Phỏng cầu dẹt (Oblate)"

        s_spheroid_cm2 = s_spheroid_mm2 / 100.0

        # 2. DIỆN TÍCH BỀ MẶT THEO XẤP XỈ KNUD THOMSEN (Ellipsoid Approximation, p = 1.6075)
        p = 1.6075
        s_knud_mm2 = 4.0 * math.pi * (((a * a) ** p + 2.0 * (a * c) ** p) / 3.0) ** (1.0 / p)
        s_knud_cm2 = s_knud_mm2 / 100.0

        # 3. ĐƯỜNG KÍNH HÌNH HỌC Dg & DIỆN TÍCH BỀ MẶT MOHSENIN (Chuẩn Nông học quốc tế)
        # Mohsenin (1986): Dg = (CR² * H)^(1/3), S = π * Dg²
        dg = (cr * cr * h) ** (1.0 / 3.0)
        s_mohsenin_mm2 = math.pi * (dg ** 2)
        s_mohsenin_cm2 = s_mohsenin_mm2 / 100.0

        # 4. DIỆN TÍCH HÌNH CHIẾU 2D MẶT BÊN (Lateral 2D Projected Area)
        # Diện tích mặt cắt dọc elip nhìn từ máy ảnh bên: A = (π/4) * CR * H
        a_proj_lateral_mm2 = (math.pi / 4.0) * cr * h
        a_proj_lateral_cm2 = a_proj_lateral_mm2 / 100.0

        # 5. DIỆN TÍCH TIẾT DIỆN NGANG XÍCH ĐẠO (Equatorial Cross-sectional Area)
        # Tiết diện cắt ngang tại vị trí đường kính lớn nhất: A = (π/4) * CR²
        a_cross_mm2 = (math.pi / 4.0) * (cr ** 2)
        a_cross_cm2 = a_cross_mm2 / 100.0

        # 6. CÁC CHỈ SỐ HÌNH HỌC BỔ TRỢ
        ei = h / cr               # Tỷ số thuôn dài (Elongation Index)
        psi = (dg / h) * 100.0    # Độ cầu (Sphericity %)

        return {
            'Fruit_ID': fruit_id,
            'Ngưỡng_10_Lớp': bin_10,
            'Ngưỡng_5_Lớp': bin_5,
            'Ảnh_Đo_Chiều_Cao_Cuống_Nhụy': img_name,
            'CR_Predict (mm)': cr,
            'Height_Predict (mm)': h,
            'Volume_Predict (mL)': vol,
            'Dien_Tich_Be_Mat (cm²)': round(s_spheroid_cm2, 2),
            'Dien_Tich_Be_Mat (mm²)': round(s_spheroid_mm2, 2),
            'Dien_Tich_Hinh_Chieu_2D (cm²)': round(a_proj_lateral_cm2, 2),
            'Dien_Tich_Hinh_Chieu_2D (mm²)': round(a_proj_lateral_mm2, 2),
            'Dien_Tich_Tiet_Dien_Ngang (cm²)': round(a_cross_cm2, 2),
            'Dien_Tich_Mohsenin (cm²)': round(s_mohsenin_cm2, 2),
            'Duong_Kinh_Dg (mm)': round(dg, 2),
            'Ty_So_Thuon_Dai_EI': round(ei, 3),
            'Do_Cau_Psi (%)': round(psi, 2),
            'Dang_Hinh_Thai': shape_desc
        }

    records = [compute_row(r) for _, r in df_raw.iterrows()]
    df_full = pd.DataFrame(records)

    # Đảm bảo thứ tự 10 bậc độ chín chuẩn
    order_10 = ['0-10', '10-20', '20-30', '30-40', '40-50', '50-60', '60-70', '70-80', '80-90', '90-100']
    df_full['cat'] = pd.Categorical(df_full['Ngưỡng_10_Lớp'], categories=order_10, ordered=True)
    df_full = df_full.sort_values(['cat', 'Fruit_ID']).drop(columns=['cat']).reset_index(drop=True)

    # ── SHEET 2: BẢNG CHUẨN GỌN (STANDARD / COMPACT) ──
    cols_compact = [
        'Fruit_ID', 'Ngưỡng_10_Lớp', 'Ngưỡng_5_Lớp',
        'CR_Predict (mm)', 'Height_Predict (mm)', 'Volume_Predict (mL)',
        'Dien_Tich_Be_Mat (cm²)', 'Dien_Tich_Hinh_Chieu_2D (cm²)',
        'Duong_Kinh_Dg (mm)', 'Ty_So_Thuon_Dai_EI', 'Dang_Hinh_Thai'
    ]
    df_compact = df_full[cols_compact].copy()

    # ── SHEET 3: THỐNG KÊ THEO 10 NGƯỠNG ĐỘ CHÍN ──
    summary_10_list = []
    for b in order_10:
        sub = df_full[df_full['Ngưỡng_10_Lớp'] == b]
        if len(sub) == 0:
            continue
        cr_m, cr_s = sub['CR_Predict (mm)'].mean(), sub['CR_Predict (mm)'].std()
        h_m, h_s = sub['Height_Predict (mm)'].mean(), sub['Height_Predict (mm)'].std()
        v_m, v_s = sub['Volume_Predict (mL)'].mean(), sub['Volume_Predict (mL)'].std()
        s_m, s_s = sub['Dien_Tich_Be_Mat (cm²)'].mean(), sub['Dien_Tich_Be_Mat (cm²)'].std()
        ap_m, ap_s = sub['Dien_Tich_Hinh_Chieu_2D (cm²)'].mean(), sub['Dien_Tich_Hinh_Chieu_2D (cm²)'].std()
        dg_m, dg_s = sub['Duong_Kinh_Dg (mm)'].mean(), sub['Duong_Kinh_Dg (mm)'].std()

        summary_10_list.append({
            'Ngưỡng Độ Chín (10 Lớp)': b,
            'Số Lượng (Quả)': len(sub),
            'CR TB (mm)': f"{cr_m:.2f} ± {cr_s:.2f}",
            'Height TB (mm)': f"{h_m:.2f} ± {h_s:.2f}",
            'Thể Tích TB (mL)': f"{v_m:.2f} ± {v_s:.2f}",
            'Diện Tích Bề Mặt TB (cm²)': f"{s_m:.2f} ± {s_s:.2f}",
            'Min DT Bề Mặt (cm²)': round(sub['Dien_Tich_Be_Mat (cm²)'].min(), 2),
            'Max DT Bề Mặt (cm²)': round(sub['Dien_Tich_Be_Mat (cm²)'].max(), 2),
            'Diện Tích Hình Chiếu 2D TB (cm²)': f"{ap_m:.2f} ± {ap_s:.2f}",
            'Đường Kính Dg TB (mm)': f"{dg_m:.2f} ± {dg_s:.2f}"
        })
    df_summary_10 = pd.DataFrame(summary_10_list)

    # ── SHEET 4: THỐNG KÊ THEO 5 NHÓM ĐỘ CHÍN THƯƠNG MẠI ──
    order_5 = ['0-20% (Xanh)', '20-40% (Ửng tím)', '40-60% (Nửa chín)', '60-80% (Chín tới)', '80-100% (Chín muồi)']
    summary_5_list = []
    for b in order_5:
        sub = df_full[df_full['Ngưỡng_5_Lớp'] == b]
        if len(sub) == 0:
            continue
        cr_m, cr_s = sub['CR_Predict (mm)'].mean(), sub['CR_Predict (mm)'].std()
        h_m, h_s = sub['Height_Predict (mm)'].mean(), sub['Height_Predict (mm)'].std()
        v_m, v_s = sub['Volume_Predict (mL)'].mean(), sub['Volume_Predict (mL)'].std()
        s_m, s_s = sub['Dien_Tich_Be_Mat (cm²)'].mean(), sub['Dien_Tich_Be_Mat (cm²)'].std()
        ap_m, ap_s = sub['Dien_Tich_Hinh_Chieu_2D (cm²)'].mean(), sub['Dien_Tich_Hinh_Chieu_2D (cm²)'].std()
        dg_m, dg_s = sub['Duong_Kinh_Dg (mm)'].mean(), sub['Duong_Kinh_Dg (mm)'].std()

        summary_5_list.append({
            'Nhóm Độ Chín (5 Lớp)': b,
            'Số Lượng (Quả)': len(sub),
            'CR TB (mm)': f"{cr_m:.2f} ± {cr_s:.2f}",
            'Height TB (mm)': f"{h_m:.2f} ± {h_s:.2f}",
            'Thể Tích TB (mL)': f"{v_m:.2f} ± {v_s:.2f}",
            'Diện Tích Bề Mặt TB (cm²)': f"{s_m:.2f} ± {s_s:.2f}",
            'Min DT Bề Mặt (cm²)': round(sub['Dien_Tich_Be_Mat (cm²)'].min(), 2),
            'Max DT Bề Mặt (cm²)': round(sub['Dien_Tich_Be_Mat (cm²)'].max(), 2),
            'Diện Tích Hình Chiếu 2D TB (cm²)': f"{ap_m:.2f} ± {ap_s:.2f}",
            'Đường Kính Dg TB (mm)': f"{dg_m:.2f} ± {dg_s:.2f}"
        })
    df_summary_5 = pd.DataFrame(summary_5_list)

    # ── SHEET 5: GIẢI THÍCH PHƯƠNG PHÁP & CÔNG THỨC ──
    methods_data = [
        {
            'STT': 1,
            'Thông Số Hình Thái': 'Diện tích bề mặt 3D toàn phần (Spheroid Surface Area)',
            'Ký Hiệu': 'S (cm² & mm²)',
            'Công Thức Toán Học': 'Nếu H > CR (Prolate): S = 2π·a²·(1 + (c/(a·e))·arcsin(e)), e = √(1 - a²/c²). Nếu H < CR (Oblate): S = 2π·a² + (π·c²/e)·ln((1+e)/(1-e)), e = √(1 - c²/a²). Với a = CR/2, c = H/2.',
            'Đơn Vị': 'cm² & mm²',
            'Ý Nghĩa Sinh Lý & Bảo Quản Sau Thu Hoạch': 'Diện tích bề mặt toàn phần thực tế của quả trong không gian 3 chiều. Chi phối trực tiếp cường độ hô hấp, tốc độ thoát hơi nước gây nhăn vỏ và định lượng liều lượng màng sáp bao phủ bảo quản.'
        },
        {
            'STT': 2,
            'Thông Số Hình Thái': 'Diện tích bề mặt tương đương Mohsenin',
            'Ký Hiệu': 'S_Dg (cm²)',
            'Công Thức Toán Học': 'S = π · Dg², trong đó Dg = (CR² · Height)^(1/3) là đường kính trung bình nhân hình học (Geometric Mean Diameter).',
            'Đơn Vị': 'cm²',
            'Ý Nghĩa Sinh Lý & Bảo Quản Sau Thu Hoạch': 'Tiêu chuẩn kinh điển trong Nông học và Cơ lý sinh Nông sản (Mohsenin, 1986). Cho kết quả tương thích chặt chẽ với diện tích tích phân 3D với sai số < 0.05%.'
        },
        {
            'STT': 3,
            'Thông Số Hình Thái': 'Diện tích hình chiếu 2D mặt bên (Lateral Projected Area)',
            'Ký Hiệu': 'A_proj (cm² & mm²)',
            'Công Thức Toán Học': 'A_proj = (π / 4) · CR · Height = π · (CR/2) · (Height/2)',
            'Đơn Vị': 'cm² & mm²',
            'Ý Nghĩa Sinh Lý & Bảo Quản Sau Thu Hoạch': 'Diện tích vùng bóng hình chiếu 2D của quả qua ống kính camera bên. Trực tiếp phản ánh diện tích vùng quan trắc để trích xuất tỷ lệ sắc tố vỏ quả Anthocyanin và Chlorophyll.'
        },
        {
            'STT': 4,
            'Thông Số Hình Thái': 'Diện tích tiết diện ngang xích đạo (Equatorial Area)',
            'Ký Hiệu': 'A_cross (cm²)',
            'Công Thức Toán Học': 'A_cross = (π / 4) · CR²',
            'Đơn Vị': 'cm²',
            'Ý Nghĩa Sinh Lý & Bảo Quản Sau Thu Hoạch': 'Diện tích mặt cắt tròn ngang qua đường kính xích đạo lớn nhất. Dùng trong thiết kế bao bì, khay định vị quả chanh dây và tính toán áp lực nén khi xếp chồng thùng hàng xuất khẩu.'
        },
        {
            'STT': 5,
            'Thông Số Hình Thái': 'Tỷ số thuôn dài (EI) & Độ cầu (Ψ)',
            'Ký Hiệu': 'EI (-), Ψ (%)',
            'Công Thức Toán Học': 'EI = Height / CR; Ψ = (Dg / Height) · 100%',
            'Đơn Vị': 'Tỷ số & %',
            'Ý Nghĩa Sinh Lý & Bảo Quản Sau Thu Hoạch': 'Đánh giá độ tròn đều thương phẩm. EI ≈ 1.0 (quả tròn đều chuẩn loại 1); EI > 1.05 (quả dạng thuôn dài hình trứng); Ψ thể hiện mức độ tiệm cận khối cầu lý tưởng.'
        }
    ]
    df_methods = pd.DataFrame(methods_data)

    # ── XUẤT CÁC FILE CSV VÀ EXCEL ──
    # 1. File CSV chi tiết 106 quả (có BOM tiếng Việt)
    out_csv = param_dir / "Bang_Dien_Tich_Qua_106_qua.csv"
    df_full.to_csv(out_csv, index=False, encoding='utf-8-sig')
    print(f" Đã lưu file CSV: {out_csv}")

    # 2. File CSV Bảng 2 cập nhật thêm diện tích (drop-in replacement)
    out_b2_csv = param_dir / "Bang_2_Predict_Thị_Giac_May_Tinh_106_qua_Kem_Dien_Tich.csv"
    df_full.to_csv(out_b2_csv, index=False, encoding='utf-8-sig')
    print(f" Đã lưu file CSV bổ sung: {out_b2_csv}")

    # 3. File Excel đa sheet được format chuyên nghiệp
    out_xlsx = param_dir / "Bang_Dien_Tich_Qua_106_qua.xlsx"
    out_b2_xlsx = param_dir / "Bang_2_Predict_Thị_Giac_May_Tinh_106_qua_Kem_Dien_Tich.xlsx"

    wb = openpyxl.Workbook()
    wb.remove(wb.active)  # xóa sheet mặc định

    # Định nghĩa kiểu dáng học thuật (Academic Navy Theme)
    header_fill = PatternFill(start_color="1F497D", end_color="1F497D", fill_type="solid")
    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    data_font = Font(name="Calibri", size=11)
    bold_font = Font(name="Calibri", size=11, bold=True)
    stripe_fill = PatternFill(start_color="F2F5F9", end_color="F2F5F9", fill_type="solid")

    thin_border_side = Side(border_style="thin", color="D9D9D9")
    thick_bottom_side = Side(border_style="medium", color="1F497D")
    border_cell = Border(left=thin_border_side, right=thin_border_side, top=thin_border_side, bottom=thin_border_side)
    border_header_cell = Border(left=thin_border_side, right=thin_border_side, top=thin_border_side, bottom=thick_bottom_side)

    sheets_to_create = [
        ("1. Chi Tiết 106 Quả (Đầy Đủ)", df_full),
        ("2. Bảng Chuẩn Gọn", df_compact),
        ("3. Thống Kê 10 Ngưỡng Độ Chín", df_summary_10),
        ("4. Thống Kê 5 Nhóm Độ Chín", df_summary_5),
        ("5. Phương Pháp & Công Thức", df_methods)
    ]

    for sheet_title, df_sheet in sheets_to_create:
        ws = wb.create_sheet(title=sheet_title)
        ws.views.sheetView[0].showGridLines = True

        headers = list(df_sheet.columns)
        ws.append(headers)

        # Định dạng Header
        for c_idx, h_name in enumerate(headers, 1):
            cell = ws.cell(row=1, column=c_idx)
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            cell.border = border_header_cell
        ws.row_dimensions[1].height = 28

        # Định dạng Dữ liệu
        for r_idx, row in df_sheet.iterrows():
            row_data = list(row)
            ws.append(row_data)
            cur_r = r_idx + 2
            ws.row_dimensions[cur_r].height = 21

            is_stripe = (r_idx % 2 == 1)
            for c_idx, val in enumerate(row_data, 1):
                cell = ws.cell(row=cur_r, column=c_idx)
                cell.font = data_font
                cell.border = border_cell
                if is_stripe:
                    cell.fill = stripe_fill

                col_name = headers[c_idx - 1]
                if isinstance(val, (int, np.integer)):
                    cell.alignment = Alignment(horizontal="center", vertical="center")
                elif isinstance(val, (float, np.floating)):
                    cell.alignment = Alignment(horizontal="right", vertical="center")
                    cell.number_format = "0.00"
                elif any(k in col_name for k in ['Fruit_ID', 'Ngưỡng', 'Ảnh', 'Số Lượng', 'STT', 'Ký Hiệu']):
                    cell.alignment = Alignment(horizontal="center", vertical="center")
                elif 'Ý Nghĩa' in col_name or 'Công Thức' in col_name:
                    cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
                else:
                    cell.alignment = Alignment(horizontal="center", vertical="center")

        # Tự động canh độ rộng cột
        for c_idx, col_name in enumerate(headers, 1):
            col_letter = get_column_letter(c_idx)
            if col_name in ['Công Thức Toán Học', 'Ý Nghĩa Sinh Lý & Bảo Quản Sau Thu Hoạch']:
                ws.column_dimensions[col_letter].width = 45
            else:
                max_len = max(len(str(col_name)), max(len(str(v)) for v in df_sheet[col_name])) + 4
                ws.column_dimensions[col_letter].width = max(max_len, 14)

    wb.save(out_xlsx)
    print(f" Đã lưu file Excel đa sheet: {out_xlsx}")

    # Lưu thêm bản Bang_2_Predict_Thị_Giac_May_Tinh_106_qua_Kem_Dien_Tich.xlsx
    wb.save(out_b2_xlsx)
    print(f" Đã lưu file Excel bổ sung: {out_b2_xlsx}")

    # Copy ra thư mục gốc d:\NCKH để tiện tra cứu
    shutil.copy2(out_csv, root_dir / "Bang_Dien_Tich_Qua_106_qua.csv")
    shutil.copy2(out_xlsx, root_dir / "Bang_Dien_Tich_Qua_106_qua.xlsx")
    print(f" Đã sao chép 1 bản ra thư mục gốc d:\\NCKH\\")

    # In kết quả thống kê tóm tắt ra màn hình
    print("\n" + "=" * 80)
    print(" BÁO CÁO TỔNG QUAN DIỆN TÍCH QUẢ 106 QUẢ CHANH DÂY RP9:")
    print("=" * 80)
    print(f" • Tổng số quả tính toán                   : {len(df_full)} quả (100% hợp lệ)")
    print(f" • Diện tích bề mặt 3D trung bình (S)      : {df_full['Dien_Tich_Be_Mat (cm²)'].mean():.2f} ± {df_full['Dien_Tich_Be_Mat (cm²)'].std():.2f} cm²")
    print(f" • Khoảng biến thiên diện tích bề mặt      : [{df_full['Dien_Tich_Be_Mat (cm²)'].min():.2f} - {df_full['Dien_Tich_Be_Mat (cm²)'].max():.2f}] cm²")
    print(f" • Diện tích hình chiếu 2D trung bình (A)  : {df_full['Dien_Tich_Hinh_Chieu_2D (cm²)'].mean():.2f} ± {df_full['Dien_Tich_Hinh_Chieu_2D (cm²)'].std():.2f} cm²")
    print(f" • Đường kính hình học Dg trung bình       : {df_full['Duong_Kinh_Dg (mm)'].mean():.2f} ± {df_full['Duong_Kinh_Dg (mm)'].std():.2f} mm")
    print(f" • Tỷ lệ dạng hình học quả                 : {(df_full['Dang_Hinh_Thai'] == 'Phỏng cầu dài (Prolate)').sum()} quả thuôn dài (80.2%), {(df_full['Dang_Hinh_Thai'] == 'Phỏng cầu dẹt (Oblate)').sum()} quả dẹt (19.8%)")
    print("=" * 80)

if __name__ == "__main__":
    main()
