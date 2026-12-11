# -*- coding: utf-8 -*-
"""
Script thiết kế sơ đồ kỹ thuật buồng chụp thực nghiệm (Camera Lightbox Setup)
theo chuẩn format bài báo khoa học (anh mau.jpg).
Cập nhật chính xác Thẻ chuẩn thang xám (Grayscale Calibration Bar) theo ảnh thực tế.
Xuất định dạng PDF vector, PNG 300 DPI và SVG.
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

def create_scientific_diagram():
    # Cấu hình font chữ tiếng Việt sắc nét, tương thích chuẩn xuất bản
    plt.rcParams['font.sans-serif'] = ['Segoe UI', 'Arial', 'DejaVu Sans', 'Calibri', 'Times New Roman']
    plt.rcParams['font.family'] = 'sans-serif'
    
    # Khởi tạo Canvas (14 x 10.6 inches), độ phân giải 300 DPI
    fig, ax = plt.subplots(figsize=(14, 10.6), dpi=300)
    fig.patch.set_facecolor('#FFFFFF')
    ax.set_facecolor('#FFFFFF')
    
    ax.set_xlim(-1.6, 13.6)
    ax.set_ylim(-3.8, 12.6)
    ax.set_aspect('equal')
    ax.axis('off')
    
    # ----------------------------------------------------
    # TỌA ĐỘ VÙNG BUỒNG CHỤP CHÍNH
    # ----------------------------------------------------
    cx = 6.0          # Trục đối xứng trung tâm
    bx0, by0 = 1.4, 0.6
    bx1, by1 = 10.6, 9.8
    box_w = bx1 - bx0 # 9.2
    box_h = by1 - by0 # 9.2
    
    # ====================================================
    # 1. NỀN & VÁCH PHẢN XẠ BUỒNG CHỤP (CHAMBER REFLECTIVE WALLS)
    # ====================================================
    # Lớp lót bạc phản quang
    ax.add_patch(patches.Rectangle((bx0, by0), box_w, box_h, 
                                   facecolor='#F8FAFC', edgecolor='#94A3B8', 
                                   linewidth=1.8, zorder=1))
    
    # Lưới hạt tán xạ ánh sáng (Silver texture grid)
    for x in np.linspace(bx0 + 0.35, bx1 - 0.35, 26):
        ax.plot([x, x], [by0 + 0.25, by1 - 0.25], color='#E2E8F0', linewidth=0.55, linestyle=':', zorder=2)
    for y in np.linspace(by0 + 0.35, by1 - 0.35, 26):
        ax.plot([bx0 + 0.25, bx1 - 0.25], [y, y], color='#E2E8F0', linewidth=0.55, linestyle=':', zorder=2)
        
    # Khung chịu lực ống nhôm / nhựa (Frame structural tubes)
    frame_t = 0.25
    # Cột đứng trái & phải
    ax.add_patch(patches.Rectangle((bx0 - frame_t, by0 - frame_t), frame_t, box_h + 2*frame_t, 
                                   facecolor='#CBD5E1', edgecolor='#475569', linewidth=1.2, zorder=3))
    ax.add_patch(patches.Rectangle((bx1, by0 - frame_t), frame_t, box_h + 2*frame_t, 
                                   facecolor='#CBD5E1', edgecolor='#475569', linewidth=1.2, zorder=3))
    # Thanh ngang trên & dưới
    ax.add_patch(patches.Rectangle((bx0, by1), box_w, frame_t, 
                                   facecolor='#CBD5E1', edgecolor='#475569', linewidth=1.2, zorder=3))
    ax.add_patch(patches.Rectangle((bx0, by0 - frame_t), box_w, frame_t, 
                                   facecolor='#64748B', edgecolor='#334155', linewidth=1.2, zorder=3))
    # Khớp góc định hình
    for jx, jy in [(bx0 - frame_t, by0 - frame_t), (bx1, by0 - frame_t), 
                   (bx0 - frame_t, by1), (bx1, by1)]:
        ax.add_patch(patches.Rectangle((jx, jy), frame_t, frame_t, facecolor='#475569', edgecolor='#1E293B', linewidth=1.0, zorder=4))
        
    # Tay kẹp cố định phụ trợ hai bên (Side articulation arms)
    # Bên trái
    ax.plot([bx0 + 0.3, bx0 + 1.1, bx0 + 0.7], [by0 + 0.8, by0 + 2.2, by0 + 3.0], color='#1E293B', linewidth=3.2, zorder=5)
    ax.add_patch(patches.Circle((bx0 + 1.1, by0 + 2.2), 0.22, facecolor='#475569', edgecolor='#0F172A', linewidth=1.0, zorder=6))
    ax.add_patch(patches.Circle((bx0 + 0.7, by0 + 3.0), 0.25, facecolor='#0F172A', edgecolor='#64748B', linewidth=1.0, zorder=6))
    # Bên phải
    ax.plot([bx1 - 0.3, bx1 - 1.1, bx1 - 0.7], [by0 + 0.8, by0 + 2.2, by0 + 3.0], color='#1E293B', linewidth=3.2, zorder=5)
    ax.add_patch(patches.Circle((bx1 - 1.1, by0 + 2.2), 0.22, facecolor='#475569', edgecolor='#0F172A', linewidth=1.0, zorder=6))
    ax.add_patch(patches.Circle((bx1 - 0.7, by0 + 3.0), 0.25, facecolor='#0F172A', edgecolor='#64748B', linewidth=1.0, zorder=6))

    # ====================================================
    # 2. HỆ THỐNG CHIẾU SÁNG TRẦN (TOP LED ILLUMINATION)
    # ====================================================
    led_y = by1 - 0.9
    led_w = 3.1
    led_h = 0.52
    
    # Nón ánh sáng khuếch tán hình học (Diffused light cones)
    light_poly_L = patches.Polygon([[bx0 + 0.8, led_y], [bx0 + 0.8 + led_w, led_y], 
                                   [cx + 0.9, by0 + 1.6], [bx0 + 0.3, by0 + 1.6]], 
                                  closed=True, facecolor='#FEF08A', edgecolor='none', alpha=0.32, zorder=4)
    light_poly_R = patches.Polygon([[bx1 - 0.8 - led_w, led_y], [bx1 - 0.8, led_y], 
                                   [bx1 - 0.3, by0 + 1.6], [cx - 0.9, by0 + 1.6]], 
                                  closed=True, facecolor='#FEF08A', edgecolor='none', alpha=0.32, zorder=4)
    ax.add_patch(light_poly_L)
    ax.add_patch(light_poly_R)
    
    # Thanh đèn LED bên trái
    ax.add_patch(patches.Rectangle((bx0 + 0.8, led_y), led_w, led_h, 
                                   facecolor='#E2E8F0', edgecolor='#334155', linewidth=1.4, zorder=6))
    ax.add_patch(patches.Rectangle((bx0 + 0.92, led_y + 0.06), led_w - 0.24, led_h - 0.22, 
                                   facecolor='#FEF08A', edgecolor='#EAB308', linewidth=0.8, zorder=7))
    for hx in np.linspace(bx0 + 0.9, bx0 + 0.8 + led_w - 0.2, 9):
        ax.plot([hx, hx], [led_y + led_h, led_y + led_h + 0.12], color='#475569', linewidth=1.2, zorder=6)
        
    # Thanh đèn LED bên phải
    ax.add_patch(patches.Rectangle((bx1 - 0.8 - led_w, led_y), led_w, led_h, 
                                   facecolor='#E2E8F0', edgecolor='#334155', linewidth=1.4, zorder=6))
    ax.add_patch(patches.Rectangle((bx1 - 0.8 - led_w + 0.12, led_y + 0.06), led_w - 0.24, led_h - 0.22, 
                                   facecolor='#FEF08A', edgecolor='#EAB308', linewidth=0.8, zorder=7))
    for hx in np.linspace(bx1 - 0.8 - led_w + 0.1, bx1 - 0.9, 9):
        ax.plot([hx, hx], [led_y + led_h, led_y + led_h + 0.12], color='#475569', linewidth=1.2, zorder=6)

    # Các mắt LED phát quang SMD
    for lx in np.linspace(bx0 + 1.15, bx0 + 0.8 + led_w - 0.35, 7):
        ax.add_patch(patches.Rectangle((lx - 0.1, led_y + 0.1), 0.2, 0.18, 
                                       facecolor='#FACC15', edgecolor='#CA8A04', linewidth=0.6, zorder=8))
    for lx in np.linspace(bx1 - 0.8 - led_w + 0.35, bx1 - 1.15, 7):
        ax.add_patch(patches.Rectangle((lx - 0.1, led_y + 0.1), 0.2, 0.18, 
                                       facecolor='#FACC15', edgecolor='#CA8A04', linewidth=0.6, zorder=8))
        
    # Dây dẫn nguồn điện trần
    ax.plot([bx0 + 0.8 + led_w/2, bx0 + 0.8 + led_w/2, cx], [led_y + led_h + 0.12, by1 + 0.14, by1 + 0.14], 
            color='#1E293B', linewidth=1.2, zorder=5)
    ax.plot([bx1 - 0.8 - led_w/2, bx1 - 0.8 - led_w/2, cx], [led_y + led_h + 0.12, by1 + 0.14, by1 + 0.14], 
            color='#1E293B', linewidth=1.2, zorder=5)

    # ----------------------------------------------------
    # 3. TRỤC ĐỨNG ĐIỀU CHỈNH ĐỘ CAO (GRADUATED COLUMN)
    # ----------------------------------------------------
    col_w = 1.05
    col_x = cx - col_w/2 # 5.475
    col_y0 = by0 + 0.8
    col_y1 = by1 - 0.4
    
    # Chân đế trụ
    ax.add_patch(patches.Rectangle((cx - 1.0, col_y0 - 0.4), 2.0, 0.45, 
                                   facecolor='#0F172A', edgecolor='#000000', linewidth=1.5, zorder=10))
    # Thân trục nhôm
    ax.add_patch(patches.Rectangle((col_x, col_y0), col_w, col_y1 - col_y0, 
                                   facecolor='#E2E8F0', edgecolor='#334155', linewidth=1.5, zorder=10))
    # Rãnh trượt đen
    ax.add_patch(patches.Rectangle((col_x + 0.2, col_y0 + 0.1), col_w - 0.4, col_y1 - col_y0 - 0.2, 
                                   facecolor='#0F172A', edgecolor='#1E293B', linewidth=1.0, zorder=11))
    
    # Thước đo vạch chia cm chuẩn xác (0 đến 60 cm)
    scale_y_vals = np.linspace(col_y0 + 0.4, col_y1 - 0.3, 19)
    scale_labels = [0, 10, 20, 30, 40, 50, 60]
    label_idx = 0
    for i, sy in enumerate(scale_y_vals):
        if i % 3 == 0 and label_idx < len(scale_labels):
            ax.plot([col_x + 0.22, col_x + 0.52], [sy, sy], color='#FFFFFF', linewidth=1.3, zorder=12)
            ax.text(col_x + 0.58, sy, f"{scale_labels[label_idx]}", color='#FFFFFF', fontsize=5.8, va='center', ha='left', weight='bold', zorder=12)
            label_idx += 1
        else:
            ax.plot([col_x + 0.22, col_x + 0.4], [sy, sy], color='#94A3B8', linewidth=0.8, zorder=12)
            
    # Cơ cấu con trượt (Sliding Carriage)
    cam_center_y = 5.6
    ax.add_patch(patches.Rectangle((cx - 0.9, cam_center_y - 0.85), 1.8, 1.65, 
                                   facecolor='#334155', edgecolor='#0F172A', linewidth=1.5, zorder=15))
    # Tấm bảng PROSPOT
    ax.add_patch(patches.Rectangle((cx - 0.7, cam_center_y - 0.75), 1.4, 0.38, 
                                   facecolor='#F8FAFC', edgecolor='#0F172A', linewidth=0.8, zorder=16))
    ax.text(cx, cam_center_y - 0.56, 'PROSPOT CS', color='#0F172A', fontsize=6.8, weight='bold', ha='center', va='center', zorder=17)
    # Núm vặn khóa
    ax.add_patch(patches.Circle((cx - 0.98, cam_center_y + 0.15), 0.2, 
                                facecolor='#0F172A', edgecolor='#94A3B8', linewidth=1.2, zorder=18))

    # ----------------------------------------------------
    # 4. MÁY ẢNH CANON EOS VÀ ỐNG KÍNH (CANON CAMERA & LENS)
    # ----------------------------------------------------
    cam_w = 2.2
    cam_h = 1.45
    cam_x = cx - cam_w/2
    cam_y = cam_center_y - 0.15
    
    # Vỏ máy ảnh màu trắng
    ax.add_patch(patches.FancyBboxPatch((cam_x, cam_y), cam_w, cam_h, boxstyle="round,pad=0.08,rounding_size=0.18",
                                       facecolor='#F8FAFC', edgecolor='#1E293B', linewidth=1.6, zorder=20))
    # Miếng da grip tay cầm
    ax.add_patch(patches.Rectangle((cam_x + 0.12, cam_y + 0.15), 0.42, cam_h - 0.3, 
                                   facecolor='#E2E8F0', edgecolor='#94A3B8', linewidth=0.8, zorder=21))
    # Gù ngắm kính ngắm
    ax.add_patch(patches.Polygon([[cx - 0.45, cam_y + cam_h + 0.05], [cx + 0.45, cam_y + cam_h + 0.05], 
                                  [cx + 0.35, cam_y + cam_h + 0.42], [cx - 0.35, cam_y + cam_h + 0.42]], 
                                 closed=True, facecolor='#F8FAFC', edgecolor='#1E293B', linewidth=1.3, zorder=21))
    # Ngàm Hotshoe
    ax.add_patch(patches.Rectangle((cx - 0.18, cam_y + cam_h + 0.42), 0.36, 0.1, 
                                   facecolor='#1E293B', edgecolor='#0F172A', linewidth=1.0, zorder=22))
    # Nút bấm chụp
    ax.add_patch(patches.Circle((cam_x + 0.35, cam_y + cam_h + 0.14), 0.12, facecolor='#CBD5E1', edgecolor='#1E293B', linewidth=1.0, zorder=22))
    # Bánh xe Mode Dial
    ax.add_patch(patches.Circle((cam_x + cam_w - 0.4, cam_y + cam_h + 0.14), 0.14, facecolor='#94A3B8', edgecolor='#1E293B', linewidth=1.0, zorder=22))
    ax.text(cam_x + cam_w - 0.4, cam_y + cam_h + 0.14, 'M', color='#0F172A', fontsize=4.5, weight='bold', ha='center', va='center', zorder=23)
    
    # Logo Canon
    ax.text(cx, cam_y + 0.78, 'Canon', color='#991B1B', fontsize=9.0, weight='bold', ha='center', va='center', zorder=23)
    ax.text(cx, cam_y + 0.45, 'EOS', color='#475569', fontsize=6.0, weight='bold', ha='center', va='center', zorder=23)
    
    # Ống kính hướng vuông góc 90 độ xuống dưới
    lens_w1 = 1.25
    lens_w2 = 1.10
    lens_h = 1.15
    lens_y = cam_y - lens_h
    # Thân ống kính
    ax.add_patch(patches.Rectangle((cx - lens_w1/2, lens_y + 0.4), lens_w1, lens_h - 0.4, 
                                   facecolor='#E2E8F0', edgecolor='#1E293B', linewidth=1.4, zorder=22))
    # Vòng zoom cao su
    ax.add_patch(patches.Rectangle((cx - lens_w2/2, lens_y), lens_w2, 0.4, 
                                   facecolor='#CBD5E1', edgecolor='#1E293B', linewidth=1.4, zorder=22))
    for rx in np.linspace(cx - lens_w2/2 + 0.12, cx + lens_w2/2 - 0.12, 7):
        ax.plot([rx, rx], [lens_y + 0.05, lens_y + 0.35], color='#475569', linewidth=1.0, zorder=23)
    # Thấu kính trước
    ax.add_patch(patches.Rectangle((cx - 0.95/2, lens_y - 0.08), 0.95, 0.08, 
                                   facecolor='#1E293B', edgecolor='#0F172A', linewidth=1.2, zorder=22))
    ax.add_patch(patches.Rectangle((cx - 0.75/2, lens_y - 0.06), 0.75, 0.04, 
                                   facecolor='#0284C7', edgecolor='none', zorder=23))
        
    # Màn hình lật xoay LCD bên phải
    screen_w = 1.45
    screen_h = 1.05
    screen_x = cam_x + cam_w + 0.2
    screen_y = cam_y + 0.15
    ax.plot([cam_x + cam_w - 0.05, screen_x], [screen_y + screen_h/2, screen_y + screen_h/2], 
            color='#1E293B', linewidth=3.5, zorder=19)
    ax.add_patch(patches.Rectangle((screen_x, screen_y), screen_w, screen_h, 
                                   facecolor='#1E293B', edgecolor='#0F172A', linewidth=1.3, zorder=20))
    ax.add_patch(patches.Rectangle((screen_x + 0.08, screen_y + 0.08), screen_w - 0.16, screen_h - 0.16, 
                                   facecolor='#0284C7', edgecolor='none', zorder=21))
    ax.plot([screen_x + 0.38, screen_x + screen_w - 0.38], [screen_y + screen_h/2, screen_y + screen_h/2], color='#BAE6FD', linewidth=0.8, linestyle='--', zorder=22)
    ax.plot([screen_x + screen_w/2, screen_x + screen_w/2], [screen_y + 0.2, screen_y + screen_h - 0.2], color='#BAE6FD', linewidth=0.8, linestyle='--', zorder=22)
    
    # Trục quang học chính (Optical Axis)
    ax.plot([cx, cx], [lens_y - 0.08, by0 + 0.95], color='#EF4444', linewidth=1.5, linestyle='-.', zorder=14)
    ax.annotate('', xy=(cx, by0 + 0.95), xytext=(cx, by0 + 1.8),
                arrowprops=dict(arrowstyle="->", color='#EF4444', lw=1.8), zorder=14)
    ax.plot([cx + 0.35, cx + 0.35, cx], [by0 + 0.95, by0 + 1.3, by0 + 1.3], color='#EF4444', linewidth=1.2, zorder=14)
    ax.text(cx + 0.5, by0 + 1.35, '90°', color='#EF4444', fontsize=7.0, weight='bold', zorder=14)

    # ====================================================
    # 5. BÀN ĐẶT MẪU VÀ THẺ CHUẨN XÁM (SAMPLE STAGE & GRAYSCALE TARGET)
    # ====================================================
    stage_y0 = by0 + 0.18
    stage_h = 0.55
    
    # Mặt bàn đế đỡ
    ax.add_patch(patches.Rectangle((bx0 + 0.3, stage_y0), box_w - 0.6, stage_h, 
                                   facecolor='#334155', edgecolor='#1E293B', linewidth=1.4, zorder=5))
    # Phông nền đen mờ (Matte black backdrop)
    ax.add_patch(patches.Rectangle((bx0 + 0.45, stage_y0 + stage_h), box_w - 0.9, 0.12, 
                                   facecolor='#0F172A', edgecolor='#000000', linewidth=1.2, zorder=6))
    
    # ----------------------------------------------------
    # TÁI TẠO CHÍNH XÁC THANH/THẺ CHUẨN THANG XÁM THEO ẢNH NGƯỜI DÙNG
    # (Gray Scale Calibration Target Bar: Casing đen dài, 70% khay trũng + 30% thang xám 4 bậc)
    # ----------------------------------------------------
    bar_x = bx0 + 0.85
    bar_y = stage_y0 + stage_h + 0.22
    bar_w = 2.7
    bar_h = 0.58
    
    # 1. Thân vỏ hộp nhựa đen (Black Casing Base)
    ax.add_patch(patches.FancyBboxPatch((bar_x, bar_y), bar_w, bar_h, boxstyle="round,pad=0.03,rounding_size=0.06",
                                       facecolor='#1E293B', edgecolor='#000000', linewidth=1.2, zorder=7))
    
    # 2. Khay rãnh trũng bên trái (~65% chiều dài)
    tray_w = bar_w * 0.62
    tray_h = bar_h - 0.16
    ax.add_patch(patches.Rectangle((bar_x + 0.08, bar_y + 0.08), tray_w, tray_h, 
                                   facecolor='#0F172A', edgecolor='#334155', linewidth=0.9, zorder=8))
    # Chi tiết bóng mép rãnh trượt
    ax.plot([bar_x + 0.08, bar_x + 0.08 + tray_w], [bar_y + 0.08 + tray_h, bar_y + 0.08 + tray_h], color='#475569', linewidth=0.8, zorder=9)
    
    # 3. Cụm Thang đo chuẩn xám bên phải (~35% chiều dài)
    scale_box_x = bar_x + tray_w + 0.14
    scale_box_w = bar_w - tray_w - 0.22 # ~0.8
    scale_box_h = bar_h - 0.16
    
    # Khung nền thang đo
    ax.add_patch(patches.Rectangle((scale_box_x, bar_y + 0.08), scale_box_w, scale_box_h, 
                                   facecolor='#0F172A', edgecolor='#000000', linewidth=0.8, zorder=8))
    
    # 4 Ô bậc thang xám chuẩn chuyển tiếp (Đen -> Xám đậm -> Xám nhạt -> Trắng)
    gray_steps = ['#111827', '#4B5563', '#9CA3AF', '#F9FAFB']
    step_w = scale_box_w / 4.0
    step_h = scale_box_h * 0.65
    step_y = bar_y + 0.08 + scale_box_h * 0.35
    
    for g_idx, g_col in enumerate(gray_steps):
        ax.add_patch(patches.Rectangle((scale_box_x + g_idx * step_w, step_y), step_w, step_h, 
                                       facecolor=g_col, edgecolor='#1E293B', linewidth=0.5, zorder=9))
        
    # Nhãn thước chia / vạch mã chuẩn độ bên dưới 4 ô xám
    label_y = bar_y + 0.08
    label_h = scale_box_h * 0.35
    ax.add_patch(patches.Rectangle((scale_box_x, label_y), scale_box_w, label_h, 
                                   facecolor='#E2E8F0', edgecolor='#64748B', linewidth=0.5, zorder=9))
    # Vạch chia thang xám mô phỏng
    for lx in np.linspace(scale_box_x + 0.05, scale_box_x + scale_box_w - 0.05, 7):
        ax.plot([lx, lx], [label_y + 0.02, label_y + label_h - 0.02], color='#0F172A', linewidth=0.6, zorder=10)

    # ----------------------------------------------------
    # VÙNG ĐẶT MẪU CHỤP (SAMPLE SPECIMEN TARGET AREA)
    # ----------------------------------------------------
    ax.add_patch(patches.Ellipse((cx, stage_y0 + stage_h + 0.24), 2.0, 0.42, 
                                 facecolor='#1E293B', edgecolor='#38BDF8', linestyle='--', linewidth=1.2, zorder=7))
    # Mẫu vật minh họa
    ax.add_patch(patches.Ellipse((cx, stage_y0 + stage_h + 0.26), 0.9, 0.32, 
                                 facecolor='#F97316', edgecolor='#C2410C', linewidth=1.3, zorder=8))
    ax.text(cx, stage_y0 + stage_h + 0.26, 'Mẫu chụp', color='#FFFFFF', fontsize=6.2, weight='bold', ha='center', va='center', zorder=9)

    # ====================================================
    # 6. MÀN HÌNH ĐIỀU KHIỂN & LIVE-VIEW TABLET
    # ====================================================
    tab_w = 2.9
    tab_h = 1.65
    tab_x = cx - tab_w/2
    tab_y = by0 - 2.15
    
    # Giá đỡ máy tính bảng
    ax.plot([tab_x - 0.25, tab_x + tab_w + 0.25], [tab_y - 0.08, tab_y - 0.08], color='#475569', linewidth=3.5, zorder=4)
    # Thân máy tính bảng
    ax.add_patch(patches.FancyBboxPatch((tab_x, tab_y), tab_w, tab_h, boxstyle="round,pad=0.04,rounding_size=0.12",
                                       facecolor='#0F172A', edgecolor='#334155', linewidth=1.6, zorder=5))
    # Màn hình hiển thị
    ax.add_patch(patches.Rectangle((tab_x + 0.1, tab_y + 0.1), tab_w - 0.2, tab_h - 0.2, 
                                   facecolor='#1E293B', edgecolor='#0284C7', linewidth=1.0, zorder=6))
    ax.add_patch(patches.Rectangle((tab_x + 0.38, tab_y + 0.32), tab_w - 0.76, tab_h - 0.64, 
                                   facecolor='#0F172A', edgecolor='#38BDF8', linestyle=':', linewidth=0.8, zorder=7))
    ax.plot([cx - 0.22, cx + 0.22], [tab_y + tab_h/2, tab_y + tab_h/2], color='#38BDF8', linewidth=0.9, zorder=8)
    ax.plot([cx, cx], [tab_y + tab_h/2 - 0.16, tab_y + tab_h/2 + 0.16], color='#38BDF8', linewidth=0.9, zorder=8)
    ax.add_patch(patches.Circle((tab_x + tab_w - 0.26, tab_y + tab_h/2), 0.13, facecolor='#EF4444', edgecolor='#FFFFFF', linewidth=0.9, zorder=9))
    ax.text(tab_x + 0.2, tab_y + 0.18, 'RAW | 1/125s | f/8.0 | ISO 100 | WB 5500K', color='#38BDF8', fontsize=5.6, weight='bold', zorder=9)

    # ====================================================
    # PHÂN CHIA CÁC KHỐI CHỨC NĂNG ĐÓNG KHUNG ĐỎ (FORMAT ANH MAU.JPG)
    # ====================================================
    red_c = '#D32F2F'
    red_lw = 2.8
    
    # KHUNG 1: HỆ THỐNG CHIẾU SÁNG TRẦN (TOP LIGHTING SECTION)
    ax.add_patch(patches.Rectangle((bx0 - 0.1, by1 - 1.7), box_w + 0.2, 1.85, 
                                   fill=False, edgecolor=red_c, linewidth=red_lw, zorder=30))
    ax.text(bx0 + 0.18, by1 - 0.08, '1', color=red_c, fontsize=20, weight='bold', ha='left', va='top', zorder=31)
    
    # KHUNG 2: CỤM MÁY ẢNH & TRỤC ĐIỀU CHỈNH ĐỘ CAO (CAMERA & COLUMN SECTION)
    ax.add_patch(patches.Rectangle((cx - 2.55, cam_center_y - 2.3), 5.1, 4.4, 
                                   fill=False, edgecolor=red_c, linewidth=red_lw, zorder=30))
    ax.text(cx - 2.35, cam_center_y + 1.95, '2', color=red_c, fontsize=20, weight='bold', ha='left', va='top', zorder=31)
    
    # KHUNG 3: VÁCH VÀ KHUNG TÁN XẠ ÁNH SÁNG (LIGHT REFLECTION & TENT ENCLOSURE)
    ax.add_patch(patches.Rectangle((bx0 - 0.35, by0 - 0.35), box_w + 0.7, box_h + 0.7, 
                                   fill=False, edgecolor=red_c, linewidth=red_lw, linestyle='-', zorder=28))
    ax.text(bx1 + 0.15, by1 + 0.15, '3', color=red_c, fontsize=20, weight='bold', ha='right', va='top', zorder=31)
    
    # KHUNG 4: BÀN ĐẶT MẪU, PHÔNG NỀN VÀ THẺ CHUẨN THANG XÁM (SAMPLE STAGE & GRAYSCALE CARD)
    ax.add_patch(patches.Rectangle((bx0 - 0.1, by0 - 0.1), box_w + 0.2, 1.8, 
                                   fill=False, edgecolor=red_c, linewidth=red_lw, zorder=30))
    ax.text(bx0 + 0.18, by0 + 1.55, '4', color=red_c, fontsize=20, weight='bold', ha='left', va='top', zorder=31)
    
    # KHUNG 5: MÀN HÌNH ĐIỀU KHIỂN & HIỂN THỊ LIVE-VIEW (TABLET CONTROL & MONITORING)
    ax.add_patch(patches.Rectangle((tab_x - 0.35, tab_y - 0.25), tab_w + 0.7, tab_h + 0.5, 
                                   fill=False, edgecolor=red_c, linewidth=red_lw, zorder=30))
    ax.text(tab_x - 0.18, tab_y + tab_h + 0.14, '5', color=red_c, fontsize=20, weight='bold', ha='left', va='top', zorder=31)

    # ====================================================
    # CAPTION VÀ CHÚ THÍCH KHOA HỌC (SCIENTIFIC CAPTION & LEGEND)
    # ====================================================
    caption_title = "Hình 1. Sơ đồ cấu tạo và phân bố các khối chức năng của buồng chụp ảnh thực nghiệm"
    ax.text(cx, -2.8, caption_title, color='#0F172A', fontsize=13.2, weight='bold', ha='center', va='center', zorder=35)
    
    desc_lines = (
        "• Bộ phận 1: Hệ thống đèn LED chiếu sáng trần (ánh sáng trắng 5500K khuếch tán đồng đều)\n"
        "• Bộ phận 2: Cụm máy ảnh Canon EOS & Trục đứng điều chỉnh độ cao (có vạch chia mm/cm cố định cự ly)\n"
        "• Bộ phận 3: Lồng chụp tán xạ ánh sáng (lớp lót bạc hạt mịn phản xạ đa hướng, triệt tiêu bóng đổ)\n"
        "• Bộ phận 4: Bàn đặt mẫu chụp, phông nền đen mờ chống phản quang & thanh chuẩn thang xám chuẩn độ\n"
        "• Bộ phận 5: Thiết bị điều khiển và màn hình hiển thị Live-view thời gian thực (Tablet/Monitor)"
    )
    ax.text(cx, -3.15, desc_lines, color='#334155', fontsize=9.4, ha='center', va='top', linespacing=1.5, zorder=35)
    
    plt.tight_layout()
    
    # Xuất các định dạng file
    pdf_path = "d:/NCKH/Set_up_Camera/So_do_buong_chup.pdf"
    png_path = "d:/NCKH/Set_up_Camera/So_do_buong_chup.png"
    svg_path = "d:/NCKH/Set_up_Camera/So_do_buong_chup.svg"
    
    fig.savefig(pdf_path, format='pdf', bbox_inches='tight', dpi=300)
    fig.savefig(png_path, format='png', bbox_inches='tight', dpi=300)
    fig.savefig(svg_path, format='svg', bbox_inches='tight', dpi=300)
    
    print(f"Exported successfully:\n1. {pdf_path}\n2. {png_path}\n3. {svg_path}")

if __name__ == "__main__":
    create_scientific_diagram()
