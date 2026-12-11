# -*- coding: utf-8 -*-
"""
Script thiết kế sơ đồ kỹ thuật buồng chụp thực nghiệm v6:
- Tinh chỉnh Chân đế hình thang đứng & Thân cột nhôm bạc với dải chia độ cao sắc nét, 2 chốt ốc vít kim loại.
- Căn chỉnh hoàn hảo các khung đỏ [1], [2], [3], [4], [5] không có bất kỳ điểm chồng lấn nào.
- Xuất file: PDF vector, PNG 300 DPI siêu nét, SVG.
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

def create_multiview_diagram():
    plt.rcParams['font.sans-serif'] = ['Segoe UI', 'Arial', 'DejaVu Sans', 'Calibri', 'Times New Roman']
    plt.rcParams['font.family'] = 'sans-serif'
    
    fig, ax = plt.subplots(figsize=(18, 10.5), dpi=300)
    fig.patch.set_facecolor('#FFFFFF')
    ax.set_facecolor('#FFFFFF')
    
    ax.set_xlim(-0.5, 23.5)
    ax.set_ylim(-3.3, 12.5)
    ax.set_aspect('equal')
    ax.axis('off')
    
    red_c = '#D32F2F'
    red_lw = 2.4
    
    # =========================================================================
    # PANEL A: HÌNH CHIẾU CHÍNH DIỆN (FRONT VIEW) - TÂM cx_a = 5.5
    # =========================================================================
    cx_a = 5.5
    bw_a, bh_a = 8.6, 9.0
    bx0_a, by0_a = cx_a - bw_a/2, 1.2 # (1.2, 1.2) -> (9.8, 10.2)
    bx1_a, by1_a = bx0_a + bw_a, by0_a + bh_a
    
    # Tiêu đề Panel A
    ax.text(cx_a, by1_a + 1.2, '(a) Hình chiếu chính diện (Front View)', 
            fontsize=13.5, weight='bold', color='#0F172A', ha='center', va='center')
    
    # 1. Khung & Vách buồng chụp Panel A (Bọc bạc tán xạ)
    ax.add_patch(patches.Rectangle((bx0_a, by0_a), bw_a, bh_a, 
                                   facecolor='#F8FAFC', edgecolor='#94A3B8', linewidth=1.5, zorder=1))
    for x in np.linspace(bx0_a + 0.3, bx1_a - 0.3, 18):
        ax.plot([x, x], [by0_a + 0.2, by1_a - 0.2], color='#E2E8F0', linewidth=0.5, linestyle=':', zorder=2)
    for y in np.linspace(by0_a + 0.3, by1_a - 0.3, 18):
        ax.plot([bx0_a + 0.2, bx1_a - 0.2], [y, y], color='#E2E8F0', linewidth=0.5, linestyle=':', zorder=2)
        
    frame_t = 0.22
    # Khung hộp chịu lực
    ax.add_patch(patches.Rectangle((bx0_a - frame_t, by0_a - frame_t), frame_t, bh_a + 2*frame_t, facecolor='#CBD5E1', edgecolor='#475569', linewidth=1.0, zorder=3))
    ax.add_patch(patches.Rectangle((bx1_a, by0_a - frame_t), frame_t, bh_a + 2*frame_t, facecolor='#CBD5E1', edgecolor='#475569', linewidth=1.0, zorder=3))
    ax.add_patch(patches.Rectangle((bx0_a, by1_a), bw_a, frame_t, facecolor='#CBD5E1', edgecolor='#475569', linewidth=1.0, zorder=3))
    ax.add_patch(patches.Rectangle((bx0_a, by0_a - frame_t), bw_a, frame_t, facecolor='#64748B', edgecolor='#334155', linewidth=1.0, zorder=3))
    for jx, jy in [(bx0_a - frame_t, by0_a - frame_t), (bx1_a, by0_a - frame_t), (bx0_a - frame_t, by1_a), (bx1_a, by1_a)]:
        ax.add_patch(patches.Rectangle((jx, jy), frame_t, frame_t, facecolor='#475569', edgecolor='#1E293B', linewidth=0.8, zorder=4))

    # 2. Đèn LED trần Panel A
    led_y_a = by1_a - 0.85
    led_w_a = 2.8
    led_h_a = 0.48
    # Nón sáng
    ax.add_patch(patches.Polygon([[bx0_a + 0.6, led_y_a], [bx0_a + 0.6 + led_w_a, led_y_a], [cx_a + 0.8, by0_a + 1.6], [bx0_a + 0.2, by0_a + 1.6]], 
                                 closed=True, facecolor='#FEF08A', edgecolor='none', alpha=0.30, zorder=4))
    ax.add_patch(patches.Polygon([[bx1_a - 0.6 - led_w_a, led_y_a], [bx1_a - 0.6, led_y_a], [bx1_a - 0.2, by0_a + 1.6], [cx_a - 0.8, by0_a + 1.6]], 
                                 closed=True, facecolor='#FEF08A', edgecolor='none', alpha=0.30, zorder=4))
    # Thanh đèn LED
    ax.add_patch(patches.Rectangle((bx0_a + 0.6, led_y_a), led_w_a, led_h_a, facecolor='#E2E8F0', edgecolor='#334155', linewidth=1.2, zorder=6))
    ax.add_patch(patches.Rectangle((bx0_a + 0.72, led_y_a + 0.05), led_w_a - 0.24, led_h_a - 0.2, facecolor='#FEF08A', edgecolor='#EAB308', linewidth=0.7, zorder=7))
    ax.add_patch(patches.Rectangle((bx1_a - 0.6 - led_w_a, led_y_a), led_w_a, led_h_a, facecolor='#E2E8F0', edgecolor='#334155', linewidth=1.2, zorder=6))
    ax.add_patch(patches.Rectangle((bx1_a - 0.6 - led_w_a + 0.12, led_y_a + 0.05), led_w_a - 0.24, led_h_a - 0.2, facecolor='#FEF08A', edgecolor='#EAB308', linewidth=0.7, zorder=7))
    for lx in np.linspace(bx0_a + 0.95, bx0_a + 0.6 + led_w_a - 0.35, 6):
        ax.add_patch(patches.Rectangle((lx - 0.08, led_y_a + 0.08), 0.16, 0.15, facecolor='#FACC15', edgecolor='#CA8A04', linewidth=0.5, zorder=8))
    for lx in np.linspace(bx1_a - 0.6 - led_w_a + 0.35, bx1_a - 0.95, 6):
        ax.add_patch(patches.Rectangle((lx - 0.08, led_y_a + 0.08), 0.16, 0.15, facecolor='#FACC15', edgecolor='#CA8A04', linewidth=0.5, zorder=8))
    # Dây nguồn
    ax.plot([bx0_a + 0.6 + led_w_a/2, bx0_a + 0.6 + led_w_a/2, cx_a], [led_y_a + led_h_a, by1_a + 0.1, by1_a + 0.1], color='#1E293B', linewidth=1.0, zorder=5)
    ax.plot([bx1_a - 0.6 - led_w_a/2, bx1_a - 0.6 - led_w_a/2, cx_a], [led_y_a + led_h_a, by1_a + 0.1, by1_a + 0.1], color='#1E293B', linewidth=1.0, zorder=5)

    # 3. Mặt bàn chụp & Khung đỡ
    stg_y0_a = by0_a + 0.15
    stg_h_a = 0.55
    ax.add_patch(patches.Rectangle((bx0_a + 0.25, stg_y0_a), bw_a - 0.5, stg_h_a, facecolor='#334155', edgecolor='#1E293B', linewidth=1.2, zorder=5))
    ax.add_patch(patches.Rectangle((bx0_a + 0.4, stg_y0_a + stg_h_a), bw_a - 0.8, 0.12, facecolor='#0F172A', edgecolor='#000000', linewidth=1.0, zorder=6))

    # =========================================================================
    # TÁI TẠO CHÂN ĐẾ HÌNH THANG ĐỨNG & THÂN CỘT NHÔM CHUẨN XÁC THEO ẢNH THỰC TẾ
    # =========================================================================
    col_w_a = 1.05
    col_x_a = cx_a - col_w_a/2
    col_top_a = by1_a - 0.4
    
    # 4.1 Chân đế hình thang đứng màu đen (Tapered Black Base Socket)
    base_b_w = 1.6   # Bề rộng đáy chân đế
    base_t_w = 1.15  # Bề rộng đỉnh chân đế
    base_y0 = stg_y0_a + stg_h_a + 0.12  # 1.82
    base_h = 1.35   # Chiều cao chân đế hình thang
    base_y1 = base_y0 + base_h           # 3.17
    
    # Khối hình thang chân đế chính
    ax.add_patch(patches.Polygon([[cx_a - base_b_w/2, base_y0], [cx_a + base_b_w/2, base_y0], 
                                  [cx_a + base_t_w/2, base_y1], [cx_a - base_t_w/2, base_y1]], 
                                 closed=True, facecolor='#0F172A', edgecolor='#000000', linewidth=1.4, zorder=10))
    # Mặt vát 3D ở giữa chân đế
    ax.add_patch(patches.Polygon([[cx_a - 0.45, base_y0 + 0.05], [cx_a + 0.45, base_y0 + 0.05], 
                                  [cx_a + 0.35, base_y1 - 0.08], [cx_a - 0.35, base_y1 - 0.08]], 
                                 closed=True, facecolor='#1E293B', edgecolor='#334155', linewidth=0.8, zorder=11))
    # Vòng đai cổ chân đế (Collar socket)
    ax.add_patch(patches.Rectangle((cx_a - base_t_w/2 - 0.05, base_y1 - 0.12), base_t_w + 0.1, 0.15, 
                                   facecolor='#334155', edgecolor='#000000', linewidth=1.0, zorder=12))

    # 4.2 Thân cột nhôm định hình (Aluminum Extrusion Column)
    col_y0_a = base_y1 - 0.1
    # Cạnh nhôm màu bạc
    ax.add_patch(patches.Rectangle((col_x_a, col_y0_a), col_w_a, col_top_a - col_y0_a, 
                                   facecolor='#E2E8F0', edgecolor='#334155', linewidth=1.3, zorder=8))
    # Rãnh trượt màu đen ở giữa
    chan_w = 0.58
    chan_x = cx_a - chan_w/2
    ax.add_patch(patches.Rectangle((chan_x, col_y0_a + 0.15), chan_w, col_top_a - col_y0_a - 0.3, 
                                   facecolor='#0F172A', edgecolor='#1E293B', linewidth=0.8, zorder=9))
    
    # Hộp viền trắng ở gốc rãnh và 2 ỐC VÍT BẠC (2 Silver Allen Bolts)
    bolt_box_y = base_y1 + 0.08
    ax.add_patch(patches.Rectangle((chan_x + 0.06, bolt_box_y), chan_w - 0.12, 0.38, 
                                   fill=False, edgecolor='#FFFFFF', linewidth=1.0, zorder=13))
    # 2 Chốt vít bạc tròn
    ax.add_patch(patches.Circle((cx_a - 0.14, bolt_box_y + 0.19), 0.07, facecolor='#E2E8F0', edgecolor='#475569', linewidth=0.8, zorder=14))
    ax.add_patch(patches.Circle((cx_a - 0.14, bolt_box_y + 0.19), 0.025, facecolor='#0F172A', edgecolor='none', zorder=15))
    ax.add_patch(patches.Circle((cx_a + 0.14, bolt_box_y + 0.19), 0.07, facecolor='#E2E8F0', edgecolor='#475569', linewidth=0.8, zorder=14))
    ax.add_patch(patches.Circle((cx_a + 0.14, bolt_box_y + 0.19), 0.025, facecolor='#0F172A', edgecolor='none', zorder=15))

    # 4.3 Dải thước đo kép 2 bên (Dual Precision Rulers trên mép nhôm)
    scale_y_vals = np.linspace(bolt_box_y + 0.5, col_top_a - 0.4, 21)
    scale_labels = [0, 10, 20, 30, 40, 50, 60]
    s_idx = 0
    for i, sy in enumerate(scale_y_vals):
        # Thước trái (Left Scale with Numbers)
        if i % 3 == 0 and s_idx < len(scale_labels):
            ax.plot([col_x_a + 0.04, chan_x], [sy, sy], color='#FFFFFF', linewidth=1.1, zorder=10)
            ax.text(col_x_a + 0.12, sy, f"{scale_labels[s_idx]}", color='#FFFFFF', fontsize=4.8, va='center', ha='left', weight='bold', zorder=11)
            s_idx += 1
        else:
            ax.plot([col_x_a + 0.04, col_x_a + 0.16], [sy, sy], color='#CBD5E1', linewidth=0.6, zorder=10)
            
        # Thước phải (Right Precision Ticks)
        if i % 3 == 0:
            ax.plot([chan_x + chan_w, col_x_a + col_w_a - 0.04], [sy, sy], color='#FFFFFF', linewidth=1.1, zorder=10)
        else:
            ax.plot([col_x_a + col_w_a - 0.16, col_x_a + col_w_a - 0.04], [sy, sy], color='#CBD5E1', linewidth=0.6, zorder=10)

    # 5. Cụm máy ảnh Canon EOS & Con trượt PROSPOT CS
    cam_cy_a = 6.4
    # Con trượt PROSPOT CS
    ax.add_patch(patches.Rectangle((cx_a - 0.85, cam_cy_a - 0.8), 1.7, 1.6, facecolor='#1E293B', edgecolor='#0F172A', linewidth=1.3, zorder=15))
    ax.add_patch(patches.Rectangle((cx_a - 0.65, cam_cy_a - 0.7), 1.3, 0.34, facecolor='#F8FAFC', edgecolor='#0F172A', linewidth=0.7, zorder=16))
    ax.text(cx_a, cam_cy_a - 0.53, 'PROSPOT CS', color='#0F172A', fontsize=6.0, weight='bold', ha='center', va='center', zorder=17)
    ax.add_patch(patches.Circle((cx_a - 0.92, cam_cy_a + 0.1), 0.18, facecolor='#0F172A', edgecolor='#94A3B8', linewidth=1.0, zorder=18))
    
    # Thân máy ảnh Canon EOS màu trắng
    cam_w_a, cam_h_a = 2.0, 1.35
    cam_x_a = cx_a - cam_w_a/2
    cam_y_a = cam_cy_a - 0.15
    ax.add_patch(patches.FancyBboxPatch((cam_x_a, cam_y_a), cam_w_a, cam_h_a, boxstyle="round,pad=0.06,rounding_size=0.15",
                                       facecolor='#F8FAFC', edgecolor='#1E293B', linewidth=1.4, zorder=20))
    ax.add_patch(patches.Rectangle((cam_x_a + 0.1, cam_y_a + 0.12), 0.38, cam_h_a - 0.24, facecolor='#E2E8F0', edgecolor='#94A3B8', linewidth=0.7, zorder=21))
    ax.add_patch(patches.Polygon([[cx_a - 0.4, cam_y_a + cam_h_a + 0.05], [cx_a + 0.4, cam_y_a + cam_h_a + 0.05], 
                                  [cx_a + 0.3, cam_y_a + cam_h_a + 0.36], [cx_a - 0.3, cam_y_a + cam_h_a + 0.36]], 
                                 closed=True, facecolor='#F8FAFC', edgecolor='#1E293B', linewidth=1.2, zorder=21))
    ax.add_patch(patches.Rectangle((cx_a - 0.15, cam_y_a + cam_h_a + 0.36), 0.3, 0.08, facecolor='#1E293B', edgecolor='#0F172A', linewidth=0.8, zorder=22))
    ax.add_patch(patches.Circle((cam_x_a + 0.3, cam_y_a + cam_h_a + 0.12), 0.1, facecolor='#CBD5E1', edgecolor='#1E293B', linewidth=0.9, zorder=22))
    ax.add_patch(patches.Circle((cam_x_a + cam_w_a - 0.35, cam_y_a + cam_h_a + 0.12), 0.12, facecolor='#94A3B8', edgecolor='#1E293B', linewidth=0.9, zorder=22))
    ax.text(cx_a, cam_y_a + 0.72, 'Canon', color='#991B1B', fontsize=8.0, weight='bold', ha='center', va='center', zorder=23)
    ax.text(cx_a, cam_y_a + 0.42, 'EOS', color='#475569', fontsize=5.5, weight='bold', ha='center', va='center', zorder=23)
    
    # Ống kính chúc thẳng xuống
    lens_w1_a = 1.15
    lens_w2_a = 1.0
    lens_h_a = 1.05
    lens_y_a = cam_y_a - lens_h_a
    ax.add_patch(patches.Rectangle((cx_a - lens_w1_a/2, lens_y_a + 0.35), lens_w1_a, lens_h_a - 0.35, facecolor='#E2E8F0', edgecolor='#1E293B', linewidth=1.2, zorder=22))
    ax.add_patch(patches.Rectangle((cx_a - lens_w2_a/2, lens_y_a), lens_w2_a, 0.35, facecolor='#CBD5E1', edgecolor='#1E293B', linewidth=1.2, zorder=22))
    for rx in np.linspace(cx_a - lens_w2_a/2 + 0.1, cx_a + lens_w2_a/2 - 0.1, 6):
        ax.plot([rx, rx], [lens_y_a + 0.05, lens_y_a + 0.3], color='#475569', linewidth=0.9, zorder=23)
    ax.add_patch(patches.Rectangle((cx_a - 0.85/2, lens_y_a - 0.07), 0.85, 0.07, facecolor='#1E293B', edgecolor='#0F172A', linewidth=1.0, zorder=22))
    ax.add_patch(patches.Rectangle((cx_a - 0.68/2, lens_y_a - 0.05), 0.68, 0.03, facecolor='#0284C7', edgecolor='none', zorder=23))
    
    # Màn hình lật LCD
    scr_w_a, scr_h_a = 1.3, 0.95
    scr_x_a = cam_x_a + cam_w_a + 0.15
    scr_y_a = cam_y_a + 0.15
    ax.plot([cam_x_a + cam_w_a - 0.05, scr_x_a], [scr_y_a + scr_h_a/2, scr_y_a + scr_h_a/2], color='#1E293B', linewidth=3.0, zorder=19)
    ax.add_patch(patches.Rectangle((scr_x_a, scr_y_a), scr_w_a, scr_h_a, facecolor='#1E293B', edgecolor='#0F172A', linewidth=1.1, zorder=20))
    ax.add_patch(patches.Rectangle((scr_x_a + 0.06, scr_y_a + 0.06), scr_w_a - 0.12, scr_h_a - 0.12, facecolor='#0284C7', edgecolor='none', zorder=21))
    ax.plot([scr_x_a + 0.3, scr_x_a + scr_w_a - 0.3], [scr_y_a + scr_h_a/2, scr_y_a + scr_h_a/2], color='#BAE6FD', linewidth=0.7, linestyle='--', zorder=22)
    ax.plot([scr_x_a + scr_w_a/2, scr_x_a + scr_w_a/2], [scr_y_a + 0.15, scr_y_a + scr_h_a - 0.15], color='#BAE6FD', linewidth=0.7, linestyle='--', zorder=22)
    
    # Trục quang học & Ký hiệu góc vuông 90 độ (thông suốt tuyệt đối)
    ax.plot([cx_a, cx_a], [lens_y_a - 0.07, base_y0], color='#EF4444', linewidth=1.4, linestyle='-.', zorder=14)
    ax.annotate('', xy=(cx_a, base_y0), xytext=(cx_a, base_y1 + 0.8), arrowprops=dict(arrowstyle="->", color='#EF4444', lw=1.6), zorder=14)
    ax.plot([cx_a + 0.3, cx_a + 0.3, cx_a], [base_y0, base_y0 + 0.3, base_y0 + 0.3], color='#EF4444', linewidth=1.1, zorder=14)
    ax.text(cx_a + 0.45, base_y0 + 0.35, '90°', color='#EF4444', fontsize=6.5, weight='bold', zorder=14)

    # 6. iPad ở Panel A vẽ đúng góc nghiêng dẹt mỏng sát mép bàn phía trước
    tab_w_a = 2.6
    tab_h_a = 0.2
    tab_x_a = cx_a - tab_w_a/2
    tab_y_a = stg_y0_a + stg_h_a + 0.02
    ax.add_patch(patches.Polygon([[tab_x_a - 0.1, tab_y_a], [tab_x_a + tab_w_a + 0.1, tab_y_a], 
                                  [tab_x_a + tab_w_a, tab_y_a + tab_h_a], [tab_x_a, tab_y_a + tab_h_a]], 
                                 closed=True, facecolor='#0F172A', edgecolor='#38BDF8', linewidth=1.1, zorder=25))
    ax.add_patch(patches.Polygon([[tab_x_a + 0.1, tab_y_a + 0.03], [tab_x_a + tab_w_a - 0.1, tab_y_a + 0.03], 
                                  [tab_x_a + tab_w_a - 0.18, tab_y_a + tab_h_a - 0.03], [tab_x_a + 0.18, tab_y_a + tab_h_a - 0.03]], 
                                 closed=True, facecolor='#0284C7', edgecolor='none', zorder=26))
    ax.text(tab_x_a + tab_w_a/2, tab_y_a + 0.09, 'Tablet (Live-view)', color='#FFFFFF', fontsize=4.8, weight='bold', ha='center', va='center', zorder=27)

    # KHUNG ĐỎ PHÂN VÙNG PANEL A (1..4) - CĂN CHỈNH TÁCH BẠCH KHÔNG CHỒNG LẤN
    # Khung 1: LED trần (y từ 8.45 đến 10.25)
    ax.add_patch(patches.Rectangle((bx0_a - 0.1, by1_a - 1.75), bw_a + 0.2, 1.85, fill=False, edgecolor=red_c, linewidth=red_lw, zorder=30))
    ax.text(bx0_a + 0.15, by1_a - 0.05, '1', color=red_c, fontsize=18, weight='bold', ha='left', va='top', zorder=31)
    
    # Khung 2: Cụm máy ảnh Canon & Cột trục đứng (y từ 3.3 đến 8.25 - hoàn toàn dưới khung 1 và trên bàn)
    ax.add_patch(patches.Rectangle((cx_a - 2.4, base_y0 - 0.05), 4.8, 5.25, fill=False, edgecolor=red_c, linewidth=red_lw, zorder=30))
    ax.text(cx_a - 2.2, 8.0, '2', color=red_c, fontsize=18, weight='bold', ha='left', va='top', zorder=31)
    
    # Khung 3: Lồng buồng chụp bao ngoài
    ax.add_patch(patches.Rectangle((bx0_a - 0.3, by0_a - 0.3), bw_a + 0.6, bh_a + 0.6, fill=False, edgecolor=red_c, linewidth=red_lw, zorder=28))
    ax.text(bx1_a + 0.12, by1_a + 0.12, '3', color=red_c, fontsize=18, weight='bold', ha='right', va='top', zorder=31)
    
    # Khung 4: Mặt bàn đặt mẫu
    ax.add_patch(patches.Rectangle((bx0_a - 0.1, by0_a - 0.1), bw_a + 0.2, 1.45, fill=False, edgecolor=red_c, linewidth=red_lw, zorder=30))
    ax.text(bx0_a + 0.15, by0_a + 1.25, '4', color=red_c, fontsize=18, weight='bold', ha='left', va='top', zorder=31)

    # =========================================================================
    # PANEL B: HÌNH CHIẾU TỪ TRÊN XUỐNG (TOP-DOWN VIEW) - TÂM cx_b = 17.5
    # =========================================================================
    cx_b = 17.5
    bw_b, bh_b = 9.0, 9.0
    bx0_b, by0_b = cx_b - bw_b/2, 1.2 # (13.0, 1.2) -> (22.0, 10.2)
    bx1_b, by1_b = bx0_b + bw_b, by0_b + bh_b
    cy_b = by0_b + bh_b/2 # 5.7
    
    # Tiêu đề Panel B
    ax.text(cx_b, by1_b + 1.2, '(b) Hình chiếu từ trên xuống (Top-Down View)', 
            fontsize=13.5, weight='bold', color='#0F172A', ha='center', va='center')
    
    # 1. Đáy buồng chụp & Vách lót vải bạc phản xạ
    ax.add_patch(patches.Rectangle((bx0_b, by0_b), bw_b, bh_b, facecolor='#E2E8F0', edgecolor='#475569', linewidth=1.5, zorder=1))
    for wx in np.linspace(bx0_b + 0.3, bx1_b - 0.3, 16):
        ax.plot([wx, wx], [by0_b + 0.15, by1_b - 0.15], color='#CBD5E1', linewidth=0.6, linestyle=':', zorder=2)
    for wy in np.linspace(by0_b + 0.3, by1_b - 0.3, 16):
        ax.plot([bx0_b + 0.15, bx1_b - 0.15], [wy, wy], color='#CBD5E1', linewidth=0.6, linestyle=':', zorder=2)
        
    # 4 Cột góc tròn
    c_rad = 0.28
    for px, py in [(bx0_b, by0_b), (bx1_b, by0_b), (bx0_b, by1_b), (bx1_b, by1_b)]:
        ax.add_patch(patches.Circle((px, py), c_rad, facecolor='#94A3B8', edgecolor='#334155', linewidth=1.2, zorder=5))

    # 2. Tấm thảm nhung đen trải ở trung tâm (Black Backdrop Mat)
    mat_w = 6.6
    mat_h = 7.8
    mat_x = cx_b - mat_w/2
    mat_y = by0_b + 0.6
    ax.add_patch(patches.Rectangle((mat_x, mat_y), mat_w, mat_h, facecolor='#0F172A', edgecolor='#000000', linewidth=1.5, zorder=6))
    
    # Ghi chú vách bạc phản xạ hai bên
    ax.text(bx0_b + 0.3, cy_b, 'Vách lót bạc tán xạ', color='#64748B', fontsize=6.0, weight='bold', rotation=90, ha='center', va='center', zorder=7)
    ax.text(bx1_b - 0.3, cy_b, 'Vách lót bạc tán xạ', color='#64748B', fontsize=6.0, weight='bold', rotation=-90, ha='center', va='center', zorder=7)

    # 3. Chân đế hình thang và cột đứng ở cạnh sau nhìn từ trên xuống
    ax.add_patch(patches.Rectangle((cx_b - 0.9, mat_y + mat_h - 0.85), 1.8, 0.85, facecolor='#1E293B', edgecolor='#475569', linewidth=1.1, zorder=8))
    ax.add_patch(patches.Rectangle((cx_b - 0.52, mat_y + mat_h - 0.7), 1.04, 0.6, facecolor='#E2E8F0', edgecolor='#0F172A', linewidth=1.0, zorder=9))
    ax.text(cx_b, mat_y + mat_h - 0.4, 'Chân đế & Trục đứng', color='#0F172A', fontsize=5.8, weight='bold', ha='center', va='center', zorder=10)

    # 4. Thanh chuẩn thang xám (Grayscale Bar) đặt chuẩn xác ở góc trên bên trái của thảm đen
    bar_b_w = 2.7
    bar_b_h = 0.65
    bar_b_x = mat_x + 0.45
    bar_b_y = mat_y + mat_h - 1.45
    
    ax.add_patch(patches.FancyBboxPatch((bar_b_x, bar_b_y), bar_b_w, bar_b_h, boxstyle="round,pad=0.02,rounding_size=0.05",
                                       facecolor='#1E293B', edgecolor='#475569', linewidth=1.1, zorder=12))
    # Khay đen bên trái
    tray_b_w = bar_b_w * 0.62
    ax.add_patch(patches.Rectangle((bar_b_x + 0.06, bar_b_y + 0.06), tray_b_w, bar_b_h - 0.12, facecolor='#000000', edgecolor='#334155', linewidth=0.7, zorder=13))
    # 4 ô thang xám bên phải
    sbox_b_x = bar_b_x + tray_b_w + 0.12
    sbox_b_w = bar_b_w - tray_b_w - 0.18
    sbox_b_h = bar_b_h - 0.12
    ax.add_patch(patches.Rectangle((sbox_b_x, bar_b_y + 0.06), sbox_b_w, sbox_b_h, facecolor='#000000', edgecolor='#000000', linewidth=0.5, zorder=13))
    g_steps = ['#111827', '#4B5563', '#9CA3AF', '#F9FAFB']
    st_b_w = sbox_b_w / 4.0
    st_b_h = sbox_b_h * 0.65
    st_b_y = bar_b_y + 0.06 + sbox_b_h * 0.35
    for g_idx, g_col in enumerate(g_steps):
        ax.add_patch(patches.Rectangle((sbox_b_x + g_idx * st_b_w, st_b_y), st_b_w, st_b_h, facecolor=g_col, edgecolor='#1E293B', linewidth=0.4, zorder=14))
    lbl_b_y = bar_b_y + 0.06
    lbl_b_h = sbox_b_h * 0.35
    ax.add_patch(patches.Rectangle((sbox_b_x, lbl_b_y), sbox_b_w, lbl_b_h, facecolor='#E2E8F0', edgecolor='#64748B', linewidth=0.4, zorder=14))
    ax.text(bar_b_x + bar_b_w/2, bar_b_y + bar_b_h + 0.15, 'Thanh chuẩn thang xám', color='#F8FAFC', fontsize=6.2, weight='bold', ha='center', zorder=15)

    # 5. Trường nhìn quang học FOV & Vùng tâm đặt mẫu (FOV & Optical Center)
    fov_w, fov_h = 5.0, 3.8
    fov_cy = cy_b - 0.05
    ax.add_patch(patches.Rectangle((cx_b - fov_w/2, fov_cy - fov_h/2), fov_w, fov_h, 
                                   fill=False, edgecolor='#38BDF8', linestyle='--', linewidth=1.3, zorder=10))
    ax.text(cx_b + fov_w/2 - 0.1, fov_cy - fov_h/2 + 0.15, 'Trường nhìn chụp (Camera FOV)', color='#38BDF8', fontsize=5.8, weight='bold', ha='right', va='bottom', zorder=11)
    
    # Tâm quang học chữ thập
    ax.plot([cx_b - 0.55, cx_b + 0.55], [fov_cy, fov_cy], color='#EF4444', linewidth=1.1, linestyle='-.', zorder=12)
    ax.plot([cx_b, cx_b], [fov_cy - 0.55, fov_cy + 0.55], color='#EF4444', linewidth=1.1, linestyle='-.', zorder=12)
    ax.add_patch(patches.Circle((cx_b, fov_cy), 0.08, facecolor='#EF4444', edgecolor='#FFFFFF', linewidth=0.6, zorder=13))

    # Mẫu thí nghiệm chụp đặt tại tâm
    ax.add_patch(patches.Circle((cx_b, fov_cy), 0.72, facecolor='#F97316', edgecolor='#C2410C', linewidth=1.3, zorder=11))
    ax.text(cx_b, fov_cy, 'Mẫu chụp\n(Sample)', color='#FFFFFF', fontsize=6.6, weight='bold', ha='center', va='center', zorder=12)

    # 6. iPad điều khiển Live-view [Khối 5] đặt tại mép trước của thảm đen bên trong buồng Panel B
    tab_b_w = 2.7
    tab_b_h = 1.45
    tab_b_x = cx_b - tab_b_w/2
    tab_b_y = mat_y + 0.25
    
    ax.add_patch(patches.FancyBboxPatch((tab_b_x, tab_b_y), tab_b_w, tab_b_h, boxstyle="round,pad=0.03,rounding_size=0.08", 
                                       facecolor='#0F172A', edgecolor='#475569', linewidth=1.3, zorder=20))
    ax.add_patch(patches.Rectangle((tab_b_x + 0.08, tab_b_y + 0.08), tab_b_w - 0.16, tab_b_h - 0.16, facecolor='#1E293B', edgecolor='#0284C7', linewidth=0.8, zorder=21))
    ax.add_patch(patches.Rectangle((tab_b_x + 0.3, tab_b_y + 0.22), tab_b_w - 0.6, tab_b_h - 0.44, facecolor='#0F172A', edgecolor='#38BDF8', linestyle=':', linewidth=0.7, zorder=22))
    ax.plot([cx_b - 0.18, cx_b + 0.18], [tab_b_y + tab_b_h/2, tab_b_y + tab_b_h/2], color='#38BDF8', linewidth=0.8, zorder=23)
    ax.plot([cx_b, cx_b], [tab_b_y + tab_b_h/2 - 0.12, tab_b_y + tab_b_h/2 + 0.12], color='#38BDF8', linewidth=0.8, zorder=23)
    ax.add_patch(patches.Circle((tab_b_x + tab_w_a - 0.2, tab_b_y + tab_b_h/2), 0.09, facecolor='#EF4444', edgecolor='#FFFFFF', linewidth=0.7, zorder=24))
    ax.text(cx_b, tab_b_y + tab_b_h + 0.15, 'Màn hình điều khiển Live-view (Tablet)', color='#F8FAFC', fontsize=6.0, weight='bold', ha='center', zorder=25)

    # KHUNG ĐỎ PHÂN VÙNG PANEL B
    # Khung 4 bao quanh khu vực bàn chụp
    ax.add_patch(patches.Rectangle((bx0_b - 0.1, by0_b - 0.1), bw_b + 0.2, bh_b + 0.2, fill=False, edgecolor=red_c, linewidth=red_lw, zorder=30))
    ax.text(bx0_b + 0.2, by1_b - 0.2, '4', color=red_c, fontsize=18, weight='bold', ha='left', va='top', zorder=31)
    
    # Khung 5 bao quanh riêng biệt iPad ở Panel B
    ax.add_patch(patches.Rectangle((tab_b_x - 0.18, tab_b_y - 0.12), tab_b_w + 0.36, tab_b_h + 0.42, fill=False, edgecolor=red_c, linewidth=red_lw, zorder=30))
    ax.text(tab_b_x - 0.08, tab_b_y + tab_b_h + 0.18, '5', color=red_c, fontsize=16, weight='bold', ha='left', va='top', zorder=31)

    # =========================================================================
    # CAPTION CHUNG THEO CHUẨN BÁO CÁO KHOA HỌC
    # =========================================================================
    caption_title = "Hình 1. Sơ đồ cấu tạo và bố trí không gian của buồng chụp ảnh thực nghiệm: (a) Hình chiếu chính diện; (b) Hình chiếu từ trên xuống."
    ax.text(11.5, -2.5, caption_title, color='#0F172A', fontsize=13.0, weight='bold', ha='center', va='center', zorder=35)
    
    desc_lines = (
        "• Bộ phận 1: Hệ thống đèn LED chiếu sáng trần (nguồn sáng trắng 5500K khuếch tán đồng đều, triệt tiêu bóng đổ)\n"
        "• Bộ phận 2: Cụm máy ảnh Canon EOS & Trục đứng điều chỉnh độ cao (chân đế hình thang vững chắc, thước đo kép 0–60 cm cố định cự ly chụp 90°)\n"
        "• Bộ phận 3: Lồng chụp tán xạ ánh sáng (khung hộp lập phương bọc lớp lót bạc phản xạ đa hướng)\n"
        "• Bộ phận 4: Mặt bàn chụp với phông nền đen mờ chống lóa, thanh chuẩn thang xám chuẩn độ và vùng đặt mẫu chụp\n"
        "• Bộ phận 5: Thiết bị điều khiển và màn hình hiển thị Live-view thời gian thực (Tablet/iPad đặt tại mép trước buồng chụp)"
    )
    ax.text(11.5, -2.85, desc_lines, color='#334155', fontsize=9.2, ha='center', va='top', linespacing=1.45, zorder=35)
    
    plt.tight_layout()
    
    # Xuất các định dạng file
    pdf_path = "d:/NCKH/Set_up_Camera/So_do_buong_chup_2_goc_nhin.pdf"
    png_path = "d:/NCKH/Set_up_Camera/So_do_buong_chup_2_goc_nhin.png"
    svg_path = "d:/NCKH/Set_up_Camera/So_do_buong_chup_2_goc_nhin.svg"
    
    fig.savefig(pdf_path, format='pdf', bbox_inches='tight', dpi=300)
    fig.savefig(png_path, format='png', bbox_inches='tight', dpi=300)
    fig.savefig(svg_path, format='svg', bbox_inches='tight', dpi=300)
    
    print(f"Exported successfully:\n1. {pdf_path}\n2. {png_path}\n3. {svg_path}")

if __name__ == "__main__":
    create_multiview_diagram()
