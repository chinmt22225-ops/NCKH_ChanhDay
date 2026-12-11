# -*- coding: utf-8 -*-
import matplotlib.pyplot as plt
import numpy as np
import os
import shutil

# Set modern publication font
plt.rcParams['font.family'] = 'Segoe UI'
plt.rcParams['font.size'] = 11
plt.rcParams['axes.unicode_minus'] = False

years = ['2015', '2017', '2019', '2021', '2023', '2024']
x = np.arange(len(years))

area = [1.2, 3.8, 6.5, 9.2, 11.5, 12.6]           # nghìn ha
yield_prod = [15.0, 42.0, 85.0, 125.0, 160.0, 178.5] # nghìn tấn
export_val = [18.5, 38.0, 72.5, 118.6, 165.0, 202.4] # triệu USD

output_dir = r"d:\NCKH"
brain_dir = r"C:\Users\ADMIN\.gemini\antigravity\brain\d2342f19-d748-4e0f-a596-f797e316aceb"

def sync_to_brain(filename):
    src = os.path.join(output_dir, filename)
    dst = os.path.join(brain_dir, filename)
    if os.path.exists(src):
        shutil.copy2(src, dst)

# ==============================================================================
# 1. OPTION 1: COMBO CHART (CHỈNH SỬA TOÀN BỘ KHOẢNG CÁCH NHÃN SỐ TRÁNH CHẠM NHAU)
# ==============================================================================
def create_combo_chart():
    fig, ax1 = plt.subplots(figsize=(11.5, 6.6), dpi=300)
    fig.patch.set_facecolor('#FFFFFF')
    ax1.set_facecolor('#FAFCFF')

    width = 0.33
    
    color_yield = '#0284C7'      # Blue (Sản lượng)
    color_export = '#EA580C'     # Warm Orange (Kim ngạch)
    color_line = '#15803D'       # Emerald Green (Diện tích)

    # Bars on Primary Axis (Sản lượng & Kim ngạch)
    rects1 = ax1.bar(x - width/2, yield_prod, width, label='Sản lượng (nghìn tấn)', 
                     color=color_yield, edgecolor='#0369A1', linewidth=0.8, alpha=0.9, zorder=3)
    rects2 = ax1.bar(x + width/2, export_val, width, label='Kim ngạch xuất khẩu (triệu USD)', 
                     color=color_export, edgecolor='#C2410C', linewidth=0.8, alpha=0.9, zorder=3)

    # Primary Axis setup
    ax1.set_ylabel('Sản lượng (nghìn tấn)  &  Kim ngạch (triệu USD)', fontsize=12, fontweight='bold', color='#1E293B', labelpad=10)
    ax1.set_ylim(0, 275)
    ax1.tick_params(axis='y', labelsize=11, colors='#334155')
    ax1.tick_params(axis='x', labelsize=12, colors='#0F172A')
    ax1.set_xticks(x)
    ax1.set_xticklabels(years, fontweight='bold')
    ax1.grid(axis='y', linestyle='--', alpha=0.5, color='#CBD5E1', zorder=0)

    # Secondary Axis setup (Diện tích canh tác)
    ax2 = ax1.twinx()
    line_area = ax2.plot(x, area, color=color_line, linewidth=3.2, 
                         marker='o', markersize=9, markerfacecolor='white', markeredgewidth=2.6,
                         label='Diện tích canh tác (nghìn ha)', zorder=5)
    
    ax2.set_ylabel('Diện tích canh tác (nghìn ha)', fontsize=12, fontweight='bold', color=color_line, labelpad=12)
    ax2.set_ylim(0, 15.0)
    ax2.tick_params(axis='y', labelsize=11, colors=color_line)
    ax2.spines['right'].set_color(color_line)
    ax2.spines['right'].set_linewidth(1.6)
    ax2.spines['left'].set_color('#334155')
    ax2.spines['top'].set_visible(False)
    ax1.spines['top'].set_visible(False)

    # Bar data labels with anti-collision offsets
    for idx, rect in enumerate(rects1):
        h = rect.get_height()
        # Offset left at year 2015 to give room to center marker
        offset_x = -12 if idx == 0 else (-4 if idx in [4, 5] else 0)
        offset_y = 5
        ax1.annotate(f'{h:.1f}',
                    xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(offset_x, offset_y), textcoords="offset points",
                    ha='center', va='bottom', fontsize=9.5, fontweight='bold', color='#0369A1')

    for idx, rect in enumerate(rects2):
        h = rect.get_height()
        # Offset right at year 2015 to give room to center marker
        offset_x = 14 if idx == 0 else (4 if idx in [4, 5] else 0)
        offset_y = 5
        ax1.annotate(f'{h:.1f}',
                    xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(offset_x, offset_y), textcoords="offset points",
                    ha='center', va='bottom', fontsize=9.5, fontweight='bold', color='#C2410C')

    # Line data labels: clearly floating above marker nodes
    for i, txt in enumerate(area):
        offset_y = 16 if i == 0 else 10
        ax2.annotate(f'{txt:.1f}k ha',
                    xy=(x[i], txt),
                    xytext=(0, offset_y), textcoords="offset points",
                    ha='center', va='bottom', fontsize=9.8, fontweight='bold', color=color_line,
                    bbox=dict(boxstyle='round,pad=0.28', facecolor='#F0FDF4', edgecolor='#86EFAC', alpha=0.95, lw=1))

    # Unified Legend at Top Center
    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    fig.legend(handles1 + handles2, labels1 + labels2, 
               loc='upper center', bbox_to_anchor=(0.5, 0.985), 
               ncol=3, frameon=True, facecolor='#FFFFFF', edgecolor='#CBD5E1', fontsize=11)

    # Chart Title
    plt.title('Tăng trưởng diện tích, sản lượng và kim ngạch xuất khẩu chanh dây Việt Nam (2015 – 2024)',
              fontsize=13.5, fontweight='bold', pad=34, color='#0F172A')

    # Caption / Source at bottom
    fig.text(0.5, 0.015, '(Nguồn tổng hợp: Cục Trồng trọt, 2024; Cục Xuất nhập khẩu, 2025)',
             ha='center', fontsize=10, fontstyle='italic', color='#64748B')

    # Key Takeaways Box
    insight_text = (
        "Giai đoạn 2015 – 2024:\n"
        "• Diện tích:  ↑ 10,5 lần (1,2 → 12,6 nghìn ha)\n"
        "• Sản lượng:  ↑ 11,9 lần (15,0 → 178,5 nghìn tấn)\n"
        "• Kim ngạch: ↑ 10,9 lần (18,5 → 202,4 triệu USD)"
    )
    ax1.text(0.025, 0.63, insight_text, transform=ax1.transAxes,
             fontsize=9.8, va='top', ha='left',
             bbox=dict(boxstyle='round,pad=0.6', facecolor='#FFFFFF', edgecolor='#94A3B8', alpha=0.95, lw=1.2))

    plt.tight_layout(rect=[0, 0.035, 1, 0.94])
    
    png_path = os.path.join(output_dir, 'Bieu_do_Chanh_Day_NCKH_Combo.png')
    pdf_path = os.path.join(output_dir, 'Bieu_do_Chanh_Day_NCKH_Combo.pdf')
    svg_path = os.path.join(output_dir, 'Bieu_do_Chanh_Day_NCKH_Combo.svg')
    
    plt.savefig(png_path, dpi=300, bbox_inches='tight')
    plt.savefig(pdf_path, bbox_inches='tight')
    plt.savefig(svg_path, bbox_inches='tight')
    plt.close()
    
    sync_to_brain('Bieu_do_Chanh_Day_NCKH_Combo.png')
    sync_to_brain('Bieu_do_Chanh_Day_NCKH_Combo.pdf')
    sync_to_brain('Bieu_do_Chanh_Day_NCKH_Combo.svg')
    print('Generated Combo Chart:', png_path)


# ==============================================================================
# 2. OPTION 2: 3-PANELS HORIZONTAL (TIÊU CHUẨN NCKH KHOA HỌC TÁCH BẠCH)
# ==============================================================================
def create_threepanel_chart():
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 5.5), dpi=300)
    fig.patch.set_facecolor('#FFFFFF')
    
    # -------------------------------------------------------------
    # PANEL 1: DIỆN TÍCH CANH TÁC
    # -------------------------------------------------------------
    ax1.set_facecolor('#F8FAFC')
    color1 = '#15803D'
    bars1 = ax1.bar(x, area, width=0.55, color=color1, edgecolor='#166534', alpha=0.88, zorder=3)
    ax1.plot(x, area, color='#14532D', linewidth=2.2, marker='o', markersize=6.5, markerfacecolor='white', markeredgewidth=2, zorder=4)
    
    ax1.set_title('(a) Diện tích canh tác\n(nghìn ha)', fontsize=12.5, fontweight='bold', pad=12, color='#0F172A')
    ax1.set_ylabel('Nghìn ha', fontsize=11, fontweight='bold', color='#1E293B')
    ax1.set_ylim(0, 15.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(years, fontweight='bold', fontsize=11)
    ax1.grid(axis='y', linestyle='--', alpha=0.5, color='#CBD5E1', zorder=0)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    
    for b in bars1:
        h = b.get_height()
        ax1.annotate(f'{h:.1f}', xy=(b.get_x() + b.get_width()/2, h),
                     xytext=(0, 5), textcoords="offset points",
                     ha='center', va='bottom', fontsize=10, fontweight='bold', color='#14532D')
        
    ax1.text(0.05, 0.88, '↑ 10,5 lần', transform=ax1.transAxes, fontsize=11, fontweight='bold', color='#15803D',
             bbox=dict(boxstyle='round,pad=0.3', facecolor='#DCFCE7', edgecolor='#86EFAC', lw=1))

    # -------------------------------------------------------------
    # PANEL 2: SẢN LƯỢNG
    # -------------------------------------------------------------
    ax2.set_facecolor('#F8FAFC')
    color2 = '#0284C7'
    bars2 = ax2.bar(x, yield_prod, width=0.55, color=color2, edgecolor='#0369A1', alpha=0.88, zorder=3)
    ax2.plot(x, yield_prod, color='#075985', linewidth=2.2, marker='s', markersize=6.5, markerfacecolor='white', markeredgewidth=2, zorder=4)
    
    ax2.set_title('(b) Sản lượng chanh dây\n(nghìn tấn)', fontsize=12.5, fontweight='bold', pad=12, color='#0F172A')
    ax2.set_ylabel('Nghìn tấn', fontsize=11, fontweight='bold', color='#1E293B')
    ax2.set_ylim(0, 215)
    ax2.set_xticks(x)
    ax2.set_xticklabels(years, fontweight='bold', fontsize=11)
    ax2.grid(axis='y', linestyle='--', alpha=0.5, color='#CBD5E1', zorder=0)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    
    for b in bars2:
        h = b.get_height()
        ax2.annotate(f'{h:.1f}', xy=(b.get_x() + b.get_width()/2, h),
                     xytext=(0, 5), textcoords="offset points",
                     ha='center', va='bottom', fontsize=10, fontweight='bold', color='#075985')
        
    ax2.text(0.05, 0.88, '↑ 11,9 lần', transform=ax2.transAxes, fontsize=11, fontweight='bold', color='#0284C7',
             bbox=dict(boxstyle='round,pad=0.3', facecolor='#E0F2FE', edgecolor='#7DD3FC', lw=1))

    # -------------------------------------------------------------
    # PANEL 3: KIM NGẠCH XUẤT KHẨU
    # -------------------------------------------------------------
    ax3.set_facecolor('#F8FAFC')
    color3 = '#EA580C'
    bars3 = ax3.bar(x, export_val, width=0.55, color=color3, edgecolor='#C2410C', alpha=0.88, zorder=3)
    ax3.plot(x, export_val, color='#9A3412', linewidth=2.2, marker='^', markersize=7.5, markerfacecolor='white', markeredgewidth=2, zorder=4)
    
    ax3.set_title('(c) Kim ngạch xuất khẩu\n(triệu USD)', fontsize=12.5, fontweight='bold', pad=12, color='#0F172A')
    ax3.set_ylabel('Triệu USD', fontsize=11, fontweight='bold', color='#1E293B')
    ax3.set_ylim(0, 245)
    ax3.set_xticks(x)
    ax3.set_xticklabels(years, fontweight='bold', fontsize=11)
    ax3.grid(axis='y', linestyle='--', alpha=0.5, color='#CBD5E1', zorder=0)
    ax3.spines['top'].set_visible(False)
    ax3.spines['right'].set_visible(False)
    
    for b in bars3:
        h = b.get_height()
        ax3.annotate(f'{h:.1f}', xy=(b.get_x() + b.get_width()/2, h),
                     xytext=(0, 5), textcoords="offset points",
                     ha='center', va='bottom', fontsize=10, fontweight='bold', color='#9A3412')
        
    ax3.text(0.05, 0.88, '↑ 10,9 lần (Vượt 200M$)', transform=ax3.transAxes, fontsize=10.5, fontweight='bold', color='#C2410C',
             bbox=dict(boxstyle='round,pad=0.3', facecolor='#FFEDD5', edgecolor='#FDBA74', lw=1))

    # Master Title & Source
    fig.suptitle('Tăng trưởng diện tích, sản lượng và kim ngạch xuất khẩu chanh dây Việt Nam (2015 – 2024)',
                 fontsize=14, fontweight='bold', y=1.01, color='#0F172A')
    fig.text(0.5, 0.015, '(Nguồn tổng hợp: Cục Trồng trọt, 2024; Cục Xuất nhập khẩu, 2025)',
             ha='center', fontsize=10, fontstyle='italic', color='#64748B')
    
    plt.tight_layout(rect=[0, 0.04, 1, 0.96])
    
    png_path = os.path.join(output_dir, 'Bieu_do_Chanh_Day_NCKH_3Panels.png')
    pdf_path = os.path.join(output_dir, 'Bieu_do_Chanh_Day_NCKH_3Panels.pdf')
    svg_path = os.path.join(output_dir, 'Bieu_do_Chanh_Day_NCKH_3Panels.svg')
    
    plt.savefig(png_path, dpi=300, bbox_inches='tight')
    plt.savefig(pdf_path, bbox_inches='tight')
    plt.savefig(svg_path, bbox_inches='tight')
    plt.close()
    
    sync_to_brain('Bieu_do_Chanh_Day_NCKH_3Panels.png')
    sync_to_brain('Bieu_do_Chanh_Day_NCKH_3Panels.pdf')
    sync_to_brain('Bieu_do_Chanh_Day_NCKH_3Panels.svg')
    print('Generated 3-Panels Chart:', png_path)


# ==============================================================================
# 3. OPTION 3: TỐC ĐỘ TĂNG TRƯỞNG TƯƠNG ĐỐI (KHÔNG CÒN BỊ ĐÈ CHỮ/CHỒNG SỐ)
# ==============================================================================
def create_growth_rate_chart():
    fig, ax = plt.subplots(figsize=(11.5, 6.4), dpi=300)
    fig.patch.set_facecolor('#FFFFFF')
    ax.set_facecolor('#FAFCFF')
    
    area_idx = [v / area[0] * 100 for v in area]
    yield_idx = [v / yield_prod[0] * 100 for v in yield_prod]
    export_idx = [v / export_val[0] * 100 for v in export_val]
    
    color_a = '#15803D' # Green
    color_y = '#0284C7' # Blue
    color_e = '#EA580C' # Orange
    
    ax.plot(x, yield_idx, color=color_y, linewidth=3.2, marker='s', markersize=9,
            markerfacecolor='white', markeredgewidth=2.6, label='Sản lượng (nghìn tấn)', zorder=4)
    ax.plot(x, export_idx, color=color_e, linewidth=3.2, marker='^', markersize=9.5,
            markerfacecolor='white', markeredgewidth=2.6, label='Kim ngạch xuất khẩu (triệu USD)', zorder=4)
    ax.plot(x, area_idx, color=color_a, linewidth=3.2, marker='o', markersize=9,
            markerfacecolor='white', markeredgewidth=2.6, label='Diện tích canh tác (nghìn ha)', zorder=4)
    
    ax.set_ylabel('Chỉ số tăng trưởng (% so với năm 2015 = 100%)', fontsize=12, fontweight='bold', color='#1E293B')
    ax.set_xticks(x)
    ax.set_xticklabels(years, fontweight='bold', fontsize=12)
    ax.grid(axis='y', linestyle='--', alpha=0.5, color='#CBD5E1', zorder=0)
    
    # Extended X and Y limits to host structured badges on the right without overlaps
    ax.set_xlim(-0.35, 6.25)
    ax.set_ylim(80, 1420)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    # --------------------------------------------------------------------------
    # 2024 END-POINT CALLOUT BADGES (CÁC KHUNG CHỈ DẪN TÁCH RỜI HOÀN TOÀN, CÓ MŨI TÊN)
    # --------------------------------------------------------------------------
    # 1. Top Badge: Sản lượng (yield) tại (5, 1190) -> Khung đặt tại y = 1250
    ax.annotate(
        "Sản lượng: ↑ 11,9 lần\n178,5 nghìn tấn (1.190%)",
        xy=(5, yield_idx[-1]), xycoords='data',
        xytext=(5.18, 1250), textcoords='data',
        ha='left', va='center', fontsize=9.8, fontweight='bold', color='#0369A1',
        bbox=dict(boxstyle='round,pad=0.5', facecolor='#F0F9FF', edgecolor='#38BDF8', lw=1.3),
        arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=-0.08", color='#0284C7', lw=1.5)
    )

    # 2. Middle Badge: Kim ngạch XK (export) tại (5, 1094) -> Khung đặt tại y = 1090
    ax.annotate(
        "Kim ngạch: ↑ 10,9 lần\n202,4 triệu USD (1.094%)",
        xy=(5, export_idx[-1]), xycoords='data',
        xytext=(5.18, 1090), textcoords='data',
        ha='left', va='center', fontsize=9.8, fontweight='bold', color='#C2410C',
        bbox=dict(boxstyle='round,pad=0.5', facecolor='#FFF7ED', edgecolor='#FB923C', lw=1.3),
        arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=0", color='#EA580C', lw=1.5)
    )

    # 3. Bottom Badge: Diện tích (area) tại (5, 1050) -> Khung đặt tại y = 930
    ax.annotate(
        "Diện tích: ↑ 10,5 lần\n12,6 nghìn ha (1.050%)",
        xy=(5, area_idx[-1]), xycoords='data',
        xytext=(5.18, 930), textcoords='data',
        ha='left', va='center', fontsize=9.8, fontweight='bold', color='#15803D',
        bbox=dict(boxstyle='round,pad=0.5', facecolor='#F0FDF4', edgecolor='#4ADE80', lw=1.3),
        arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=0.12", color='#15803D', lw=1.5)
    )
    
    ax.legend(loc='upper left', frameon=True, facecolor='#FFFFFF', edgecolor='#CBD5E1', fontsize=11)
    plt.title('Tốc độ tăng trưởng tương đối của ngành chanh dây Việt Nam (2015 = 100%)',
              fontsize=13.5, fontweight='bold', pad=18, color='#0F172A')
    fig.text(0.5, 0.015, '(Nguồn tính toán: Cục Trồng trọt, 2024; Cục Xuất nhập khẩu, 2025)',
             ha='center', fontsize=10, fontstyle='italic', color='#64748B')
    
    plt.tight_layout(rect=[0, 0.035, 1, 0.96])
    
    png_path = os.path.join(output_dir, 'Bieu_do_Chanh_Day_NCKH_IndexGrowth.png')
    pdf_path = os.path.join(output_dir, 'Bieu_do_Chanh_Day_NCKH_IndexGrowth.pdf')
    svg_path = os.path.join(output_dir, 'Bieu_do_Chanh_Day_NCKH_IndexGrowth.svg')
    
    plt.savefig(png_path, dpi=300, bbox_inches='tight')
    plt.savefig(pdf_path, bbox_inches='tight')
    plt.savefig(svg_path, bbox_inches='tight')
    plt.close()
    
    sync_to_brain('Bieu_do_Chanh_Day_NCKH_IndexGrowth.png')
    sync_to_brain('Bieu_do_Chanh_Day_NCKH_IndexGrowth.pdf')
    sync_to_brain('Bieu_do_Chanh_Day_NCKH_IndexGrowth.svg')
    print('Generated Index Growth Chart:', png_path)

if __name__ == '__main__':
    create_combo_chart()
    create_threepanel_chart()
    create_growth_rate_chart()
