# -*- coding: utf-8 -*-
"""
Tạo sơ đồ trực quan minh họa cho mục:
3.2.6.1 Nhánh trích xuất đặc trưng hình ảnh (Deep Visual Stream)
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Calibri']
plt.rcParams['axes.unicode_minus'] = False

fig, ax = plt.subplots(figsize=(14, 6.5), dpi=300)
fig.patch.set_facecolor('white')
ax.set_facecolor('white')
ax.set_xlim(0, 100)
ax.set_ylim(0, 52)
ax.axis('off')

# Tiêu đề
ax.text(50, 48.5, 'SƠ ĐỒ TRỰC QUAN NHÁNH TRÍCH XUẤT ĐẶC TRƯNG HÌNH ẢNH (DEEP VISUAL STREAM)', 
        ha='center', va='center', fontsize=13.5, fontweight='bold', color='#0f172a')
ax.text(50, 45.2, 'Mục 3.2.6.1: Mạng xương sống EfficientNet-V2-S & Global Average Pooling', 
        ha='center', va='center', fontsize=10.5, fontstyle='italic', color='#475569')

def draw_block(ax, x, y, w, h, tag, title, details, color='#f8fafc', border='#3b82f6', tag_color='#1d4ed8'):
    p = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.25,rounding_size=1.2',
                       linewidth=1.8, edgecolor=border, facecolor=color, zorder=2)
    ax.add_patch(p)
    # Tag badge
    ax.text(x + w/2, y + h - 2.2, tag, ha='center', va='center', fontsize=8.5, fontweight='bold',
            color=tag_color, zorder=3)
    # Title
    ax.text(x + w/2, y + h - 6.2, title, ha='center', va='center', fontsize=11, fontweight='bold',
            color='#0f172a', zorder=3)
    # Details
    ax.text(x + w/2, y + (h - 9)/2, details, ha='center', va='center', fontsize=8.8,
            color='#334155', linespacing=1.35, zorder=3)

def draw_arrow(ax, x1, y1, x2, y2, label=''):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->,head_width=0.45,head_length=0.65', color='#2563eb', lw=2),
                zorder=4)
    if label:
        ax.text((x1+x2)/2, (y1+y2)/2 + 2.5, label, ha='center', va='bottom', fontsize=8.2, 
                color='#1e40af', fontweight='bold', linespacing=1.2)

# 1. Ảnh đầu vào
draw_block(ax, 3, 13, 18, 27, 
           'BƯỚC 1: INPUT', 
           'Ảnh RGB Đầu Vào\n(Quả Chanh Dây)', 
           '• Kích thước: 384 × 384 × 3\n• Tách nền quả (Otsu/GrabCut)\n• Chuẩn hóa dải giá trị\n  theo phân phối ImageNet',
           color='#f8fafc', border='#64748b', tag_color='#475569')

draw_arrow(ax, 21.5, 26.5, 27.5, 26.5)

# 2. Backbone
draw_block(ax, 27, 10, 30, 33, 
           'BƯỚC 2: BACKBONE CNN', 
           'Mạng Xương Sống\nEfficientNet-V2-S', 
           '• Pretrained trên ImageNet-1K\n• Gồm các khối Fused-MBConv & MBConv\n• Tự động trích xuất đặc trưng bậc cao:\n   + Độ cong & hình thái khối cầu\n   + Kết cấu vi mô bề mặt vỏ quả\n   + Vết nhăn & độ co ngót theo độ chín\n• Trọng số học sâu: ~21.5M tham số',
           color='#eff6ff', border='#2563eb', tag_color='#1d4ed8')

draw_arrow(ax, 57.5, 26.5, 67.5, 26.5, 'Feature Map\n[12 × 12 × 1280]')

# 3. Pooling
draw_block(ax, 68, 13, 16.5, 27, 
           'BƯỚC 3: POOLING', 
           'AdaptiveAvgPool2d\n(Gộp TB toàn cục)', 
           '• Nén không gian:\n  (12 × 12) → (1 × 1)\n• Giảm số chiều dư thừa\n• Khử phụ thuộc toạ độ\n• Giữ trọn tín hiệu sâu',
           color='#f0fdf4', border='#16a34a', tag_color='#15803d')

draw_arrow(ax, 84, 26.5, 88, 26.5)

# 4. Feature Vector
draw_block(ax, 88.5, 13, 9.5, 27, 
           'OUTPUT', 
           'Vector\nF_deep', 
           '• Kích thước:\n  1.280 chiều\n• Biểu diễn\n  hình thái sâu\n• Sẵn sàng\n  Late Fusion',
           color='#fefce8', border='#ca8a04', tag_color='#a16207')

# Note box at bottom
note_rect = FancyBboxPatch((3, 2.5), 95, 5.8, boxstyle='round,pad=0.25,rounding_size=0.8',
                           linewidth=1.2, edgecolor='#cbd5e1', facecolor='#f8fafc', zorder=2)
ax.add_patch(note_rect)
ax.text(50.5, 5.4, 'Ý nghĩa trong mô hình tổng thể: Nhánh hình ảnh sâu đóng góp 1.280 chiều đặc trưng thị giác cấp cao,\nkết hợp cùng 64 chiều từ nhánh màu sắc (Color-Prior Stream) tạo nên vector 1.344 chiều cho bộ phân loại LDL.',
        ha='center', va='center', fontsize=9, color='#334155', linespacing=1.35)

plt.tight_layout()
plt.savefig('d:/NCKH/hinh_3_2_6_1_deep_visual_stream.png', bbox_inches='tight')
print('SUCCESS')
