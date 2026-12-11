# -*- coding: utf-8 -*-
"""
Tạo biểu đồ khoa học minh họa:
Quy trình chuyển đổi từ ảnh quả chanh dây sang phân phối xác suất hình chuông (LDL Gaussian Target Distribution)
phục vụ huấn luyện mô hình học sâu.
"""

import os
import sys
if sys.platform.startswith("win"):
    sys.stdout.reconfigure(encoding="utf-8")

import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.gridspec import GridSpec
from PIL import Image

def generate_master_ldl_pipeline_diagram():
    # Cấu hình phong cách đồ họa khoa học
    plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
    plt.rcParams['axes.edgecolor'] = '#333333'
    plt.rcParams['axes.linewidth'] = 1.0

    fig = plt.figure(figsize=(18, 10.5), facecolor='white', dpi=300)
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1.1, 1.3], hspace=0.32, wspace=0.25)

    # Dữ liệu cấu hình
    c10 = np.array([5, 15, 25, 35, 45, 55, 65, 75, 85, 95], dtype=float)
    names10 = ["0-10%", "10-20%", "20-30%", "30-40%", "40-50%", "50-60%", "60-70%", "70-80%", "80-90%", "90-100%"]
    sigma = 4.0

    def get_gaussian_target(r, centers, s=4.0):
        diff = centers - r
        t = np.exp(- (diff ** 2) / (2.0 * (s ** 2)))
        return t / np.sum(t)

    # -------------------------------------------------------------
    # 1. PANEL A: NGHỊCH LÝ GÁN NHÃN CỨNG (ONE-HOT) VS HỌC PHÂN BỐ NHÃN (LDL)
    # -------------------------------------------------------------
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_title("A. Giới Hạn Của Gán Nhãn Cứng (One-Hot)\nvs Nguyên Tắc Phân Bố Nhãn (LDL)", fontsize=11, fontweight='bold', pad=10, color='#1A365D')
    
    r_test = 49.0
    t_gauss = get_gaussian_target(r_test, c10, sigma)
    one_hot = np.zeros(10)
    one_hot[4] = 1.0 # 40-50%

    x = np.arange(10)
    width = 0.38
    ax1.bar(x - width/2, one_hot, width, label='Nhãn cứng One-Hot (Lớp 40-50%)', color='#E53E3E', alpha=0.85)
    ax1.bar(x + width/2, t_gauss, width, label='Nhãn phân phối chuẩn LDL (σ=4%)', color='#319795', alpha=0.85)
    
    # Đường cong Gauss liên tục
    x_cont = np.linspace(0, 9, 200)
    r_cont = np.linspace(0, 100, 200)
    g_cont = np.exp(- ((r_cont - r_test)**2) / (2 * sigma**2))
    g_cont = g_cont / np.max(g_cont) * np.max(t_gauss)
    ax1.plot(x_cont, g_cont, color='#234E52', linewidth=2.0, linestyle='--')

    ax1.set_xticks(x)
    ax1.set_xticklabels(names10, rotation=45, ha='right', fontsize=8)
    ax1.set_ylabel("Giá trị nhãn mục tiêu gán cho máy", fontsize=9, fontweight='bold')
    ax1.set_ylim(0, 1.15)
    ax1.legend(fontsize=8, loc='upper right')
    ax1.grid(axis='y', alpha=0.3, linestyle=':')

    # Chú thích giải thích
    ax1.text(0.04, 0.75, f"Quả thực tế r = {r_test}%\n• One-Hot: Ép nhãn cứng 40-50% = 1.0,\n  bỏ qua hoàn toàn nhóm 50-60%!\n• LDL: Phân phối chuẩn Gauss lan tỏa,\n  nhóm 40-50% = {t_gauss[4]*100:.1f}%, 50-60% = {t_gauss[5]*100:.1f}%", 
             transform=ax1.transAxes, fontsize=8, verticalalignment='top',
             bbox=dict(boxstyle='round,pad=0.5', facecolor='#FEFCBF', edgecolor='#D69E2E', alpha=0.9))

    # -------------------------------------------------------------
    # 2. PANEL B: QUY TRÌNH TOÁN HỌC CHUYỂN ĐỔI TỪ ĐỘ CHÍN SANG PHÂN PHỐI CHUẨN
    # -------------------------------------------------------------
    ax2 = fig.add_subplot(gs[0, 1:])
    ax2.set_title("B. Quy Trình Toán Học Chuyển Đổi Nhãn Độ Chín Sang Phân Phối Chuẩn Hình Chuông Gauss", fontsize=11, fontweight='bold', pad=10, color='#1A365D')
    ax2.axis('off')

    # Vẽ sơ đồ dòng chảy toán học (Workflow Diagram)
    # Box 1: Ảnh quả chanh dây
    rect1 = patches.FancyBboxPatch((0.02, 0.25), 0.22, 0.65, boxstyle="round,pad=0.03", ec="#2B6CB0", fc="#EBF8FF", lw=1.5)
    ax2.add_patch(rect1)
    ax2.text(0.13, 0.78, "BƯỚC 1: ẢNH ĐẦU VÀO", ha="center", va="center", fontsize=9, fontweight="bold", color="#2B6CB0")
    ax2.text(0.13, 0.62, "Ảnh vỏ quả thực nghiệm\n(Tách nền 1024x1024)", ha="center", va="center", fontsize=8)
    ax2.text(0.13, 0.42, "Nhãn độ chín thực tế:\nGround Truth r ∈ [0, 100]%", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#C53030")

    # Mũi tên 1 -> 2
    ax2.annotate('', xy=(0.31, 0.58), xytext=(0.25, 0.58),
                 arrowprops=dict(facecolor='#4A5568', edgecolor='#4A5568', width=2, headwidth=7))

    # Box 2: Biến đổi hàm Gauss
    rect2 = patches.FancyBboxPatch((0.32, 0.20), 0.34, 0.72, boxstyle="round,pad=0.03", ec="#319795", fc="#E6FFFA", lw=1.5)
    ax2.add_patch(rect2)
    ax2.text(0.49, 0.82, "BƯỚC 2: HÀM MẬT ĐỘ GAUSS (LDL)", ha="center", va="center", fontsize=9, fontweight="bold", color="#234E52")
    
    formula_text = (
        r"$T_k(r) = \frac{\exp\left( - \frac{(c_k - r)^2}{2\sigma^2} \right)}{\sum_{j=1}^K \exp\left( - \frac{(c_j - r)^2}{2\sigma^2} \right)}$" + "\n\n"
        r"• $c_k$: Tọa độ tâm các lớp (5%, 15%, ..., 95%)" + "\n"
        r"• $\sigma = 4.0\%$: Độ rộng phân tán sinh lý" + "\n"
        r"• Thỏa mãn: $\sum T_k = 1.0,\; T_k \geq 0$"
    )
    ax2.text(0.49, 0.46, formula_text, ha="center", va="center", fontsize=8.5, color="#1D4044")

    # Mũi tên 2 -> 3
    ax2.annotate('', xy=(0.73, 0.58), xytext=(0.67, 0.58),
                 arrowprops=dict(facecolor='#4A5568', edgecolor='#4A5568', width=2, headwidth=7))

    # Box 3: Vectơ nhãn mục tiêu đưa vào Model
    rect3 = patches.FancyBboxPatch((0.74, 0.25), 0.24, 0.65, boxstyle="round,pad=0.03", ec="#805AD5", fc="#FAF5FF", lw=1.5)
    ax2.add_patch(rect3)
    ax2.text(0.86, 0.78, "BƯỚC 3: MỤC TIÊU DẠY MÁY", ha="center", va="center", fontsize=9, fontweight="bold", color="#6B46C1")
    ax2.text(0.86, 0.60, "Vectơ phân phối chuẩn:\nT = [T₁, T₂, ..., T₁₀]", ha="center", va="center", fontsize=8.5, fontweight="bold")
    ax2.text(0.86, 0.40, "Đưa vào hàm mất mát:\nKL-Div + Wasserstein (EMD)\nđể ép mạng học hình chuông!", ha="center", va="center", fontsize=8, color="#553C9A")

    # -------------------------------------------------------------
    # 3. PANEL C: 3 VÍ DỤ THỰC TẾ MINH HỌA QUY TRÌNH TRÊN TẬP DỮ LIỆU THẬT
    # -------------------------------------------------------------
    # Tìm 3 ảnh mẫu thực tế trong thư mục: 1 quả xanh (0-10%), 1 quả nửa chín (40-50% hoặc 50-60%), 1 quả chín đậm (90-100%)
    sample_cases = [
        {"folder": "0-10", "r_val": 5.2, "title": "Pha 1: Quả Xanh Tuyệt Đối (r = 5.2%)", "col_idx": 0, "color": "#38A169"},
        {"folder": "40-50", "r_val": 46.5, "title": "Pha 2: Quả Đang Chuyển Màu (r = 46.5%)", "col_idx": 1, "color": "#DD6B20"},
        {"folder": "90-100", "r_val": 94.8, "title": "Pha 3: Quả Chín Muồi Tím Đậm (r = 94.8%)", "col_idx": 2, "color": "#805AD5"},
    ]

    base_dir = r"d:\NCKH\Chanh_Day_Standard_Cropped_1024"

    for i, case in enumerate(sample_cases):
        ax_sub = fig.add_subplot(gs[1, i])
        
        # Tìm ảnh đại diện trong thư mục
        folder_path = os.path.join(base_dir, case["folder"])
        img_arr = None
        if os.path.exists(folder_path):
            files = [f for f in os.listdir(folder_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            if files:
                img_path = os.path.join(folder_path, files[0])
                img = Image.open(img_path).convert('RGB')
                img_arr = np.array(img)

        # Tính phân phối Gauss mục tiêu
        t_vec = get_gaussian_target(case["r_val"], c10, sigma)

        # Vẽ biểu đồ cột
        bars = ax_sub.bar(x, t_vec, color=case["color"], alpha=0.75, edgecolor='#2D3748', linewidth=1.0)
        
        # Vẽ đường chuông phủ lên
        x_fine = np.linspace(-0.5, 9.5, 200)
        r_fine = np.linspace(0, 100, 200)
        g_fine = np.exp(- ((r_fine - case["r_val"])**2) / (2 * sigma**2))
        g_fine = g_fine / np.sum(get_gaussian_target(case["r_val"], c10, sigma)) # scale
        # Normalize curve height to bar peak
        g_fine = g_fine / np.max(g_fine) * np.max(t_vec)
        ax_sub.plot(x_fine, g_fine, color='#1A202C', linewidth=2.0)

        # Gắn nhãn phần trăm lên cột cao nhất
        max_idx = np.argmax(t_vec)
        ax_sub.text(max_idx, t_vec[max_idx] + 0.03, f"{t_vec[max_idx]*100:.1f}%", ha='center', va='bottom', fontsize=8.5, fontweight='bold', color=case["color"])

        # Nếu có lân cận đáng kể (>5%), ghi nhãn luôn
        for k in range(10):
            if k != max_idx and t_vec[k] > 0.05:
                ax_sub.text(k, t_vec[k] + 0.02, f"{t_vec[k]*100:.1f}%", ha='center', va='bottom', fontsize=7.5)

        ax_sub.set_title(case["title"], fontsize=10, fontweight='bold', pad=8, color='#1A202C')
        ax_sub.set_xticks(x)
        ax_sub.set_xticklabels(names10, rotation=45, ha='right', fontsize=7.5)
        ax_sub.set_ylabel("Xác suất mục tiêu Tk", fontsize=8.5)
        ax_sub.set_ylim(0, 1.15)
        ax_sub.grid(axis='y', alpha=0.3, linestyle=':')

        # Chèn thumbnail ảnh quả vào góc trên bên trái của đồ thị
        if img_arr is not None:
            # Tạo inset axes để hiển thị ảnh quả thật
            # [left, bottom, width, height] in normalized sub-axes coordinates
            inset_ax = ax_sub.inset_axes([0.03, 0.48, 0.38, 0.48])
            inset_ax.imshow(img_arr)
            inset_ax.axis('off')
            inset_ax.set_title("Ảnh đầu vào", fontsize=7.5, pad=2, color='#2D3748', fontweight='bold')
            # Thêm viền đẹp cho thumbnail
            for spine in inset_ax.spines.values():
                spine.set_edgecolor('#A0AEC0')
                spine.set_linewidth(1.5)

    # Tiêu đề tổng thể
    fig.suptitle("MINH HỌA QUY TRÌNH CHUYỂN ĐỔI ẢNH ĐẦU VÀO THÀNH PHÂN PHỐI XÁC SUẤT HÌNH CHUÔNG GAUSS (LABEL DISTRIBUTION LEARNING - LDL)", 
                 fontsize=13, fontweight='bold', color='#1A365D', y=0.98)

    # Lưu ảnh ra cả 2 thư mục
    out_paths = [
        r"d:\NCKH\RP9_Ket_Qua_Moi_Cap_Nhat\minh_hoa_chuyen_doi_nhan_hinh_chuong_ldl.png",
        r"d:\NCKH\minh_hoa_chuyen_doi_nhan_hinh_chuong_ldl.png"
    ]
    for p in out_paths:
        plt.savefig(p, dpi=300, bbox_inches='tight')
        print(f"✓ Đã lưu biểu đồ minh họa quy trình LDL: {p}")

    plt.close()

if __name__ == "__main__":
    generate_master_ldl_pipeline_diagram()
