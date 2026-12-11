"""
Script to generate the Research Methodology Pipeline Diagram (Vietnamese - L-Shape Layout)
Bản sao bố cục chữ L kinh điển:
  - Cột đứng bên trái: 3 khung ảnh tiền xử lý (Ảnh buồng chụp -> Otsu/Hình thái -> Mặt nạ -> Cắt tự động -> Lưới 6 quả)
  - Hàng ngang bên dưới: Phân chia dữ liệu -> Dự đoán & Kết quả -> Tính toán thông số
  - Cột trung tâm: Mạng lai Dual-Stream & Huấn luyện tối ưu mô hình
  - Khối góc trên bên phải: Bảng Kết quả đầu ra & Thông số hình thái học 2 tầng sắc nét
"""

import os
import sys
import shutil
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image


def create_methodology_diagram_vi_lshape(output_prefix="RP9_Research_Methodology_Pipeline_VI_LShape"):
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Arial", "Calibri", "DejaVu Sans", "Helvetica"]

    fig = plt.figure(figsize=(20, 11), dpi=300, facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    ORANGE       = "#E69500"      # Main pipeline flow
    GREEN        = "#27AE60"      # Model/parameter connections
    DARK_TEXT    = "#0F172A"      # Slate 900
    SUB_TEXT     = "#475569"      # Slate 600
    BORDER_COLOR = "#334155"      # Slate 700
    BG_WHITE     = "#FFFFFF"

    def draw_box(x, y, w, h, text, subtext="", is_dashed=False,
                 bg_color=BG_WHITE, border_color=BORDER_COLOR,
                 text_color=DARK_TEXT, fontsize=9.8):
        ls = "--" if is_dashed else "-"
        lw = 1.4  if is_dashed else 1.5
        box = patches.Rectangle(
            (x - w/2, y - h/2), w, h,
            facecolor=bg_color, edgecolor=border_color,
            linestyle=ls, linewidth=lw, zorder=5)
        ax.add_patch(box)
        if subtext:
            ax.text(x, y + 0.9, text, fontsize=fontsize, fontweight="bold",
                    color=text_color, ha="center", va="center", zorder=6)
            ax.text(x, y - 1.1, subtext, fontsize=fontsize - 1.8,
                    fontweight="normal", color=SUB_TEXT, ha="center", va="center", zorder=6)
        else:
            ax.text(x, y, text, fontsize=fontsize, fontweight="bold",
                    color=text_color, ha="center", va="center", zorder=6)
        return box

    def arrow(x0, y0, x1, y1, color=ORANGE, lw=4.2, dashed=False, mscale=20):
        ax.add_patch(patches.FancyArrowPatch(
            (x0, y0), (x1, y1),
            arrowstyle="->", mutation_scale=mscale,
            color=color, linewidth=lw,
            linestyle="--" if dashed else "-", zorder=4))

    # ═════════════════════════════════════════════════════════════════
    # 1. CỘT ĐỨNG BÊN TRÁI: 3 KHUNG ẢNH TIỀN XỬ LÝ (Vertical Spine of L)
    # ═════════════════════════════════════════════════════════════════
    col_left_x = 2.5
    col_left_w = 23.5

    # --- Panel 1: Input Multi-view Raw Image (Top) ---
    raw_path = "materials_methods_assets/raw_input_clean.png"
    p1_y0, p1_h = 71.5, 24.5
    if os.path.exists(raw_path):
        raw_img = Image.open(raw_path)
        ax.imshow(raw_img, extent=[col_left_x, col_left_x + col_left_w, p1_y0, p1_y0 + p1_h],
                  aspect="auto", zorder=3)
        ax.add_patch(patches.Rectangle(
            (col_left_x, p1_y0), col_left_w, p1_h,
            fill=False, edgecolor="#94A3B8", linewidth=1.0, zorder=4))
        ax.text(col_left_x + 0.8, p1_y0 + p1_h - 1.2,
                "Ảnh Gốc Đa Góc Nhìn\n(Buồng Chụp Chuẩn 6 Góc)",
                fontsize=8.0, fontweight="bold", color="white",
                bbox=dict(boxstyle="square,pad=0.3", facecolor="#0F172A", alpha=0.85, edgecolor="none"),
                ha="left", va="top", zorder=5)

    # Arrow 1: Panel 1 -> Transition Box 1 -> Panel 2
    arrow(col_left_x + col_left_w/2, p1_y0, col_left_x + col_left_w/2, 68.2, lw=3.8)
    draw_box(col_left_x + col_left_w/2, 65.5, 18.0, 5.0,
             "Tiền Xử Lý Ảnh", "(Otsu & Hình Thái Học)", fontsize=9.2)
    arrow(col_left_x + col_left_w/2, 63.0, col_left_x + col_left_w/2, 59.8, lw=3.8)

    # --- Panel 2: Segmented Overlay Mask (Middle) ---
    p2_y0, p2_h = 35.5, 24.0
    seg_path = "materials_methods_assets/segmented_overlay_clean.png"
    if os.path.exists(seg_path):
        seg_img = Image.open(seg_path)
        ax.imshow(seg_img, extent=[col_left_x, col_left_x + col_left_w, p2_y0, p2_y0 + p2_h],
                  aspect="auto", zorder=3)
        ax.add_patch(patches.Rectangle(
            (col_left_x, p2_y0), col_left_w, p2_h,
            fill=False, edgecolor="#94A3B8", linewidth=1.0, zorder=4))
        ax.text(col_left_x + 0.8, p2_y0 + p2_h - 1.2,
                "Tách Mặt Nạ Tự Động\n(Khử Nhiễu Cutin & Định Tâm)",
                fontsize=8.0, fontweight="bold", color="white",
                bbox=dict(boxstyle="square,pad=0.3", facecolor="#0F172A", alpha=0.85, edgecolor="none"),
                ha="left", va="top", zorder=5)

    # Arrow 2: Panel 2 -> Transition Box 2 -> Panel 3
    arrow(col_left_x + col_left_w/2, p2_y0, col_left_x + col_left_w/2, 32.2, lw=3.8)
    draw_box(col_left_x + col_left_w/2, 29.5, 18.0, 5.0,
             "Cắt Ảnh Tự Động", "(Ưu Tiên Tâm Không Gian)", fontsize=9.2)
    arrow(col_left_x + col_left_w/2, 27.0, col_left_x + col_left_w/2, 23.8, lw=3.8)

    # --- Panel 3: 2x3 Grid of Cropped Fruit Images (Bottom-Left) ---
    p3_y0, p3_h = 4.0, 19.5
    crop_grid_path = "materials_methods_assets/cropped_grid_6fruits_clean.png"
    if os.path.exists(crop_grid_path):
        crop_img = Image.open(crop_grid_path)
        ax.imshow(crop_img, extent=[col_left_x, col_left_x + col_left_w, p3_y0, p3_y0 + p3_h],
                  aspect="auto", zorder=3)
        ax.add_patch(patches.Rectangle(
            (col_left_x, p3_y0), col_left_w, p3_h,
            fill=False, edgecolor="#CBD5E1", linewidth=1.0, zorder=4))

    # ═════════════════════════════════════════════════════════════════
    # 2. KHU VỰC TRUNG TÂM: MÔ HÌNH HUẤN LUYỆN (Center Column)
    # ═════════════════════════════════════════════════════════════════
    center_x = 42.0
    center_w = 23.5

    # Banner tiêu đề phương pháp ở phần đỉnh trung tâm
    ax.add_patch(patches.Rectangle(
        (center_x - center_w/2, 86.5), center_w, 8.5,
        facecolor="#59903e", edgecolor="none", zorder=4))
    ax.text(center_x, 91.8, "QUY TRÌNH NGHIÊN CỨU",
            fontsize=10.5, fontweight="bold", color="white", ha="center", va="center", zorder=5)
    ax.text(center_x, 88.5, "Mạng Lai Dual-Stream & Phân Bố Nhãn LDL",
            fontsize=7.8, fontweight="bold", color="#E2E8F0", ha="center", va="center", zorder=5)

    # Khối: Mạng Lai Dual-Stream
    draw_box(center_x, 74.0, center_w, 8.5,
             "Mạng Lai Dual-Stream",
             "(EfficientNet-V2-S + Hist.Màu Mềm 70-D\nTrích Xuất Đặc Trưng Không Gian & Màu Sắc)",
             fontsize=9.4)

    # Mũi tên xanh nét đứt từ Mạng lai xuống Khối Huấn luyện
    arrow(center_x, 69.75, center_x, 60.5, color=GREEN, lw=2.2, dashed=True, mscale=18)

    # Khối GOM: Huấn Luyện & Tối ưu Mô Hình
    draw_box(center_x, 55.0, center_w, 9.5,
             "Huấn Luyện & Tối ưu Mô Hình",
             "(LDL: KL + EMD + MAE\nSigma Động 8%→4% | Best Checkpoint)",
             is_dashed=True, fontsize=9.4)

    # ═════════════════════════════════════════════════════════════════
    # 3. HÀNG NGANG BÊN DƯỚI: SUY LUẬN & ĐO HÌNH THÁI (Horizontal Base of L)
    # ═════════════════════════════════════════════════════════════════
    bot_y = 13.75
    bot_h = 8.5

    # Góc rẽ chữ L: Từ lưới ảnh cắt rẽ ngang sang Phân Chia Dữ Liệu
    arrow(col_left_x + col_left_w, bot_y, 28.5, bot_y, color=ORANGE, lw=4.2)

    # --- Khối 1: Phân Chia Dữ Liệu ---
    draw_box(34.5, bot_y, 11.5, bot_h,
             "Phân Chia Dữ Liệu",
             "(Phân Tầng Theo Quả\nTrain:Val = 80:20\n106 Quả, 639 Ảnh)",
             fontsize=8.8)

    # Đường kết nối từ Phân Chia Dữ Liệu:
    # 1. Nhánh Training (Lên trên vào Huấn Luyện & Tối ưu Mô Hình)
    ax.plot([34.5, 34.5], [bot_y + bot_h/2, 55.0], color=ORANGE, linewidth=3.8, zorder=4)
    arrow(34.5, 55.0, center_x - center_w/2, 55.0, color=ORANGE, lw=3.8)

    # 2. Nhánh Validation (Đi ngang sang Dự Đoán & Kết Quả)
    arrow(34.5 + 11.5/2, bot_y, 44.5, bot_y, color=ORANGE, lw=4.2)

    # --- Khối 2: Dự Đoán & Kết Quả ---
    draw_box(53.0, bot_y, 16.5, bot_h,
             "Dự Đoán & Kết Quả",
             "(Bỏ Phiếu Mềm Đa Góc & TTA\nLiên Tục: 10 Lớp & 5 Lớp)",
             is_dashed=True, fontsize=9.0)

    # Trọng số mô hình từ Huấn luyện truyền xuống Dự đoán
    arrow(center_x, 50.25, center_x, bot_y + bot_h/2, color=GREEN, lw=2.0, dashed=True, mscale=18)

    # Từ Dự Đoán chuyển tiếp sang Tính Toán Thông Số
    arrow(53.0 + 16.5/2, bot_y, 66.0, bot_y, color=ORANGE, lw=4.2)

    # --- Khối 3: Tính Toán Thông Số ---
    draw_box(74.5, bot_y, 16.5, bot_h,
             "Tính Toán Thông Số",
             "(Cuống-Nhụy & Ellipsoid Xoay 3D\nTrích Xuất H, CR, Thể Tích)",
             fontsize=9.0)

    # ═════════════════════════════════════════════════════════════════
    # 4. KHỐI BÊN PHẢI: BẢNG KẾT QUẢ ĐẦU RA & THÔNG SỐ (Top-Right Block)
    # ═════════════════════════════════════════════════════════════════
    out_x = 57.5
    out_y = 23.5
    out_w = 40.5
    out_h = 71.5

    out_box = patches.Rectangle(
        (out_x, out_y), out_w, out_h,
        facecolor="#F8FAFC", edgecolor=BORDER_COLOR,
        linestyle="--", linewidth=1.5, zorder=5)
    ax.add_patch(out_box)

    # Mũi tên từ Huấn luyện sang Bảng kết quả (Chỉ số mô hình)
    arrow(center_x + center_w/2, 55.0, out_x, 55.0, color=GREEN, lw=2.0, dashed=True, mscale=18)

    # Mũi tên từ Tính toán thông số sang Bảng kết quả (Thông số hình thái)
    arrow(74.5, bot_y + bot_h/2, 74.5, out_y, color=GREEN, lw=2.0, dashed=True, mscale=18)

    # --- Header Bảng Kết Quả ---
    top_y = out_y + out_h
    ax.text(out_x + out_w/2, top_y - 2.2,
            "KẾT QUẢ ĐẦU RA & THÔNG SỐ HÌNH THÁI HỌC",
            fontsize=11.2, fontweight="bold", color="#0F172A",
            ha="center", va="top", zorder=6)
    ax.text(out_x + out_w/2, top_y - 4.4,
            "( Độ chính xác  •  Sai số  •  Chiều cao  •  Chiều rộng  •  Thể tích )",
            fontsize=8.5, fontweight="normal", color="#64748B",
            ha="center", va="top", zorder=6)
    ax.plot([out_x + 1.5, out_x + out_w - 1.5],
            [top_y - 6.0, top_y - 6.0],
            color="#CBD5E1", linewidth=1.2, zorder=6)

    card_w = out_w - 3.0
    cx = out_x + 1.5

    # --- Card 1: Chỉ số đánh giá mô hình độ chín ---
    c1_y = top_y - 30.5
    c1_h = 23.0
    ax.add_patch(patches.Rectangle(
        (cx, c1_y), card_w, c1_h,
        facecolor="#FFFFFF", edgecolor="#93C5FD", linewidth=1.2, zorder=5))

    ax.text(cx + card_w/2, c1_y + c1_h - 1.6,
            "1. CHỈ SỐ ĐÁNH GIÁ MÔ HÌNH ĐỘ CHÍN (CLASSIFICATION)",
            fontsize=9.6, fontweight="bold", color="#1D4ED8",
            ha="center", va="top", zorder=6)
    ax.plot([cx + 1.0, cx + card_w - 1.0], [c1_y + c1_h - 3.2, c1_y + c1_h - 3.2],
            color="#DBEAFE", linewidth=1.0, zorder=6)

    # Accuracy
    ax.text(cx + 1.5, c1_y + c1_h - 5.0, "• Độ chính xác (Accuracy):",
            fontsize=9.0, fontweight="bold", color="#0F172A", ha="left", va="top", zorder=6)
    ax.text(cx + 3.0, c1_y + c1_h - 7.0,
            "10-Lớp:  Top-1 = 97.6%   |   Lân cận (Adjacent) = 99.2%",
            fontsize=8.5, fontweight="normal", color="#334155", ha="left", va="top", zorder=6)
    ax.text(cx + 3.0, c1_y + c1_h - 9.0,
            "  5-Lớp:  Top-1 = 99.2%   |   Lân cận (Adjacent) = 100.0%",
            fontsize=8.5, fontweight="normal", color="#334155", ha="left", va="top", zorder=6)

    # Continuous MAE
    ax.text(cx + 1.5, c1_y + c1_h - 11.8, "• Sai số liên tục (Continuous MAE):",
            fontsize=9.0, fontweight="bold", color="#0F172A", ha="left", va="top", zorder=6)
    ax.text(cx + 3.0, c1_y + c1_h - 13.8,
            "10-Lớp:  MAE = 1.25%  (thang sinh lý 10 bước rời rạc)",
            fontsize=8.5, fontweight="normal", color="#334155", ha="left", va="top", zorder=6)
    ax.text(cx + 3.0, c1_y + c1_h - 15.8,
            "  5-Lớp:  MAE = 1.23%  (thang thương mại 5 bước tiêu chuẩn)",
            fontsize=8.5, fontweight="normal", color="#334155", ha="left", va="top", zorder=6)

    # Ghi chú phương pháp
    ax.text(cx + card_w/2, c1_y + 1.8,
            "Hàm mất mát: LDL Compound Loss (KL + EMD + MAE), Sigma Annealing 8%→4%",
            fontsize=7.8, fontfamily="monospace", color="#64748B",
            ha="center", va="center", zorder=6)

    # --- Card 2: Thông số hình thái học vật lý ---
    c2_y = out_y + 1.8
    c2_h = 40.5
    ax.add_patch(patches.Rectangle(
        (cx, c2_y), card_w, c2_h,
        facecolor="#FFFFFF", edgecolor="#6EE7B7", linewidth=1.2, zorder=5))

    ax.text(cx + card_w/2, c2_y + c2_h - 1.6,
            "2. THÔNG SỐ HÌNH THÁI HỌC VẬT LÝ (MORPHOLOGICAL PARAMETERS)",
            fontsize=9.6, fontweight="bold", color="#047857",
            ha="center", va="top", zorder=6)
    ax.plot([cx + 1.0, cx + card_w - 1.0], [c2_y + c2_h - 3.2, c2_y + c2_h - 3.2],
            color="#D1FAE5", linewidth=1.0, zorder=6)

    # Chiều cao (Height)
    ax.text(cx + 1.5, c2_y + c2_h - 5.5, "• Chiều cao cực cuống đến nhụy (H):",
            fontsize=9.2, fontweight="bold", color="#0F172A", ha="left", va="top", zorder=6)
    ax.text(cx + 3.0, c2_y + c2_h - 7.9,
            "GT (Thực tế): 62.50 ± 3.94 mm   |   CV (Thị giác máy tính): 62.50 ± 3.76 mm",
            fontsize=8.6, fontweight="normal", color="#334155", ha="left", va="top", zorder=6)
    ax.text(cx + 3.0, c2_y + c2_h - 10.1,
            "Hệ số tương quan: r = 0.95   |   R² = 0.91   |   MAE = 0.92 mm   |   MAPE = 1.48%",
            fontsize=8.6, fontweight="bold", color="#1E293B", ha="left", va="top", zorder=6)

    # Chiều rộng xích đạo (CR)
    ax.text(cx + 1.5, c2_y + c2_h - 13.8, "• Chiều rộng xích đạo trung bình (CR):",
            fontsize=9.2, fontweight="bold", color="#0F172A", ha="left", va="top", zorder=6)
    ax.text(cx + 3.0, c2_y + c2_h - 16.2,
            "GT (Thực tế): 60.19 ± 3.76 mm   |   CV (Thị giác máy tính): 60.19 ± 3.25 mm",
            fontsize=8.6, fontweight="normal", color="#334155", ha="left", va="top", zorder=6)
    ax.text(cx + 3.0, c2_y + c2_h - 18.4,
            "Hệ số tương quan: r = 0.86   |   R² = 0.75   |   MAE = 1.46 mm   |   MAPE = 2.47%",
            fontsize=8.6, fontweight="bold", color="#1E293B", ha="left", va="top", zorder=6)

    # Thể tích ước tính (Volume)
    ax.text(cx + 1.5, c2_y + c2_h - 22.1, "• Thể tích quang học ước tính (V — Mô hình Ellipsoid Xoay 3D):",
            fontsize=9.2, fontweight="bold", color="#0F172A", ha="left", va="top", zorder=6)
    ax.text(cx + 3.0, c2_y + c2_h - 24.5,
            "GT (Thực tế): 120.96 ± 26.31 mL   |   CV (Thị giác máy tính): 120.96 ± 22.72 mL",
            fontsize=8.6, fontweight="normal", color="#334155", ha="left", va="top", zorder=6)
    ax.text(cx + 3.0, c2_y + c2_h - 26.7,
            "Hệ số tương quan: r = 0.86   |   R² = 0.75   |   MAE = 9.87 mL   |   MAPE = 8.13%",
            fontsize=8.6, fontweight="bold", color="#1E293B", ha="left", va="top", zorder=6)

    # Đường phân cách nhẹ
    ax.plot([cx + 2.0, cx + card_w - 2.0], [c2_y + 7.0, c2_y + 7.0],
            color="#E2E8F0", linewidth=0.9, linestyle="-", zorder=6)

    # Công thức toán học thể tích & Ghi chú
    ax.text(cx + card_w/2, c2_y + 4.8,
            "Công thức thể tích Ellipsoid Xoay: V = (4/3)·π·(CR/2)²·(H/2)",
            fontsize=8.5, fontfamily="monospace", color="#047857",
            ha="center", va="center", zorder=6)
    ax.text(cx + card_w/2, c2_y + 2.2,
            "Tập đánh giá độc lập: 106 quả chanh dây tím RP9 × 6 góc chụp = 639 ảnh chuẩn hóa",
            fontsize=8.0, color="#64748B", ha="center", va="center", zorder=6)

    # ═════════════════════════════════════════════════════════════════
    # Xuất file kết quả chất lượng cao (PNG 300 DPI, PDF, SVG)
    # ═════════════════════════════════════════════════════════════════
    png_path = f"{output_prefix}.png"
    pdf_path = f"{output_prefix}.pdf"
    svg_path = f"{output_prefix}.svg"

    plt.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white", edgecolor="none")
    plt.savefig(pdf_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.savefig(svg_path, bbox_inches="tight", facecolor="white")
    plt.close()

    print(f"✓ Bản sao bố cục chữ L đã tạo thành công:")
    print(f"  - {png_path} (300 DPI PNG)")
    print(f"  - {pdf_path} (Vector PDF)")
    print(f"  - {svg_path} (Vector SVG)")

    dest_dir = Path("RP9_Ket_Qua_Moi_Cap_Nhat")
    if dest_dir.exists():
        for ext in [".png", ".pdf", ".svg"]:
            f_name = f"{output_prefix}{ext}"
            shutil.copy(f_name, dest_dir / f_name)
        print(f"✓ Đã đồng bộ bản sao chữ L vào thư mục: {dest_dir}")


if __name__ == "__main__":
    create_methodology_diagram_vi_lshape()
