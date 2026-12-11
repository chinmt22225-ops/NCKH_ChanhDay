"""
Script to generate the complete Research Methodology Pipeline Diagram (Vietnamese Version - Landscape)
for Passion Fruit (RP9) Ripeness Classification and Optical Volume Estimation.
Adheres strictly to the updated results in RP9_SOTA_V5_LDL_Supervised_Pipeline_Updated.ipynb
and preserves the exact workflow topology of the reference paper diagram (Ảnh 2).
Outputs publication-quality PNG (300 DPI), PDF (vector), and SVG formats.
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


def create_methodology_diagram_vi(output_prefix="RP9_Research_Methodology_Pipeline_VI"):
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Arial", "Calibri", "DejaVu Sans", "Helvetica"]
    
    fig = plt.figure(figsize=(19.5, 10.5), dpi=300, facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    ORANGE = "#E69500"      # Golden orange for main data flow
    GREEN = "#27AE60"       # Academic emerald green for model/parameter links
    DARK_TEXT = "#1A1A1A"   # Dark gray / black for main text
    SUB_TEXT = "#4A4A4A"    # Medium dark gray for subtext
    BORDER_COLOR = "#2C3E50"# Box border color
    BG_WHITE = "#FFFFFF"

    def draw_box(x, y, w, h, text, subtext="", is_dashed=False, bg_color=BG_WHITE, 
                 border_color=BORDER_COLOR, text_color=DARK_TEXT, fontsize=10.2):
        linestyle = "--" if is_dashed else "-"
        linewidth = 1.4 if is_dashed else 1.5
        box = patches.Rectangle((x - w/2, y - h/2), w, h, 
                                facecolor=bg_color, edgecolor=border_color, 
                                linestyle=linestyle, linewidth=linewidth, zorder=5)
        ax.add_patch(box)
        if subtext:
            ax.text(x, y + 0.85, text, fontsize=fontsize, fontweight="bold", 
                    color=text_color, ha="center", va="center", zorder=6)
            ax.text(x, y - 1.15, subtext, fontsize=fontsize - 1.8, fontweight="normal", 
                    color=SUB_TEXT, ha="center", va="center", zorder=6)
        else:
            ax.text(x, y, text, fontsize=fontsize, fontweight="bold", 
                    color=text_color, ha="center", va="center", zorder=6)
        return box

    def arrow(x0, y0, x1, y1, color=ORANGE, lw=4.5, dashed=False, mscale=22):
        ax.add_patch(patches.FancyArrowPatch(
            (x0, y0), (x1, y1),
            arrowstyle="->", mutation_scale=mscale,
            color=color, linewidth=lw,
            linestyle="--" if dashed else "-", zorder=4))

    # -------------------------------------------------------------
    # TOP ROW: RAW IMAGE -> SEGMENTATION -> CROPPED 6 FRUITS
    # -------------------------------------------------------------
    
    # Panel 1: Input Multi-view Raw Image
    raw_path = "materials_methods_assets/raw_input_clean.png"
    if os.path.exists(raw_path):
        raw_img = Image.open(raw_path)
        ax.imshow(raw_img, extent=[3.5, 25.5, 64.5, 91.5], aspect="auto", zorder=3)
        raw_frame = patches.Rectangle((3.5, 64.5), 22, 27, fill=False, 
                                      edgecolor="#95A5A6", linewidth=1.0, zorder=4)
        ax.add_patch(raw_frame)
        ax.text(4.5, 90.0, "Ảnh Gốc Đa Góc Nhìn\n(Buồng Chụp Chuẩn 6 Góc)", 
                fontsize=8.5, fontweight="bold", color="white", 
                bbox=dict(boxstyle="square,pad=0.3", facecolor="#1F2937", edgecolor="none", alpha=0.85),
                ha="left", va="top", zorder=5)

    # Arrow 1: Raw -> Segmentation
    arrow(25.5, 78.0, 36.0, 78.0)
    draw_box(30.8, 78.0, 9.2, 5.8, "Tiền Xử Lý Ảnh", "(Otsu & Hình Thái Học)", fontsize=10.0)

    # Panel 2: Segmented Overlay Mask
    seg_path = "materials_methods_assets/segmented_overlay_clean.png"
    if os.path.exists(seg_path):
        seg_img = Image.open(seg_path)
        ax.imshow(seg_img, extent=[36.0, 58.0, 64.5, 91.5], aspect="auto", zorder=3)
        seg_frame = patches.Rectangle((36.0, 64.5), 22, 27, fill=False, 
                                      edgecolor="#95A5A6", linewidth=1.0, zorder=4)
        ax.add_patch(seg_frame)
        ax.text(37.0, 90.0, "Tách Mặt Nạ Tự Động\n(Khử Nhiễu Cutin & Định Tâm)", 
                fontsize=8.5, fontweight="bold", color="white", 
                bbox=dict(boxstyle="square,pad=0.3", facecolor="#1F2937", edgecolor="none", alpha=0.85),
                ha="left", va="top", zorder=5)

    # Arrow 2: Segmentation -> Auto Cropper
    arrow(58.0, 78.0, 68.5, 78.0)
    draw_box(63.3, 78.0, 9.4, 5.8, "Cắt Ảnh Tự Động", "(Ưu Tiên Tâm Không Gian)", fontsize=10.0)

    # Panel 3: 2x3 Grid of Cropped Fruit Images
    crop_grid_path = "materials_methods_assets/cropped_grid_6fruits_clean.png"
    if os.path.exists(crop_grid_path):
        crop_img = Image.open(crop_grid_path)
        ax.imshow(crop_img, extent=[68.5, 96.5, 62.0, 94.0], aspect="auto", zorder=3)
        crop_frame = patches.Rectangle((68.5, 62.0), 28, 32, fill=False, 
                                       edgecolor="#BDC3C7", linewidth=1.0, zorder=4)
        ax.add_patch(crop_frame)

    # -------------------------------------------------------------
    # MIDDLE ROW: SPLIT DATASET & TRANSITION ARROW
    # -------------------------------------------------------------
    
    # Arrow from Cropped Grid down-left to Split Dataset
    ax.plot([82.5, 82.5], [62.0, 53.0], color=ORANGE, linewidth=4.5, zorder=4)
    ax.plot([82.5, 51.5], [53.0, 53.0], color=ORANGE, linewidth=4.5, zorder=4)
    arrow(55.0, 53.0, 51.5, 53.0)

    # Split Dataset Box
    draw_box(39.0, 53.0, 25.0, 5.5, "Phân Chia Dữ Liệu", 
             "(Phân Tầng Theo Quả — Train:Val = 80:20 | 106 Quả, 639 Ảnh)", fontsize=10.2)

    # -------------------------------------------------------------
    # LOWER BRANCH 1: TRAINING MODEL PIPELINE (MERGED)
    # -------------------------------------------------------------
    
    # Arrow down from Split Dataset to Training Model
    arrow(39.0, 50.25, 39.0, 39.75)

    # Box: Model Architecture
    draw_box(18.5, 36.5, 19.0, 6.5, "Mạng Lai Dual-Stream", 
             "(EfficientNet-V2-S + Hist.Màu Mềm 70-D)", fontsize=10.0)

    # Dashed green arrow from Dual-Stream Network to Merged Training Box
    arrow(28.0, 36.5, 32.5, 36.5, color=GREEN, lw=2.2, dashed=True, mscale=18)

    # MERGED BOX: Huấn Luyện & Tối ưu Mô Hình
    draw_box(46.5, 36.5, 27.5, 6.5, "Huấn Luyện & Tối ưu Mô Hình", 
             "(LDL: KL + EMD + MAE, Sigma Động 8%→4% | Best Checkpoint)", is_dashed=True, fontsize=10.0)

    # -------------------------------------------------------------
    # LOWER BRANCH 2: PREDICTING, INFERENCE & PARAMETERS CALCULATION (MERGED)
    # -------------------------------------------------------------
    
    # Loop-around arrow from Split Dataset to Predicting
    ax.plot([26.5, 5.5], [53.0, 53.0], color=ORANGE, linewidth=4.5, zorder=4)
    ax.plot([5.5, 5.5], [53.0, 17.0], color=ORANGE, linewidth=4.5, zorder=4)
    arrow(5.5, 17.0, 16.5, 17.0)

    # MERGED BOX: Dự Đoán & Kết Quả
    draw_box(28.0, 17.0, 22.5, 6.5, "Dự Đoán & Kết Quả", 
             "(Bỏ Phiếu Mềm Đa Góc & TTA | Liên Tục: 10 Lớp & 5 Lớp)", is_dashed=True, fontsize=10.0)

    # Dashed green arrow from Merged Training Model down to Merged Predicting Box
    ax.plot([40.0, 40.0], [33.25, 25.0], color=GREEN, linewidth=2.0, linestyle="--", zorder=4)
    ax.plot([40.0, 28.0], [25.0, 25.0], color=GREEN, linewidth=2.0, linestyle="--", zorder=4)
    arrow(28.0, 25.0, 28.0, 20.25, color=GREEN, lw=2.0, dashed=True, mscale=18)

    # Arrow from Predicting to Calculate Parameters
    arrow(39.25, 17.0, 45.0, 17.0)

    # Box: Calculate Parameters
    draw_box(54.5, 17.0, 18.5, 6.5, "Tính Toán Thông Số", 
             "(Cuống-Nhụy & Ellipsoid Xoay 3D)", fontsize=9.8)

    # -------------------------------------------------------------
    # RIGHTMOST BOX: CALCULATED OUTPUT PARAMETERS & METRICS (Strictly Under Panel 3)
    # -------------------------------------------------------------
    param_box_x = 72.0
    param_box_y = 5.5
    param_box_w = 25.0
    param_box_h = 44.0

    param_box = patches.Rectangle((param_box_x, param_box_y), param_box_w, param_box_h,
                                  facecolor="#FCFDFD", edgecolor=BORDER_COLOR,
                                  linestyle="--", linewidth=1.5, zorder=5)
    ax.add_patch(param_box)

    # Straight dashed green arrow from Merged Training Model to Output Parameters Box
    arrow(60.25, 36.5, param_box_x, 36.5, color=GREEN, lw=2.0, dashed=True, mscale=18)

    # Straight dashed green arrow from Calculate Parameters to Output Parameters Box
    arrow(63.75, 17.0, param_box_x, 17.0, color=GREEN, lw=2.0, dashed=True, mscale=18)

    # Header
    ax.text(param_box_x + param_box_w/2, param_box_y + param_box_h - 1.6, 
            "Kết Quả Đầu Ra & Thông Số Hình Thái Học", fontsize=10.2, fontweight="bold", 
            color="#1F2937", ha="center", va="top", zorder=6)
    
    ax.text(param_box_x + param_box_w/2, param_box_y + param_box_h - 3.2, 
            "( Độ chính xác  •  Sai số  •  Chiều cao  •  Chiều rộng  •  Thể tích )", fontsize=7.8, fontweight="normal", 
            color="#64748B", ha="center", va="top", zorder=6)

    ax.plot([param_box_x + 0.8, param_box_x + param_box_w - 0.8], 
            [param_box_y + param_box_h - 4.4, param_box_y + param_box_h - 4.4], 
            color="#CBD5E1", linewidth=1.0, linestyle="-", zorder=6)

    # Group 1: Model Performance & Ripeness Evaluation
    ax.text(param_box_x + 1.0, param_box_y + param_box_h - 5.8,
            "1. Chỉ Số Đánh Giá Mô Hình Độ Chín", fontsize=9.3, fontweight="bold",
            color="#1E40AF", ha="left", va="top", zorder=6)

    # 1. Accuracy (Độ chính xác)
    ax.text(param_box_x + 1.2, param_box_y + param_box_h - 7.8,
            "• Độ chính xác (Accuracy):", fontsize=8.6, fontweight="bold", color="#1F2937", ha="left", va="top", zorder=6)
    ax.text(param_box_x + 2.2, param_box_y + param_box_h - 9.6,
            "10-Lớp:  Top-1 = 97.6%   |   Lân cận = 99.2%", fontsize=8.0, fontweight="normal", color="#374151", ha="left", va="top", zorder=6)
    ax.text(param_box_x + 2.2, param_box_y + param_box_h - 11.4,
            "  5-Lớp:  Top-1 = 99.2%   |   Lân cận = 100.0%", fontsize=8.0, fontweight="normal", color="#374151", ha="left", va="top", zorder=6)

    # 2. Error / MAE (Sai số)
    ax.text(param_box_x + 1.2, param_box_y + param_box_h - 13.5,
            "• Sai số liên tục (Continuous MAE):", fontsize=8.6, fontweight="bold", color="#1F2937", ha="left", va="top", zorder=6)
    ax.text(param_box_x + 2.2, param_box_y + param_box_h - 15.3,
            "10-Lớp:  MAE = 1.25%  (sinh lý 10 bước)", fontsize=8.0, fontweight="normal", color="#374151", ha="left", va="top", zorder=6)
    ax.text(param_box_x + 2.2, param_box_y + param_box_h - 17.1,
            "  5-Lớp:  MAE = 1.23%  (thương mại 5 bước)", fontsize=8.0, fontweight="normal", color="#374151", ha="left", va="top", zorder=6)

    # Intermediate separator
    ax.plot([param_box_x + 1.0, param_box_x + param_box_w - 1.0], 
            [param_box_y + param_box_h - 19.0, param_box_y + param_box_h - 19.0], 
            color="#E2E8F0", linewidth=0.9, linestyle="-", zorder=6)

    # Group 2: Physical Morphological Parameters
    ax.text(param_box_x + 1.0, param_box_y + param_box_h - 20.3,
            "2. Thông Số Hình Thái Học Vật Lý", fontsize=9.3, fontweight="bold",
            color="#047857", ha="left", va="top", zorder=6)

    # 3. Height (Chiều cao)
    ax.text(param_box_x + 1.2, param_box_y + param_box_h - 22.4,
            "• Chiều cao cuống đến nhụy (H):", fontsize=8.6, fontweight="bold", color="#1F2937", ha="left", va="top", zorder=6)
    ax.text(param_box_x + 2.2, param_box_y + param_box_h - 24.2,
            "GT: 62.50 ± 3.94 mm   |   CV: 62.50 ± 3.76 mm", fontsize=7.9, fontweight="normal", color="#374151", ha="left", va="top", zorder=6)
    ax.text(param_box_x + 2.2, param_box_y + param_box_h - 26.0,
            "r = 0.95  |  R² = 0.91  |  MAE = 0.92 mm  |  MAPE = 1.48%", fontsize=7.9, fontweight="normal", color="#374151", ha="left", va="top", zorder=6)

    # 4. Width (Chiều rộng)
    ax.text(param_box_x + 1.2, param_box_y + param_box_h - 28.3,
            "• Chiều rộng xích đạo (CR):", fontsize=8.6, fontweight="bold", color="#1F2937", ha="left", va="top", zorder=6)
    ax.text(param_box_x + 2.2, param_box_y + param_box_h - 30.1,
            "GT: 60.19 ± 3.76 mm   |   CV: 60.19 ± 3.25 mm", fontsize=7.9, fontweight="normal", color="#374151", ha="left", va="top", zorder=6)
    ax.text(param_box_x + 2.2, param_box_y + param_box_h - 31.9,
            "r = 0.86  |  R² = 0.75  |  MAE = 1.46 mm  |  MAPE = 2.47%", fontsize=7.9, fontweight="normal", color="#374151", ha="left", va="top", zorder=6)

    # 5. Volume (Thể tích)
    ax.text(param_box_x + 1.2, param_box_y + param_box_h - 34.2,
            "• Thể tích ước tính (V = Ellipsoid Xoay):", fontsize=8.6, fontweight="bold", color="#1F2937", ha="left", va="top", zorder=6)
    ax.text(param_box_x + 2.2, param_box_y + param_box_h - 36.0,
            "GT: 120.96 ± 26.31 mL   |   CV: 120.96 ± 22.72 mL", fontsize=7.9, fontweight="normal", color="#374151", ha="left", va="top", zorder=6)
    ax.text(param_box_x + 2.2, param_box_y + param_box_h - 37.8,
            "r = 0.86  |  R² = 0.75  |  MAE = 9.87 mL  |  MAPE = 8.13%", fontsize=7.9, fontweight="normal", color="#374151", ha="left", va="top", zorder=6)

    # Save to high-res PNG, PDF, and SVG
    png_path = f"{output_prefix}.png"
    pdf_path = f"{output_prefix}.pdf"
    svg_path = f"{output_prefix}.svg"

    plt.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white", edgecolor="none")
    plt.savefig(pdf_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.savefig(svg_path, bbox_inches="tight", facecolor="white")
    plt.close()

    print(f"✓ Bản vẽ tiếng Việt đã được tạo thành công tại:")
    print(f"  - {png_path} (300 DPI PNG)")
    print(f"  - {pdf_path} (Vector PDF)")
    print(f"  - {svg_path} (Vector SVG)")

    dest_dir = Path("RP9_Ket_Qua_Moi_Cap_Nhat")
    if dest_dir.exists():
        for ext in [".png", ".pdf", ".svg"]:
            f_name = f"{output_prefix}{ext}"
            shutil.copy(f_name, dest_dir / f_name)
        print(f"✓ Đã đồng bộ bản sao tiếng Việt vào thư mục: {dest_dir}")


if __name__ == "__main__":
    create_methodology_diagram_vi()
