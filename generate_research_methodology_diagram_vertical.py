"""
Script to generate the complete Research Methodology Pipeline Diagram (Vertical Layout for Canva Poster)
UPDATED:
  - figsize = (10, 18.35) → aspect ratio 0.545 ≈ 485:890 px
  - Merged "Huấn Luyện Mô Hình" + "Mô Hình Tối Ưu"  → "Huấn Luyện & Tối ưu Mô Hình"
  - Merged "Dự Đoán Độ Chín"  + "Kết Quả Dự Đoán"   → "Dự Đoán & Kết Quả"
  - Corrected classification metrics from training_curves_*.png:
      10-class: Top-1 = 97.6 %  | Adjacent = 99.2 % | Min-MAE = 1.25 %
       5-class: Top-1 = 99.2 %  | Adjacent =100.0 % | Min-MAE = 1.23 %
  - Corrected morphology metrics from ground-truth table:
      CR     : r=0.86, R²=0.75, MAE=1.46 mm, MAPE=2.47 %
      Height : r=0.95, R²=0.91, MAE=0.92 mm, MAPE=1.48 %
      Volume : r=0.86, R²=0.75, MAE=9.87 mL, MAPE=8.13 %
  - F1-Score removed (not shown in training curves)
  - Output box compressed and typeset at poster scale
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


def create_vertical_methodology_diagram(is_vietnamese=True, with_banner=True, output_prefix=None):
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Arial", "Calibri", "DejaVu Sans", "Helvetica"]

    # 10 × 18.35 in → 3000 × 5505 px @ 300 DPI
    # Aspect ratio: 10/18.35 = 0.545  ≈  485/890 = 0.545  ✓
    fig = plt.figure(figsize=(10, 18.35), dpi=300, facecolor="white")
    ax  = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    ORANGE       = "#E69500"
    GREEN        = "#27AE60"
    DARK_TEXT    = "#1A1A1A"
    SUB_TEXT     = "#4A4A4A"
    BORDER_COLOR = "#2C3E50"
    BG_WHITE     = "#FFFFFF"
    CANVA_GREEN  = "#59903e"

    # y-scale = 18.35 in × 300 px/in ÷ 100 units = 55.05 px / data-unit
    # x-scale = 10   in × 300 px/in ÷ 100 units = 30.00 px / data-unit

    def draw_box(x, y, w, h, text, subtext="", is_dashed=False,
                 bg_color=BG_WHITE, border_color=BORDER_COLOR,
                 text_color=DARK_TEXT, fontsize=9.5, sub_fontsize=7.8):
        ls  = "--" if is_dashed else "-"
        lw  = 1.3  if is_dashed else 1.5
        ax.add_patch(patches.Rectangle(
            (x - w/2, y - h/2), w, h,
            facecolor=bg_color, edgecolor=border_color,
            linestyle=ls, linewidth=lw, zorder=5))
        if subtext:
            ax.text(x, y + 0.90, text, fontsize=fontsize, fontweight="bold",
                    color=text_color, ha="center", va="center", zorder=6)
            ax.text(x, y - 1.10, subtext, fontsize=sub_fontsize, fontweight="normal",
                    color=SUB_TEXT, ha="center", va="center", zorder=6)
        else:
            ax.text(x, y, text, fontsize=fontsize, fontweight="bold",
                    color=text_color, ha="center", va="center", zorder=6)

    def arrow(x0, y0, x1, y1, color=ORANGE, lw=3.0, dashed=False, mscale=16):
        ax.add_patch(patches.FancyArrowPatch(
            (x0, y0), (x1, y1),
            arrowstyle="->", mutation_scale=mscale,
            color=color, linewidth=lw,
            linestyle="--" if dashed else "-", zorder=4))

    # ═══════════════════════════════════════════════════════════════
    # 0.  CANVA BANNER
    # ═══════════════════════════════════════════════════════════════
    if with_banner:
        ax.add_patch(patches.Rectangle((2.0, 97.2), 96.0, 2.8,
                                        facecolor=CANVA_GREEN, edgecolor="none", zorder=5))
        lbl = "PHƯƠNG PHÁP" if is_vietnamese else "MATERIALS AND METHODS"
        ax.text(50.0, 98.6, lbl, fontsize=13.0, fontweight="bold",
                color="white", ha="center", va="center", zorder=6)

    # ═══════════════════════════════════════════════════════════════
    # 1.  IMAGE PANELS ROW
    #     Raw → [Preprocessing] → Segmented → [AutoCrop] → Cropped Grid
    # ═══════════════════════════════════════════════════════════════
    y_img_top = 96.8 if with_banner else 99.0
    y_img_bot = y_img_top - 12.5            # 12.5 units tall panels
    y_img_ctr = (y_img_top + y_img_bot) / 2

    raw_path = "materials_methods_assets/raw_input_clean.png"
    if os.path.exists(raw_path):
        ax.imshow(Image.open(raw_path),
                  extent=[2.5, 26.5, y_img_bot, y_img_top], aspect="auto", zorder=3)
        ax.add_patch(patches.Rectangle(
            (2.5, y_img_bot), 24.0, 12.5,
            fill=False, edgecolor="#95A5A6", linewidth=0.9, zorder=4))
        lbl_r = ("Ảnh Gốc Đa Góc Nhìn\n(Buồng Chụp Chuẩn 6 Góc)"
                 if is_vietnamese else "Raw Multi-view Image\n(Lightbox 6-angle Setup)")
        ax.text(3.2, y_img_top - 0.4, lbl_r, fontsize=6.5, fontweight="bold", color="white",
                bbox=dict(boxstyle="square,pad=0.2", facecolor="#1F2937", alpha=0.88, edgecolor="none"),
                ha="left", va="top", zorder=5)

    arrow(26.5, y_img_ctr, 35.5, y_img_ctr, lw=3.0)
    draw_box(31.0, y_img_ctr, 8.2, 4.4,
             "Tiền Xử Lý Ảnh" if is_vietnamese else "Preprocessing",
             "(Otsu & Hình Thái)" if is_vietnamese else "(Otsu & Morphology)",
             fontsize=7.8, sub_fontsize=6.4)

    seg_path = "materials_methods_assets/segmented_overlay_clean.png"
    if os.path.exists(seg_path):
        ax.imshow(Image.open(seg_path),
                  extent=[35.5, 59.5, y_img_bot, y_img_top], aspect="auto", zorder=3)
        ax.add_patch(patches.Rectangle(
            (35.5, y_img_bot), 24.0, 12.5,
            fill=False, edgecolor="#95A5A6", linewidth=0.9, zorder=4))
        lbl_s = ("Tách Mặt Nạ Tự Động\n(Khử Nhiễu Cutin & Định Tâm)"
                 if is_vietnamese else "Automated Mask Segmentation\n(Cutin Despeckle & Centroid)")
        ax.text(36.2, y_img_top - 0.4, lbl_s, fontsize=6.5, fontweight="bold", color="white",
                bbox=dict(boxstyle="square,pad=0.2", facecolor="#1F2937", alpha=0.88, edgecolor="none"),
                ha="left", va="top", zorder=5)

    arrow(59.5, y_img_ctr, 68.5, y_img_ctr, lw=3.0)
    draw_box(64.0, y_img_ctr, 8.2, 4.4,
             "Cắt Ảnh Tự Động" if is_vietnamese else "Auto Cropper",
             "(Tâm Không Gian)" if is_vietnamese else "(Spatial Prior)",
             fontsize=7.8, sub_fontsize=6.4)

    crop_path = "materials_methods_assets/cropped_grid_6fruits_clean.png"
    if os.path.exists(crop_path):
        ax.imshow(Image.open(crop_path),
                  extent=[68.5, 97.5, y_img_bot, y_img_top], aspect="auto", zorder=3)
        ax.add_patch(patches.Rectangle(
            (68.5, y_img_bot), 29.0, 12.5,
            fill=False, edgecolor="#BDC3C7", linewidth=0.9, zorder=4))

    # ═══════════════════════════════════════════════════════════════
    # 2.  DATA SPLIT BOX
    # ═══════════════════════════════════════════════════════════════
    y_split = y_img_bot - 5.5              # center of split box
    y_split_top = y_split + 2.5
    y_split_bot = y_split - 2.5

    # Connector: crop grid → split box (L-shape)
    ax.plot([83.0, 83.0], [y_img_bot, y_split_top], color=ORANGE, linewidth=3.0, zorder=4)
    ax.plot([83.0, 67.0], [y_split_top, y_split_top], color=ORANGE, linewidth=3.0, zorder=4)
    arrow(67.0, y_split_top, 64.5, y_split_top, lw=3.0)

    draw_box(50.0, y_split, 90.0, 5.0,
             "Phân Chia Dữ Liệu" if is_vietnamese else "Split Dataset",
             ("(Phân Tầng Theo Quả  —  Train:Val = 80:20  |  106 Quả, 639 Ảnh)"
              if is_vietnamese else
              "(Fruit-level Stratified  —  Train:Val = 80:20  |  106 Fruits, 639 Images)"),
             fontsize=10.0, sub_fontsize=8.0)

    # ═══════════════════════════════════════════════════════════════
    # 3.  TRAINING ROW
    #     [Dual-Stream Arch] ─green─dashed─► [Huấn Luyện & Tối ưu Mô Hình]
    # ═══════════════════════════════════════════════════════════════
    y_train = y_split_bot - 5.5            # center of training boxes
    y_train_top = y_train + 3.2
    y_train_bot = y_train - 3.2

    arrow(50.0, y_split_bot, 50.0, y_train_top, lw=3.0)

    # Arch box (left)
    draw_box(20.5, y_train, 27.0, 6.4,
             "Mạng Lai Dual-Stream" if is_vietnamese else "Dual-Stream Network",
             ("(EfficientNet-V2-S\n+ Hist.Màu Mềm 70-D)"
              if is_vietnamese else
              "(EfficientNet-V2-S\n+ Soft Color Hist. 70-D)"),
             fontsize=9.0, sub_fontsize=7.2)

    # Dashed green arch → training
    arrow(34.0, y_train, 40.5, y_train, color=GREEN, lw=1.8, dashed=True, mscale=14)

    # MERGED: Training + Checkpoint (dashed border = includes checkpoint output)
    draw_box(72.0, y_train, 55.0, 6.4,
             "Huấn Luyện & Tối ưu Mô Hình" if is_vietnamese else "Training & Optimal Model",
             ("(LDL: KL + EMD + MAE  |  Sigma Động 8%→4%  |  Best Checkpoint)"
              if is_vietnamese else
              "(LDL: KL + EMD + MAE  |  Dynamic Sigma 8%→4%  |  Best Checkpoint)"),
             is_dashed=True, fontsize=9.2, sub_fontsize=7.2)

    # ═══════════════════════════════════════════════════════════════
    # 4.  INFERENCE ROW
    #     [Dự Đoán & Kết Quả] ──orange──► [Tính Toán Thông Số]
    # ═══════════════════════════════════════════════════════════════
    y_pred = y_train_bot - 5.5             # center of inference boxes
    y_pred_top = y_pred + 3.2
    y_pred_bot = y_pred - 3.2

    # Validation path: left edge of split → down → right into pred box
    ax.plot([5.0, 5.0], [y_split_bot, y_pred_top], color=ORANGE, linewidth=3.0, zorder=4)
    ax.plot([5.0, 5.2], [y_split_bot, y_split_bot],  color=ORANGE, linewidth=3.0, zorder=4)
    arrow(5.0, y_pred_top, 5.0, y_pred_top - 0.1, lw=3.0)  # tiny stub to start
    arrow(5.0, y_pred, 13.5, y_pred, lw=3.0)               # horizontal into pred box

    # Dashed green: Training+Ckpt → Dự Đoán (weights)
    ax.plot([55.0, 55.0], [y_train_bot, y_pred_top], color=GREEN, linewidth=1.8,
            linestyle="--", zorder=4)
    arrow(55.0, y_pred_top, 55.0, y_pred_top - 0.1, color=GREEN, lw=1.8, dashed=True, mscale=13)

    # MERGED: Prediction + Results (dashed border = includes predicted output)
    draw_box(36.5, y_pred, 44.0, 6.4,
             "Dự Đoán & Kết Quả" if is_vietnamese else "Prediction & Results",
             ("(Bỏ Phiếu Mềm Đa Góc & TTA  |  Liên Tục: 10 Lớp & 5 Lớp)"
              if is_vietnamese else
              "(Multi-view Soft Voting & TTA  |  Continuous: 10-Class & 5-Class)"),
             is_dashed=True, fontsize=9.2, sub_fontsize=7.2)

    # Orange arrow: Pred → Calc
    arrow(58.5, y_pred, 65.0, y_pred, lw=3.0)

    # Dashed green: Training+Ckpt → Tính Toán (parameters)
    ax.plot([88.0, 88.0], [y_train_bot, y_pred_top], color=GREEN, linewidth=1.8,
            linestyle="--", zorder=4)
    arrow(88.0, y_pred_top, 88.0, y_pred_top - 0.1, color=GREEN, lw=1.8, dashed=True, mscale=13)

    # Tính Toán Thông Số
    draw_box(81.5, y_pred, 31.0, 6.4,
             "Tính Toán Thông Số" if is_vietnamese else "Calculate Parameters",
             ("(Cuống-Nhụy & Ellipsoid Xoay 3D)"
              if is_vietnamese else
              "(Stem-to-Calyx & Oblate Spheroid 3D)"),
             fontsize=9.2, sub_fontsize=7.2)

    # ═══════════════════════════════════════════════════════════════
    # 5.  OUTPUT RESULTS BOX
    #     Poster-scale fonts to fill available space
    # ═══════════════════════════════════════════════════════════════
    out_top = y_pred_bot - 2.5
    out_bot = 1.5
    out_h   = out_top - out_bot
    out_x   = 2.5
    out_w   = 95.0

    # Dashed green arrows from inference row into output box
    arrow(36.5, y_pred_bot, 36.5, out_top, color=GREEN, lw=1.6, dashed=True, mscale=13)
    arrow(81.5, y_pred_bot, 81.5, out_top, color=GREEN, lw=1.6, dashed=True, mscale=13)

    # Output box border
    ax.add_patch(patches.Rectangle(
        (out_x, out_bot), out_w, out_h,
        facecolor="#F8FAFC", edgecolor=BORDER_COLOR,
        linestyle="--", linewidth=1.6, zorder=5))

    # ── Header ──────────────────────────────────────────────────────
    hdr_title = ("KẾT QUẢ ĐẦU RA & THÔNG SỐ HÌNH THÁI HỌC"
                 if is_vietnamese else "OUTPUT RESULTS & MORPHOLOGICAL PARAMETERS")
    hdr_sub   = ("( Độ chính xác  •  Sai số  •  Chiều cao  •  Chiều rộng  •  Thể tích )"
                 if is_vietnamese else
                 "( Accuracy  •  Error  •  Fruit Height  •  Fruit Width  •  Optical Volume )")

    ax.text(out_x + out_w/2, out_bot + out_h - 1.6,
            hdr_title, fontsize=11.8, fontweight="bold",
            color="#1E293B", ha="center", va="top", zorder=6)
    ax.text(out_x + out_w/2, out_bot + out_h - 3.5,
            hdr_sub, fontsize=9.0, fontweight="normal",
            color="#64748B", ha="center", va="top", zorder=6)

    sep_y = out_bot + out_h - 5.2
    ax.plot([out_x + 1.5, out_x + out_w - 1.5], [sep_y, sep_y],
            color="#CBD5E1", linewidth=1.0, zorder=6)

    # ── Two-column layout ────────────────────────────────────────────
    # Column geometry
    col_y_top  = sep_y - 0.6
    col_y_bot  = out_bot + 1.2
    col_h      = col_y_top - col_y_bot

    # Left column (Model Evaluation)
    cx1    = out_x + 1.5
    cw1    = out_w / 2 - 2.5
    cx1_c  = cx1 + cw1 / 2       # center x

    ax.add_patch(patches.Rectangle(
        (cx1, col_y_bot), cw1, col_h,
        facecolor="#FFFFFF", edgecolor="#93C5FD", linewidth=1.2, zorder=5))

    # Right column (Morphology)
    cx2    = out_x + out_w / 2 + 1.0
    cw2    = out_w / 2 - 2.5
    cx2_c  = cx2 + cw2 / 2

    ax.add_patch(patches.Rectangle(
        (cx2, col_y_bot), cw2, col_h,
        facecolor="#FFFFFF", edgecolor="#6EE7B7", linewidth=1.2, zorder=5))

    # ── Spacing helpers: independent step per column ─────────────────
    # Left col:  1 group-title + 2 params × 3 lines = 7 slots
    # Right col: 1 group-title + 3 params × 3 lines = 10 slots
    inner_h    = col_h - 3.2
    step_left  = inner_h / 7.0
    step_right = inner_h / 10.0

    # Font sizes scale with available space per row
    fs_grp_l  = min(step_left  * 3.8, 14.0)
    fs_item_l = min(step_left  * 3.3, 12.5)
    fs_val_l  = min(step_left  * 2.9, 11.5)
    fs_grp_r  = min(step_right * 3.8, 14.0)
    fs_item_r = min(step_right * 3.3, 12.5)
    fs_val_r  = min(step_right * 2.9, 11.5)

    def ly(rank):
        """y baseline for LEFT column item at given rank (0=topmost)."""
        return col_y_top - 2.8 - rank * step_left

    def ry(rank):
        """y baseline for RIGHT column item at given rank (0=topmost)."""
        return col_y_top - 2.8 - rank * step_right

    # ── LEFT COLUMN: Model Evaluation Metrics ────────────────────────
    col1_title = ("1. CHỈ SỐ ĐÁNH GIÁ MÔ HÌNH ĐỘ CHÍN"
                  if is_vietnamese else "1. RIPENESS CLASSIFICATION METRICS")
    ax.text(cx1_c, col_y_top - 1.3, col1_title,
            fontsize=fs_grp_l, fontweight="bold", color="#1D4ED8",
            ha="center", va="top", zorder=6)
    ax.plot([cx1 + 1.0, cx1 + cw1 - 1.0],
            [col_y_top - 2.4, col_y_top - 2.4],
            color="#DBEAFE", linewidth=1.0, zorder=6)

    # ─ Accuracy ──────────────────────────────────────────────────
    acc_lbl = "• Độ chính xác (Accuracy):" if is_vietnamese else "• Accuracy (Độ chính xác):"
    ax.text(cx1 + 1.8, ly(0), acc_lbl,
            fontsize=fs_item_l, fontweight="bold", color="#0F172A",
            ha="left", va="top", zorder=6)
    acc_v1 = ("10-Lớp:  Top-1 = 97.6%  |  Lân cận = 99.2%"
              if is_vietnamese else "10-Class:  Top-1 = 97.6%  |  Adjacent = 99.2%")
    ax.text(cx1 + 3.2, ly(1), acc_v1,
            fontsize=fs_val_l, fontweight="normal", color="#334155",
            ha="left", va="top", zorder=6)
    acc_v2 = ("  5-Lớp:  Top-1 = 99.2%  |  Lân cận = 100.0%"
              if is_vietnamese else "  5-Class:  Top-1 = 99.2%  |  Adjacent = 100.0%")
    ax.text(cx1 + 3.2, ly(2), acc_v2,
            fontsize=fs_val_l, fontweight="normal", color="#334155",
            ha="left", va="top", zorder=6)

    # ─ Sai số MAE ────────────────────────────────────────────────
    mae_lbl = "• Sai số liên tục (Cont. MAE):" if is_vietnamese else "• Continuous MAE (Sai số):"
    ax.text(cx1 + 1.8, ly(3.5), mae_lbl,
            fontsize=fs_item_l, fontweight="bold", color="#0F172A",
            ha="left", va="top", zorder=6)
    mae_v1 = ("10-Lớp:  MAE = 1.25%  (sinh lý, 10 bước)"
              if is_vietnamese else "10-Class:  MAE = 1.25%  (physiology, 10-step)")
    ax.text(cx1 + 3.2, ly(4.5), mae_v1,
            fontsize=fs_val_l, fontweight="normal", color="#334155",
            ha="left", va="top", zorder=6)
    mae_v2 = ("  5-Lớp:  MAE = 1.23%  (thương mại, 5 bước)"
              if is_vietnamese else "  5-Class:  MAE = 1.23%  (commercial, 5-step)")
    ax.text(cx1 + 3.2, ly(5.5), mae_v2,
            fontsize=fs_val_l, fontweight="normal", color="#334155",
            ha="left", va="top", zorder=6)

    # ── RIGHT COLUMN: Morphological Parameters ───────────────────────
    col2_title = ("2. THÔNG SỐ HÌNH THÁI HỌC VẬT LÝ"
                  if is_vietnamese else "2. PHYSICAL MORPHOLOGICAL PARAMETERS")
    ax.text(cx2_c, col_y_top - 1.3, col2_title,
            fontsize=fs_grp_r, fontweight="bold", color="#047857",
            ha="center", va="top", zorder=6)
    ax.plot([cx2 + 1.0, cx2 + cw2 - 1.0],
            [col_y_top - 2.4, col_y_top - 2.4],
            color="#D1FAE5", linewidth=1.0, zorder=6)

    # ─ Chiều rộng (CR) ───────────────────────────────────────────
    cr_lbl = ("• Chiều rộng xích đạo (CR):"
              if is_vietnamese else "• Equatorial Width (CR):")
    ax.text(cx2 + 1.8, ry(0), cr_lbl,
            fontsize=fs_item_r, fontweight="bold", color="#0F172A",
            ha="left", va="top", zorder=6)
    cr_v1 = "GT: 60.19 ± 3.76 mm  |  CV: 60.19 ± 3.25 mm"
    cr_v2 = "r = 0.86  |  R² = 0.75  |  MAE = 1.46 mm  |  MAPE = 2.47%"
    ax.text(cx2 + 3.2, ry(1), cr_v1,
            fontsize=fs_val_r, fontweight="normal", color="#334155",
            ha="left", va="top", zorder=6)
    ax.text(cx2 + 3.2, ry(2), cr_v2,
            fontsize=fs_val_r, fontweight="normal", color="#334155",
            ha="left", va="top", zorder=6)

    # ─ Chiều cao (Height) ────────────────────────────────────────
    h_lbl = ("• Chiều cao cuống đến nhụy (H):"
             if is_vietnamese else "• Fruit Polar Height (H):")
    ax.text(cx2 + 1.8, ry(3.5), h_lbl,
            fontsize=fs_item_r, fontweight="bold", color="#0F172A",
            ha="left", va="top", zorder=6)
    h_v1 = "GT: 62.50 ± 3.94 mm  |  CV: 62.50 ± 3.76 mm"
    h_v2 = "r = 0.95  |  R² = 0.91  |  MAE = 0.92 mm  |  MAPE = 1.48%"
    ax.text(cx2 + 3.2, ry(4.5), h_v1,
            fontsize=fs_val_r, fontweight="normal", color="#334155",
            ha="left", va="top", zorder=6)
    ax.text(cx2 + 3.2, ry(5.5), h_v2,
            fontsize=fs_val_r, fontweight="normal", color="#334155",
            ha="left", va="top", zorder=6)

    # ─ Thể tích (Volume) ─────────────────────────────────────────
    v_lbl = ("• Thể tích ước tính (V = Ellipsoid Xoay):"
             if is_vietnamese else "• Optical Volume (V = Oblate Spheroid):")
    ax.text(cx2 + 1.8, ry(7.0), v_lbl,
            fontsize=fs_item_r, fontweight="bold", color="#0F172A",
            ha="left", va="top", zorder=6)
    v_v1 = "GT: 120.96 ± 26.31 mL  |  CV: 120.96 ± 22.72 mL"
    v_v2 = "r = 0.86  |  R² = 0.75  |  MAE = 9.87 mL  |  MAPE = 8.13%"
    ax.text(cx2 + 3.2, ry(8.0), v_v1,
            fontsize=fs_val_r, fontweight="normal", color="#334155",
            ha="left", va="top", zorder=6)
    ax.text(cx2 + 3.2, ry(9.0), v_v2,
            fontsize=fs_val_r, fontweight="normal", color="#334155",
            ha="left", va="top", zorder=6)

    # ═══════════════════════════════════════════════════════════════
    # Save outputs
    # ═══════════════════════════════════════════════════════════════
    if output_prefix is None:
        if is_vietnamese:
            output_prefix = ("RP9_Research_Methodology_Pipeline_VI_Vertical"
                             if with_banner else
                             "RP9_Research_Methodology_Pipeline_VI_Vertical_NoBanner")
        else:
            output_prefix = ("RP9_Research_Methodology_Pipeline_Vertical"
                             if with_banner else
                             "RP9_Research_Methodology_Pipeline_Vertical_NoBanner")

    png_path = f"{output_prefix}.png"
    pdf_path = f"{output_prefix}.pdf"
    svg_path = f"{output_prefix}.svg"

    plt.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white", edgecolor="none")
    plt.savefig(pdf_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.savefig(svg_path, bbox_inches="tight", facecolor="white")
    plt.close()

    print(f"✓ Saved: {png_path}  |  {pdf_path}  |  {svg_path}")

    dest_dir = Path("RP9_Ket_Qua_Moi_Cap_Nhat")
    if dest_dir.exists():
        for ext in [".png", ".pdf", ".svg"]:
            src = f"{output_prefix}{ext}"
            shutil.copy(src, dest_dir / src)
        print(f"  → Synced to {dest_dir}/")


def generate_all():
    create_vertical_methodology_diagram(is_vietnamese=True,  with_banner=True,
        output_prefix="RP9_Research_Methodology_Pipeline_VI_Vertical")
    create_vertical_methodology_diagram(is_vietnamese=True,  with_banner=False,
        output_prefix="RP9_Research_Methodology_Pipeline_VI_Vertical_NoBanner")
    create_vertical_methodology_diagram(is_vietnamese=False, with_banner=True,
        output_prefix="RP9_Research_Methodology_Pipeline_Vertical")
    create_vertical_methodology_diagram(is_vietnamese=False, with_banner=False,
        output_prefix="RP9_Research_Methodology_Pipeline_Vertical_NoBanner")


if __name__ == "__main__":
    generate_all()
