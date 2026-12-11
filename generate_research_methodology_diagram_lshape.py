"""
Script to generate the Research Methodology Pipeline Diagram (English - L-Shape Layout)
Separate L-shape copy:
  - Vertical left column: 3 pre-processing image panels (Raw Multi-view -> Preprocessing -> Mask -> Crop -> 6-Angle Grid)
  - Horizontal bottom row: Data Split -> Prediction & Results -> Morphological Calculation
  - Central column: Dual-Stream Network & Model Optimization
  - Upper-right quadrant: Comprehensive Results Card & Physical Morphology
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


def create_methodology_diagram_lshape(output_prefix="RP9_Research_Methodology_Pipeline_LShape"):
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
    # 1. VERTICAL LEFT COLUMN: 3 IMAGE STAGES (Vertical Spine of L)
    # ═════════════════════════════════════════════════════════════════
    col_left_x = 2.5
    col_left_w = 23.5

    # Panel 1: Input Multi-view Raw Image (Top)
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
                "Multi-View Raw Images\n(Standardized 6-Angle Chamber)",
                fontsize=8.0, fontweight="bold", color="white",
                bbox=dict(boxstyle="square,pad=0.3", facecolor="#0F172A", alpha=0.85, edgecolor="none"),
                ha="left", va="top", zorder=5)

    arrow(col_left_x + col_left_w/2, p1_y0, col_left_x + col_left_w/2, 68.2, lw=3.8)
    draw_box(col_left_x + col_left_w/2, 65.5, 18.0, 5.0,
             "Image Pre-Processing", "(Otsu & Morphology)", fontsize=9.2)
    arrow(col_left_x + col_left_w/2, 63.0, col_left_x + col_left_w/2, 59.8, lw=3.8)

    # Panel 2: Segmented Overlay Mask (Middle)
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
                "Auto Mask Segmentation\n(Cutin Removal & Centroid)",
                fontsize=8.0, fontweight="bold", color="white",
                bbox=dict(boxstyle="square,pad=0.3", facecolor="#0F172A", alpha=0.85, edgecolor="none"),
                ha="left", va="top", zorder=5)

    arrow(col_left_x + col_left_w/2, p2_y0, col_left_x + col_left_w/2, 32.2, lw=3.8)
    draw_box(col_left_x + col_left_w/2, 29.5, 18.0, 5.0,
             "Auto Crop", "(Spatial Centroid Priority)", fontsize=9.2)
    arrow(col_left_x + col_left_w/2, 27.0, col_left_x + col_left_w/2, 23.8, lw=3.8)

    # Panel 3: 2x3 Grid of Cropped Fruit Images (Bottom-Left)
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
    # 2. CENTRAL COLUMN: MODEL ARCHITECTURE & TRAINING
    # ═════════════════════════════════════════════════════════════════
    center_x = 42.0
    center_w = 23.5

    ax.add_patch(patches.Rectangle(
        (center_x - center_w/2, 86.5), center_w, 8.5,
        facecolor="#59903e", edgecolor="none", zorder=4))
    ax.text(center_x, 91.8, "RESEARCH METHODOLOGY",
            fontsize=10.5, fontweight="bold", color="white", ha="center", va="center", zorder=5)
    ax.text(center_x, 88.5, "Dual-Stream Architecture & LDL Loss",
            fontsize=7.8, fontweight="bold", color="#E2E8F0", ha="center", va="center", zorder=5)

    draw_box(center_x, 74.0, center_w, 8.5,
             "Dual-Stream Network",
             "(EfficientNet-V2-S + Soft Color Hist. 70-D\nSpatial Deep Features & Color Distribution)",
             fontsize=9.4)

    arrow(center_x, 69.75, center_x, 60.5, color=GREEN, lw=2.2, dashed=True, mscale=18)

    draw_box(center_x, 55.0, center_w, 9.5,
             "Train & Optimize Model",
             "(LDL: KL + EMD + MAE\nSigma Decay 8%→4% | Best Checkpoint)",
             is_dashed=True, fontsize=9.4)

    # ═════════════════════════════════════════════════════════════════
    # 3. HORIZONTAL BOTTOM ROW: INFERENCE & CALCULATION (Horizontal Base of L)
    # ═════════════════════════════════════════════════════════════════
    bot_y = 13.75
    bot_h = 8.5

    # L-Corner Turn
    arrow(col_left_x + col_left_w, bot_y, 28.5, bot_y, color=ORANGE, lw=4.2)

    # Box 1: Data Split
    draw_box(34.5, bot_y, 11.5, bot_h,
             "Data Split",
             "(Fruit-Level Stratified\nTrain:Val = 80:20\n106 Fruits, 639 Images)",
             fontsize=8.8)

    # Branch 1: Training (Up into Train & Optimize)
    ax.plot([34.5, 34.5], [bot_y + bot_h/2, 55.0], color=ORANGE, linewidth=3.8, zorder=4)
    arrow(34.5, 55.0, center_x - center_w/2, 55.0, color=ORANGE, lw=3.8)

    # Branch 2: Validation (Right into Predict & Results)
    arrow(34.5 + 11.5/2, bot_y, 44.5, bot_y, color=ORANGE, lw=4.2)

    # Box 2: Predict & Results
    draw_box(53.0, bot_y, 16.5, bot_h,
             "Predict & Results",
             "(Multi-View Soft Voting & TTA\nContinuous: 10-Class & 5-Class)",
             is_dashed=True, fontsize=9.0)

    # Weights transfer
    arrow(center_x, 50.25, center_x, bot_y + bot_h/2, color=GREEN, lw=2.0, dashed=True, mscale=18)

    arrow(53.0 + 16.5/2, bot_y, 66.0, bot_y, color=ORANGE, lw=4.2)

    # Box 3: Parameters Calculation
    draw_box(74.5, bot_y, 16.5, bot_h,
             "Parameters Calculation",
             "(Stem-to-Calyx Height & Oblate Spheroid\nExtract H, CR, Optical Volume)",
             fontsize=9.0)

    # ═════════════════════════════════════════════════════════════════
    # 4. UPPER-RIGHT QUADRANT: RESULTS CARD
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

    arrow(center_x + center_w/2, 55.0, out_x, 55.0, color=GREEN, lw=2.0, dashed=True, mscale=18)
    arrow(74.5, bot_y + bot_h/2, 74.5, out_y, color=GREEN, lw=2.0, dashed=True, mscale=18)

    top_y = out_y + out_h
    ax.text(out_x + out_w/2, top_y - 2.2,
            "OUTPUT RESULTS & MORPHOLOGICAL PARAMETERS",
            fontsize=11.0, fontweight="bold", color="#0F172A",
            ha="center", va="top", zorder=6)
    ax.text(out_x + out_w/2, top_y - 4.4,
            "( Accuracy  •  Error  •  Height  •  Width  •  Volume )",
            fontsize=8.5, fontweight="normal", color="#64748B",
            ha="center", va="top", zorder=6)
    ax.plot([out_x + 1.5, out_x + out_w - 1.5],
            [top_y - 6.0, top_y - 6.0],
            color="#CBD5E1", linewidth=1.2, zorder=6)

    card_w = out_w - 3.0
    cx = out_x + 1.5

    # Card 1: Ripeness Classification
    c1_y = top_y - 30.5
    c1_h = 23.0
    ax.add_patch(patches.Rectangle(
        (cx, c1_y), card_w, c1_h,
        facecolor="#FFFFFF", edgecolor="#93C5FD", linewidth=1.2, zorder=5))

    ax.text(cx + card_w/2, c1_y + c1_h - 1.6,
            "1. RIPENESS CLASSIFICATION METRICS",
            fontsize=9.6, fontweight="bold", color="#1D4ED8",
            ha="center", va="top", zorder=6)
    ax.plot([cx + 1.0, cx + card_w - 1.0], [c1_y + c1_h - 3.2, c1_y + c1_h - 3.2],
            color="#DBEAFE", linewidth=1.0, zorder=6)

    ax.text(cx + 1.5, c1_y + c1_h - 5.0, "• Accuracy (Độ chính xác):",
            fontsize=9.0, fontweight="bold", color="#0F172A", ha="left", va="top", zorder=6)
    ax.text(cx + 3.0, c1_y + c1_h - 7.0,
            "10-Class:  Top-1 = 97.6%   |   Adjacent = 99.2%",
            fontsize=8.5, fontweight="normal", color="#334155", ha="left", va="top", zorder=6)
    ax.text(cx + 3.0, c1_y + c1_h - 9.0,
            "  5-Class:  Top-1 = 99.2%   |   Adjacent = 100.0%",
            fontsize=8.5, fontweight="normal", color="#334155", ha="left", va="top", zorder=6)

    ax.text(cx + 1.5, c1_y + c1_h - 11.8, "• Continuous MAE (Sai số):",
            fontsize=9.0, fontweight="bold", color="#0F172A", ha="left", va="top", zorder=6)
    ax.text(cx + 3.0, c1_y + c1_h - 13.8,
            "10-Class:  MAE = 1.25%  (10-step physiological scale)",
            fontsize=8.5, fontweight="normal", color="#334155", ha="left", va="top", zorder=6)
    ax.text(cx + 3.0, c1_y + c1_h - 15.8,
            "  5-Class:  MAE = 1.23%  (5-step commercial grade scale)",
            fontsize=8.5, fontweight="normal", color="#334155", ha="left", va="top", zorder=6)

    ax.text(cx + card_w/2, c1_y + 1.8,
            "Loss Function: Dynamic Sigma Compound LDL Loss (KL + EMD + MAE), 8%→4%",
            fontsize=7.8, fontfamily="monospace", color="#64748B",
            ha="center", va="center", zorder=6)

    # Card 2: Morphological Parameters
    c2_y = out_y + 1.8
    c2_h = 40.5
    ax.add_patch(patches.Rectangle(
        (cx, c2_y), card_w, c2_h,
        facecolor="#FFFFFF", edgecolor="#6EE7B7", linewidth=1.2, zorder=5))

    ax.text(cx + card_w/2, c2_y + c2_h - 1.6,
            "2. PHYSICAL MORPHOLOGICAL PARAMETERS",
            fontsize=9.6, fontweight="bold", color="#047857",
            ha="center", va="top", zorder=6)
    ax.plot([cx + 1.0, cx + card_w - 1.0], [c2_y + c2_h - 3.2, c2_y + c2_h - 3.2],
            color="#D1FAE5", linewidth=1.0, zorder=6)

    ax.text(cx + 1.5, c2_y + c2_h - 5.5, "• Fruit Polar Height (H):",
            fontsize=9.2, fontweight="bold", color="#0F172A", ha="left", va="top", zorder=6)
    ax.text(cx + 3.0, c2_y + c2_h - 7.9,
            "GT (Ground Truth): 62.50 ± 3.94 mm   |   CV (Predicted): 62.50 ± 3.76 mm",
            fontsize=8.6, fontweight="normal", color="#334155", ha="left", va="top", zorder=6)
    ax.text(cx + 3.0, c2_y + c2_h - 10.1,
            "Correlation: r = 0.95   |   R² = 0.91   |   MAE = 0.92 mm   |   MAPE = 1.48%",
            fontsize=8.6, fontweight="bold", color="#1E293B", ha="left", va="top", zorder=6)

    ax.text(cx + 1.5, c2_y + c2_h - 13.8, "• Equatorial Width (CR):",
            fontsize=9.2, fontweight="bold", color="#0F172A", ha="left", va="top", zorder=6)
    ax.text(cx + 3.0, c2_y + c2_h - 16.2,
            "GT (Ground Truth): 60.19 ± 3.76 mm   |   CV (Predicted): 60.19 ± 3.25 mm",
            fontsize=8.6, fontweight="normal", color="#334155", ha="left", va="top", zorder=6)
    ax.text(cx + 3.0, c2_y + c2_h - 18.4,
            "Correlation: r = 0.86   |   R² = 0.75   |   MAE = 1.46 mm   |   MAPE = 2.47%",
            fontsize=8.6, fontweight="bold", color="#1E293B", ha="left", va="top", zorder=6)

    ax.text(cx + 1.5, c2_y + c2_h - 22.1, "• Optical Volume (V — Oblate Spheroid 3D Model):",
            fontsize=9.2, fontweight="bold", color="#0F172A", ha="left", va="top", zorder=6)
    ax.text(cx + 3.0, c2_y + c2_h - 24.5,
            "GT (Ground Truth): 120.96 ± 26.31 mL   |   CV (Predicted): 120.96 ± 22.72 mL",
            fontsize=8.6, fontweight="normal", color="#334155", ha="left", va="top", zorder=6)
    ax.text(cx + 3.0, c2_y + c2_h - 26.7,
            "Correlation: r = 0.86   |   R² = 0.75   |   MAE = 9.87 mL   |   MAPE = 8.13%",
            fontsize=8.6, fontweight="bold", color="#1E293B", ha="left", va="top", zorder=6)

    ax.plot([cx + 2.0, cx + card_w - 2.0], [c2_y + 7.0, c2_y + 7.0],
            color="#E2E8F0", linewidth=0.9, linestyle="-", zorder=6)

    ax.text(cx + card_w/2, c2_y + 4.8,
            "Oblate Spheroid Volume Model: V = (4/3)·π·(CR/2)²·(H/2)",
            fontsize=8.5, fontfamily="monospace", color="#047857",
            ha="center", va="center", zorder=6)
    ax.text(cx + card_w/2, c2_y + 2.2,
            "Independent Test Set: 106 RP9 purple passion fruits × 6 angles = 639 images",
            fontsize=8.0, color="#64748B", ha="center", va="center", zorder=6)

    # Save
    png_path = f"{output_prefix}.png"
    pdf_path = f"{output_prefix}.pdf"
    svg_path = f"{output_prefix}.svg"

    plt.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white", edgecolor="none")
    plt.savefig(pdf_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.savefig(svg_path, bbox_inches="tight", facecolor="white")
    plt.close()

    print(f"✓ English L-shape diagram generated successfully:")
    print(f"  - {png_path} (300 DPI PNG)")
    print(f"  - {pdf_path} (Vector PDF)")
    print(f"  - {svg_path} (Vector SVG)")

    dest_dir = Path("RP9_Ket_Qua_Moi_Cap_Nhat")
    if dest_dir.exists():
        for ext in [".png", ".pdf", ".svg"]:
            f_name = f"{output_prefix}{ext}"
            shutil.copy(f_name, dest_dir / f_name)
        print(f"✓ Synced English L-shape diagram to: {dest_dir}")


if __name__ == "__main__":
    create_methodology_diagram_lshape()
