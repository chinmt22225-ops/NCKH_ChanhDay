"""Render the RP9 SOTA V5 LDL 10-class inference architecture as a PNG."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle


OUTLINE = "#35445b"
ARROW = "#2563eb"
TEXT = "#172033"
SURFACE = "#f8fafc"
EMPHASIS = "#eaf2ff"
SECONDARY = "#f2f5f9"


def box(ax, x, y, width, height, title, detail="", *, emphasis=False, title_size=13, detail_size=9):
    """Draw a labelled rectangular model component in normalized coordinates."""
    ax.add_patch(
        Rectangle(
            (x, y),
            width,
            height,
            linewidth=1.8,
            edgecolor=OUTLINE,
            facecolor=EMPHASIS if emphasis else SURFACE,
            joinstyle="miter",
            zorder=2,
        )
    )
    center_x = x + width / 2
    if detail:
        ax.text(
            center_x,
            y + height * 0.63,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=TEXT,
            zorder=3,
        )
        ax.text(
            center_x,
            y + height * 0.30,
            detail,
            ha="center",
            va="center",
            fontsize=detail_size,
            color=TEXT,
            linespacing=1.32,
            zorder=3,
        )
    else:
        ax.text(
            center_x,
            y + height / 2,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=TEXT,
            zorder=3,
        )


def arrow(ax, start, end, *, color=ARROW, width=1.7):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="->",
            mutation_scale=14,
            linewidth=width,
            color=color,
            shrinkA=0,
            shrinkB=0,
            zorder=1,
        )
    )


def connector(ax, points, *, color=OUTLINE, width=1.7):
    xs, ys = zip(*points)
    ax.plot(xs, ys, color=color, linewidth=width, solid_capstyle="butt", zorder=1)


def main() -> None:
    output = Path(__file__).with_name("so_do_mo_hinh_rp9_v5_ldl_suy_luan_10_nguong.png")
    figure, axis = plt.subplots(figsize=(14, 15), dpi=300)
    figure.patch.set_facecolor("white")
    axis.set_xlim(0, 100)
    axis.set_ylim(0, 150)
    axis.axis("off")

    axis.text(
        50,
        147,
        "KIẾN TRÚC SUY LUẬN RP9 SOTA V5.0 — LDL 10 NGƯỠNG",
        ha="center",
        va="center",
        fontsize=17,
        fontweight="bold",
        color=TEXT,
    )
    axis.text(
        50,
        143.4,
        "Dual-stream EfficientNetV2-S + Continuous Soft Color Histogram",
        ha="center",
        va="center",
        fontsize=10,
        color=OUTLINE,
    )

    # Input and split.
    box(axis, 31, 131, 38, 8, "Ảnh chanh dây RGB", "Đầu vào: 384 × 384 px", emphasis=True, title_size=15, detail_size=10)
    connector(axis, [(50, 131), (50, 126), (25, 126)], width=1.8)
    connector(axis, [(50, 126), (75, 126)], width=1.8)
    arrow(axis, (25, 126), (25, 121.5))
    arrow(axis, (75, 126), (75, 121.5))

    # Visual branch, intentionally dominant for the requested EfficientNetV2-S focus.
    box(
        axis,
        5,
        112,
        40,
        9,
        "NHÁNH CHÍNH — EfficientNetV2-S",
        "Trích xuất đặc trưng thị giác sâu",
        emphasis=True,
        title_size=13,
        detail_size=10,
    )
    box(axis, 7, 96, 36, 10, "EfficientNetV2-S feature extractor", "base_model.features", emphasis=True, title_size=12, detail_size=10)
    arrow(axis, (25, 112), (25, 106))
    box(axis, 7, 82, 36, 8, "Adaptive Average Pooling", "base_model.avgpool", emphasis=True, title_size=12, detail_size=9)
    arrow(axis, (25, 96), (25, 90))
    box(axis, 7, 68, 36, 8, "Vector đặc trưng sâu", "1.280 chiều", emphasis=True, title_size=12, detail_size=10)
    arrow(axis, (25, 82), (25, 76))

    # Auxiliary colour stream encoded with neutral treatment.
    box(
        axis,
        55,
        112,
        40,
        9,
        "NHÁNH HỖ TRỢ — Đặc trưng màu liên tục",
        "Continuous Soft Color Histogram",
        title_size=12,
        detail_size=10,
    )
    box(
        axis,
        57,
        95,
        36,
        11,
        "Trích xuất Soft Color Histogram",
        "CIELAB (a*, b*) + HSV (Hue)\n+Mô men Mean, Std; phân đoạn Otsu vùng quả",
        title_size=11,
        detail_size=8.5,
    )
    arrow(axis, (75, 112), (75, 106))
    box(axis, 57, 82, 36, 7, "Vector histogram màu", "70 chiều", title_size=12, detail_size=10)
    arrow(axis, (75, 95), (75, 89))
    box(
        axis,
        57,
        67,
        36,
        10,
        "Color MLP",
        "Linear 70→128 → LayerNorm → SiLU → Dropout (0,2)\nLinear 128→64 → LayerNorm → SiLU",
        title_size=12,
        detail_size=8.5,
    )
    arrow(axis, (75, 82), (75, 77))
    box(axis, 57, 55, 36, 7, "Vector đặc trưng màu", "64 chiều", title_size=12, detail_size=10)
    arrow(axis, (75, 67), (75, 62))

    # Fusion uses the actual implementation dimensions: 1280 + 64 = 1344.
    connector(axis, [(25, 68), (25, 58), (50, 58)], width=1.8)
    connector(axis, [(75, 55), (75, 58), (50, 58)], width=1.8)
    arrow(axis, (50, 58), (50, 51))
    box(axis, 26, 43, 48, 8, "Late Fusion — Concatenation", "1.280 + 64 = 1.344 chiều", emphasis=True, title_size=13, detail_size=10)
    arrow(axis, (50, 43), (50, 37))
    box(
        axis,
        20,
        27,
        60,
        10,
        "Classifier Head",
        "Dropout (0,3) → Linear 1.344→256 → LayerNorm → SiLU\nDropout (0,2) → Linear 256→10",
        emphasis=True,
        title_size=13,
        detail_size=9,
    )
    arrow(axis, (50, 27), (50, 21))
    box(axis, 29, 14, 42, 7, "Logits 10 chiều", "0–10%, 10–20%, …, 90–100%", emphasis=True, title_size=13, detail_size=10)
    arrow(axis, (50, 14), (50, 8))
    box(axis, 19, 0, 62, 8, "Softmax (T = 0,75) → Phân bố LDL 10 ngưỡng", "Dự đoán độ chín kỳ vọng: r̂ = Σ pₖcₖ, trong khoảng 0–100%", emphasis=True, title_size=12, detail_size=9)

    figure.tight_layout(pad=0.65)
    figure.savefig(output, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
