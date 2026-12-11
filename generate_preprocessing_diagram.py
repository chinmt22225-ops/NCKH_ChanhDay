"""Generate publication-ready diagrams for 4-step image preprocessing pipeline.
Generates multiple academic styles:
1. Academic Blue (Standard for IEEE/Springer/Elsevier papers)
2. Modern Emerald / Teal (Modern scientific report)
3. Print Grayscale (Báo cáo in ấn đen trắng / xuất bản kỷ yếu)
Outputs PNG (300 DPI), SVG (vector for Word/LaTeX/PowerPoint), and PDF.
"""

from pathlib import Path
import shutil
import sys
if sys.platform.startswith("win"):
    sys.stdout.reconfigure(encoding="utf-8")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


STAGES = [
    {
        "step": None,
        "left": "Ảnh thô buồng chụp",
        "right": "(6000 × 4000 px, chứa bảng màu & phông nền rộng)",
    },
    {
        "step": "1. CẮT ẢNH (CROP)",
        "left": "Khung quả chuẩn hóa",
        "right": "Cắt khung vuông 1024 × 1024 px quanh tâm quả, loại bỏ bảng màu",
    },
    {
        "step": "2. LOẠI NỀN (BACKGROUND REMOVAL)",
        "left": "Vùng quả phân đoạn",
        "right": "Phân ngưỡng Otsu + phép đóng hình thái học để tách trọn vẹn vỏ quả",
    },
    {
        "step": "3. RESIZE",
        "left": "Ảnh chuẩn mô hình",
        "right": "Co giãn về kích thước 384 × 384 px bằng nội suy Bilinear",
    },
    {
        "step": "4. PHÂN PHỐI CHUẨN (NORMALIZATION)",
        "left": "Tensor nạp vào AI",
        "right": "Rescale [0, 1] + Chuẩn hóa theo phân phối chuẩn ImageNet (mean, std)",
    },
]


THEMES = {
    "academic_blue": {
        "title": "#0F172A",
        "line": "#2563EB",
        "left_bg": "#EFF6FF",
        "left_border": "#2563EB",
        "left_txt": "#1E3A8A",
        "right_bg": "#F8FAFC",
        "right_border": "#94A3B8",
        "right_txt": "#0F172A",
        "step_bg": "#1E40AF",
        "step_border": "#1E3A8A",
        "step_txt": "#FFFFFF",
        "arrow": "#2563EB",
    },
    "modern_teal": {
        "title": "#0F172A",
        "line": "#0D9488",
        "left_bg": "#F0FDFA",
        "left_border": "#0D9488",
        "left_txt": "#115E59",
        "right_bg": "#F8FAFC",
        "right_border": "#94A3B8",
        "right_txt": "#0F172A",
        "step_bg": "#0F766E",
        "step_border": "#115E59",
        "step_txt": "#FFFFFF",
        "arrow": "#0D9488",
    },
    "classic_bw": {
        "title": "#000000",
        "line": "#333333",
        "left_bg": "#F3F4F6",
        "left_border": "#1F2937",
        "left_txt": "#000000",
        "right_bg": "#FFFFFF",
        "right_border": "#6B7280",
        "right_txt": "#000000",
        "step_bg": "#374151",
        "step_border": "#111827",
        "step_txt": "#FFFFFF",
        "arrow": "#1F2937",
    },
}


def render_pipeline(theme_key="academic_blue", font_family="Times New Roman", suffix="blue", show_title=False):
    palette = THEMES[theme_key]
    plt.rcParams["font.family"] = font_family
    plt.rcParams["font.sans-serif"] = [font_family, "Arial", "DejaVu Sans"]

    fig_height = 10.5 if show_title else 9.2
    fig, ax = plt.subplots(figsize=(15.5, fig_height), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0, 100)
    if show_title:
        ax.set_ylim(0, 100)
    else:
        ax.set_ylim(6.0, 90.0)
    ax.axis("off")

    if show_title:
        # Title
        ax.text(
            50, 95.5,
            "QUY TRÌNH TIỀN XỬ LÝ ẢNH 4 BƯỚC TUẦN TỰ",
            ha="center", va="center",
            fontsize=18.5, fontweight="bold",
            color=palette["title"]
        )
        # Underline accent
        ax.plot([26, 74], [93.0, 93.0], color=palette["line"], linewidth=2.5)

    # Geometry coordinates
    y_positions = [83.0, 65.5, 48.0, 30.5, 13.0]
    box_h = 6.8
    left_x = 6.0
    left_w = 28.0
    right_x = 40.5
    right_w = 53.5

    for i in range(5):
        y = y_positions[i]
        item = STAGES[i]

        # 1. Left Box: [ Data Artifact ]
        bbox_left = FancyBboxPatch(
            (left_x, y - box_h / 2),
            left_w, box_h,
            boxstyle="round,pad=0.5,rounding_size=1.0",
            facecolor=palette["left_bg"],
            edgecolor=palette["left_border"],
            linewidth=1.8,
            zorder=3
        )
        ax.add_patch(bbox_left)

        ax.text(
            left_x + left_w / 2, y,
            f"[ {item['left']} ]",
            ha="center", va="center",
            fontsize=13.5, fontweight="bold",
            color=palette["left_txt"],
            zorder=4
        )

        # 2. Right Box: Technical Description
        bbox_right = FancyBboxPatch(
            (right_x, y - box_h / 2),
            right_w, box_h,
            boxstyle="round,pad=0.5,rounding_size=0.8",
            facecolor=palette["right_bg"],
            edgecolor=palette["right_border"],
            linewidth=1.4,
            zorder=3
        )
        ax.add_patch(bbox_right)

        # Left-aligned description with comfortable indentation and clear typography
        ax.text(
            right_x + 3.0, y,
            item["right"],
            ha="left", va="center",
            fontsize=12.5,
            color=palette["right_txt"],
            zorder=4
        )

        # 3. Horizontal arrow: ——▶
        arrow_h = FancyArrowPatch(
            (left_x + left_w, y),
            (right_x, y),
            arrowstyle="-|>",
            mutation_scale=16,
            linewidth=2.0,
            color=palette["arrow"],
            shrinkA=1,
            shrinkB=1,
            zorder=5
        )
        ax.add_patch(arrow_h)

        # 4. Vertical Step Transition
        if i > 0:
            prev_y = y_positions[i - 1]
            step_name = item["step"]
            mid_y = (prev_y + y) / 2
            lx_center = left_x + left_w / 2

            step_w = 26.5
            step_h = 3.6

            # Arrow line from upper box to badge top
            arrow_v1 = FancyArrowPatch(
                (lx_center, prev_y - box_h / 2),
                (lx_center, mid_y + step_h / 2),
                arrowstyle="-",
                linewidth=1.8,
                color=palette["arrow"],
                shrinkA=1.5,
                shrinkB=0,
                zorder=2
            )
            ax.add_patch(arrow_v1)

            # Badge pill for the step
            bbox_step = FancyBboxPatch(
                (lx_center - step_w / 2, mid_y - step_h / 2),
                step_w, step_h,
                boxstyle="round,pad=0.3,rounding_size=0.7",
                facecolor=palette["step_bg"],
                edgecolor=palette["step_border"],
                linewidth=1.0,
                zorder=4
            )
            ax.add_patch(bbox_step)

            ax.text(
                lx_center, mid_y,
                f"▼ {step_name}",
                ha="center", va="center",
                fontsize=11.0, fontweight="bold",
                color=palette["step_txt"],
                zorder=5
            )

            # Arrow line from badge bottom to lower box
            arrow_v2 = FancyArrowPatch(
                (lx_center, mid_y - step_h / 2),
                (lx_center, y + box_h / 2),
                arrowstyle="-|>",
                mutation_scale=15,
                linewidth=1.8,
                color=palette["arrow"],
                shrinkA=0,
                shrinkB=2.0,
                zorder=2
            )
            ax.add_patch(arrow_v2)

    base_name = f"d:/NCKH/quy_trinh_tien_xu_ly_anh_4_buoc_{suffix}"
    fig.tight_layout(pad=0.5)
    fig.savefig(f"{base_name}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(f"{base_name}.svg", bbox_inches="tight", facecolor="white")
    fig.savefig(f"{base_name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Generated {base_name}.[png|svg|pdf]")


if __name__ == "__main__":
    # Generate clean versions without the title and blue underline
    render_pipeline("academic_blue", "Times New Roman", "academic_blue", show_title=False)
    render_pipeline("academic_blue", "Times New Roman", "times", show_title=False)
    render_pipeline("academic_blue", "Arial", "arial", show_title=False)
    render_pipeline("modern_teal", "Arial", "modern_teal", show_title=False)
    render_pipeline("classic_bw", "Times New Roman", "classic_bw", show_title=False)

    # Specific clean name for easy reference
    render_pipeline("academic_blue", "Times New Roman", "khong_tieu_de", show_title=False)

    # Copy to RP9_Ket_Qua_Moi_Cap_Nhat
    dest_dir = Path("d:/NCKH/RP9_Ket_Qua_Moi_Cap_Nhat")
    if dest_dir.exists():
        for ext in ["png", "svg", "pdf"]:
            src = Path(f"d:/NCKH/quy_trinh_tien_xu_ly_anh_4_buoc_academic_blue.{ext}")
            dst = dest_dir / f"quy_trinh_tien_xu_ly_anh_4_buoc_academic_blue.{ext}"
            shutil.copy(src, dst)
            shutil.copy(Path(f"d:/NCKH/quy_trinh_tien_xu_ly_anh_4_buoc_khong_tieu_de.{ext}"), dest_dir / f"quy_trinh_tien_xu_ly_anh_4_buoc_khong_tieu_de.{ext}")
        print("✓ Copied updated files to RP9_Ket_Qua_Moi_Cap_Nhat/")
