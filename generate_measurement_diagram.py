"""Generate publication-ready diagrams for 5-step automated fruit dimension measurement pipeline.
Generates multiple academic styles:
1. Academic Blue (Standard for IEEE/Springer/Elsevier papers)
2. Modern Emerald / Teal (Modern scientific report)
3. Print Grayscale (Báo cáo in ấn đen trắng / xuất bản kỷ yếu)
Outputs PNG (300 DPI), SVG (vector for Word/LaTeX/PowerPoint), and PDF.
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


STAGES = [
    {
        "step": None,
        "left": "Ảnh chụp 4 mặt bên",
        "right": "Quả nằm ngang trên bàn chụp, xoay tròn",
    },
    {
        "step": "BƯỚC 1: TÁCH VIỀN QUẢ",
        "left": "Tìm vị trí quả",
        "right": "Chuyển ảnh đen trắng, xóa nền đen, vẽ đường viền quanh quả",
    },
    {
        "step": "BƯỚC 2: ĐO CHIỀU CAO (CUỐNG ĐẾN NHỤY)",
        "left": "Chọn ảnh dài nhất",
        "right": "Quét 4 góc chụp, chọn 1 ảnh thấy rõ cuống-nhụy nhất để đo",
    },
    {
        "step": "BƯỚC 3: ĐO CHIỀU RỘNG (BỀ NGANG)",
        "left": "Tính trung bình",
        "right": "Đo bề ngang ở cả 4 ảnh rồi lấy trung bình để tránh vỏ lồi lõm",
    },
    {
        "step": "BƯỚC 4: ĐỔI TỪ ĐIỂM ẢNH (PIXEL) SANG MILIMÉT (MM)",
        "left": "Quy đổi kích thước",
        "right": "Đổi số pixel trên ảnh thành số mm ngoài đời thực",
    },
    {
        "step": "BƯỚC 5: TÍNH THỂ TÍCH (ML)",
        "left": "Thể tích quả",
        "right": "Xem quả như hình quả bóng bầu dục để tính ra thể tích (mL)",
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


def render_pipeline(theme_key="academic_blue", font_family="Times New Roman", suffix="blue"):
    palette = THEMES[theme_key]
    plt.rcParams["font.family"] = font_family
    plt.rcParams["font.sans-serif"] = [font_family, "Arial", "DejaVu Sans"]

    fig, ax = plt.subplots(figsize=(16, 12.5), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # Title
    ax.text(
        50, 96.2,
        "5 BƯỚC MÁY TÍNH TỰ ĐỘNG ĐO KÍCH THƯỚC QUẢ",
        ha="center", va="center",
        fontsize=18.5, fontweight="bold",
        color=palette["title"]
    )
    # Underline accent
    ax.plot([25, 75], [94.0, 94.0], color=palette["line"], linewidth=2.5)

    # Geometry coordinates for 6 rows
    y_positions = [86.5, 71.5, 56.5, 41.5, 26.5, 11.5]
    box_h = 6.4
    left_x = 5.0
    left_w = 30.0
    right_x = 42.0
    right_w = 53.0

    for i in range(6):
        y = y_positions[i]
        item = STAGES[i]

        # 1. Left Box: [ Data Artifact ]
        bbox_left = FancyBboxPatch(
            (left_x, y - box_h / 2),
            left_w, box_h,
            boxstyle="round,pad=0.45,rounding_size=0.9",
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
            boxstyle="round,pad=0.45,rounding_size=0.8",
            facecolor=palette["right_bg"],
            edgecolor=palette["right_border"],
            linewidth=1.4,
            zorder=3
        )
        ax.add_patch(bbox_right)

        # Left-aligned description with comfortable indentation and clear typography
        ax.text(
            right_x + 2.8, y,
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

            # Badge width nicely aligned with the left box width
            text_len = len(step_name)
            step_w = max(24.0, min(29.2, text_len * 0.62))
            step_h = 3.3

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
                boxstyle="round,pad=0.25,rounding_size=0.6",
                facecolor=palette["step_bg"],
                edgecolor=palette["step_border"],
                linewidth=1.0,
                zorder=4
            )
            ax.add_patch(bbox_step)

            # Adjust font size slightly for very long badge titles
            f_size = 9.8 if text_len > 35 else 10.5

            ax.text(
                lx_center, mid_y,
                f"▼ {step_name}",
                ha="center", va="center",
                fontsize=f_size, fontweight="bold",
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

    base_name = f"d:/NCKH/5_buoc_tu_dong_do_kich_thuoc_qua_{suffix}"
    fig.tight_layout(pad=0.6)
    fig.savefig(f"{base_name}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(f"{base_name}.svg", bbox_inches="tight", facecolor="white")
    fig.savefig(f"{base_name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Generated {base_name}.[png|svg|pdf]")


if __name__ == "__main__":
    render_pipeline("academic_blue", "Times New Roman", "academic_blue")
    render_pipeline("modern_teal", "Arial", "modern_teal")
    render_pipeline("classic_bw", "Times New Roman", "classic_bw")
