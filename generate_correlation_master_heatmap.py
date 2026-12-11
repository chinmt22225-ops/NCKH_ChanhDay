"""Generate the master correlation heatmap with a calm, single-hue gradient."""

from pathlib import Path

import matplotlib

# Generate the figure headlessly; this is safe for notebooks, CI, and terminals.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


FEATURES = [
    "CR1_mm",
    "CR2_mm",
    "Height_mm",
    "Volume_ml",
    "Mean_Width_px",
    "Mean_Height_px",
    "Mean_Area_px",
    "Mean_Volume_px",
]

CORRELATION = np.array(
    [
        [1.00, 0.82, 0.65, 0.85, 0.77, 0.91, 0.84, 0.84],
        [0.82, 1.00, 0.59, 0.80, 0.72, 0.91, 0.82, 0.79],
        [0.65, 0.59, 1.00, 0.73, 0.94, 0.71, 0.82, 0.89],
        [0.85, 0.80, 0.73, 1.00, 0.82, 0.88, 0.85, 0.88],
        [0.77, 0.72, 0.94, 0.82, 1.00, 0.85, 0.94, 0.98],
        [0.91, 0.91, 0.71, 0.88, 0.85, 1.00, 0.95, 0.92],
        [0.84, 0.82, 0.82, 0.85, 0.94, 0.95, 1.00, 0.98],
        [0.84, 0.79, 0.89, 0.88, 0.98, 0.92, 0.98, 1.00],
    ]
)


def main() -> None:
    output = Path(__file__).with_name("correlation_master_heatmap_gradient.png")
    data = pd.DataFrame(CORRELATION, index=FEATURES, columns=FEATURES)

    sns.set_theme(style="white", font_scale=1.15)
    figure, axis = plt.subplots(figsize=(13.5, 10.2), dpi=300)
    heatmap = sns.heatmap(
        data,
        ax=axis,
        cmap="Blues",  # One calm hue: pale blue for lower values to navy for higher values.
        vmin=0.55,
        vmax=1.00,
        annot=True,
        fmt=".2f",
        linewidths=0.8,
        linecolor="white",
        cbar_kws={"label": "Hệ số tương quan", "shrink": 0.92},
    )

    # Keep annotations readable without introducing extra display colours.
    threshold = 0.82
    for value, text in zip(data.to_numpy().ravel(), heatmap.texts):
        text.set_color("white" if value >= threshold else "#102a43")
        text.set_fontweight("medium")

    axis.set_title(
        "Ma Trận Nhiệt Tương Quan Toàn Cục (Master Correlation Heatmap)\n"
        "Đặc Trưng Hình Thái Thị Giác Máy Tính vs Số Đo Thực Nghiệm (106 Quả)",
        fontsize=16,
        fontweight="bold",
        pad=18,
    )
    axis.set_xlabel("")
    axis.set_ylabel("")
    axis.tick_params(axis="x", rotation=60)
    axis.tick_params(axis="y", rotation=0)
    figure.tight_layout()
    figure.savefig(output, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
