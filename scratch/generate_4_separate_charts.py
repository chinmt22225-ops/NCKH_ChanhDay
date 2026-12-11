import sys
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from pathlib import Path
from scipy import stats

sys.stdout.reconfigure(encoding='utf-8')

output_dir = Path(r"d:\NCKH\scratch\section7_output")
output_dir.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(output_dir / "RP9_Section7_Comparison.csv")
df_sorted = df.sort_values("fruit_id").reset_index(drop=True)

PARAMS = [
    {
        "key": "CR1",
        "gt_col": "cr1_mm",
        "comp_col": "cr1_mm_comp",
        "title": "Chiều Rộng CR1 (Lần Đo 1)",
        "unit": "mm",
        "filename": "RP9_Section7_CR1_Comparison_Separate.png"
    },
    {
        "key": "CR2",
        "gt_col": "cr2_mm",
        "comp_col": "cr2_mm_comp",
        "title": "Chiều Rộng CR2 (Lần Đo 2, Xoay 90°)",
        "unit": "mm",
        "filename": "RP9_Section7_CR2_Comparison_Separate.png"
    },
    {
        "key": "Height",
        "gt_col": "height_mm",
        "comp_col": "height_mm_comp",
        "title": "Chiều Cao Height (Qua 2 Mặt Đỉnh / Cuống)",
        "unit": "mm",
        "filename": "RP9_Section7_Height_Comparison_Separate.png"
    },
    {
        "key": "Volume",
        "gt_col": "volume_ml",
        "comp_col": "volume_ml_comp",
        "title": "Thể Tích Ước Tính Volume (Mô Hình Ellipsoid)",
        "unit": "mL",
        "filename": "RP9_Section7_Volume_Comparison_Separate.png"
    },
]

for p in PARAMS:
    gt_col = p["gt_col"]
    comp_col = p["comp_col"]
    unit = p["unit"]
    param_title = p["title"]

    valid = df_sorted[[gt_col, comp_col]].notna().all(axis=1)
    sub = df_sorted[valid].reset_index(drop=True)
    x = sub["fruit_id"]
    y_gt = sub[gt_col]
    y_comp = sub[comp_col]

    mae = (y_gt - y_comp).abs().mean()
    rmse = np.sqrt(((y_gt - y_comp)**2).mean())
    r, p_val = stats.pearsonr(y_gt, y_comp)

    # Shared Y-limits for accurate visual scaling
    y_min = min(y_gt.min(), y_comp.min()) * 0.92
    y_max = max(y_gt.max(), y_comp.max()) * 1.08

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 6), sharey=True)
    fig.patch.set_facecolor("#f8f9fa")

    # ── Biểu đồ 1: Ground Truth ──────────────────────────────────────────────
    ax1.plot(x, y_gt, "o-", color="#1565C0", lw=1.8, ms=5, label="Ground Truth (Thước cặp)")
    ax1.axhline(y_gt.mean(), color="#0D47A1", linestyle=":", lw=1.5, alpha=0.8,
                label=f"Trung bình: {y_gt.mean():.1f} ± {y_gt.std():.1f} {unit}")
    ax1.set_title(f"[1] Dữ Liệu Thực Tế: Ground Truth ({unit})\n(Đo đạc thủ công bằng Thước cặp Caliper)",
                  fontsize=11.5, fontweight="bold", pad=10, color="#0D47A1")
    ax1.set_xlabel("Mã số quả (Fruit ID)", fontsize=10, fontweight="bold")
    ax1.set_ylabel(f"Giá trị đo ({unit})", fontsize=10, fontweight="bold")
    ax1.set_ylim(y_min, y_max)
    ax1.legend(loc="upper right", fontsize=9, framealpha=0.9)
    ax1.grid(True, alpha=0.35, linestyle="--")
    ax1.set_facecolor("#ffffff")
    ax1.xaxis.set_major_locator(mticker.MaxNLocator(integer=True, nbins=14))

    # ── Biểu đồ 2: Kết quả Máy (Computer Vision) ─────────────────────────────
    ax2.plot(x, y_comp, "s--", color="#C62828", lw=1.8, ms=5, label="Computed (Thị giác máy tính)")
    ax2.axhline(y_comp.mean(), color="#B71C1C", linestyle=":", lw=1.5, alpha=0.8,
                label=f"Trung bình: {y_comp.mean():.1f} ± {y_comp.std():.1f} {unit}")
    ax2.set_title(f"[2] Kết Quả Máy Tính Toán: Computer Vision ({unit})\n(Trích xuất tự động qua Smart Contour)",
                  fontsize=11.5, fontweight="bold", pad=10, color="#B71C1C")
    ax2.set_xlabel("Mã số quả (Fruit ID)", fontsize=10, fontweight="bold")
    ax2.set_ylim(y_min, y_max)
    ax2.legend(loc="upper right", fontsize=9, framealpha=0.9)
    ax2.grid(True, alpha=0.35, linestyle="--")
    ax2.set_facecolor("#ffffff")
    ax2.xaxis.set_major_locator(mticker.MaxNLocator(integer=True, nbins=14))

    # Tiêu đề tổng
    fig.suptitle(
        f"ĐỐI SÁNH THÔNG SỐ: {param_title.upper()}\n"
        f"N={len(sub)} quả chanh dây | Sai số MAE = {mae:.2f} {unit} | RMSE = {rmse:.2f} {unit} | Tương quan Pearson r = {r:.3f} (p = {p_val:.2e})",
        fontsize=13, fontweight="bold", y=1.05
    )

    plt.tight_layout()
    file_path = output_dir / p["filename"]
    plt.savefig(str(file_path), dpi=200, bbox_inches="tight")
    plt.close()
    print(f"✅ Đã tạo: {file_path.name}")

print("\nHoàn tất tạo thành công 4 ảnh riêng biệt!")
