"""
RP9 Section 7 — Smart Morphology Extractor & Calibration
- Center-priority contour filtering (eliminates color card & label artifacts)
- Per-axis auto-scale calibration (lateral scale vs axial scale)
- Proper Fruit ID sorting for clean, non-zigzag plotting
- Exports updated charts, tables, stats, and LaTeX
"""
import sys, io, math, urllib.request
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from pathlib import Path
from scipy import stats
from tqdm import tqdm

sys.stdout.reconfigure(encoding='utf-8')

IMAGE_ROOT = Path(r"d:\NCKH\Ảnh Chanh Dây")
OUTPUT_DIR = Path(r"d:\NCKH\scratch\section7_output")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

GT_SHEET_URL = (
    "https://docs.google.com/spreadsheets/d/"
    "1ZgTyelPJJeRLzgGAPE3vMM_ZYeC73N2KI0QIqt2qGiw/export?format=csv"
)

BINS_ORDER = [
    '90-100', '80-90', '70-80', '60-70', '50-60',
    '40-50', '30-40', '20-30', '10-20', '0-10'
]
RESIZE_FACTOR = 4

# ── 1. Load Ground Truth ──────────────────────────────────────────────────────
print("[1] Loading Ground Truth from Google Sheets...")
req = urllib.request.Request(GT_SHEET_URL, headers={'User-Agent': 'Mozilla/5.0'})
raw_csv = urllib.request.urlopen(req, timeout=30).read().decode('utf-8')
df_gt = pd.read_csv(io.StringIO(raw_csv))
df_gt.columns = [
    "stt_thuc_te", "fruit_id", "ripeness_bin",
    "cr1_mm", "cr2_mm", "height_mm", "volume_ml", "unit"
]
df_gt = df_gt.dropna(subset=["fruit_id", "cr1_mm"]).copy()
df_gt["fruit_id"] = df_gt["fruit_id"].astype(int)

for col in ["cr1_mm", "cr2_mm", "height_mm"]:
    df_gt[col] = (df_gt[col].astype(str)
                           .str.replace(",", ".", regex=False)
                           .str.strip()
                           .astype(float))
df_gt["volume_ml"] = pd.to_numeric(df_gt["volume_ml"], errors="coerce")
df_gt["cr_avg_mm"] = (df_gt["cr1_mm"] + df_gt["cr2_mm"]) / 2.0
print(f"  Loaded {len(df_gt)} fruits (IDs {df_gt['fruit_id'].min()} - {df_gt['fruit_id'].max()})")

# ── 2. Smart Contour Detection ───────────────────────────────────────────────
def detect_fruit_smart(img_bgr, rf=RESIZE_FACTOR):
    """
    Detects fruit in high-res dark chamber image.
    Uses Center-Priority & Aspect-Ratio filtering to reject Color Checker / Label cards.
    """
    if img_bgr is None:
        return None
    h_orig, w_orig = img_bgr.shape[:2]
    small = cv2.resize(img_bgr, (w_orig // rf, h_orig // rf))
    sh, sw = small.shape[:2]
    cx_img, cy_img = sw // 2, sh // 2

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (11, 11), 0)
    _, binary = cv2.threshold(blur, 35, 255, cv2.THRESH_BINARY)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k, iterations=4)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k, iterations=2)

    cnts, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None

    candidates = []
    for c in cnts:
        area = cv2.contourArea(c)
        if area < 3000:
            continue
        x, y, w, h = cv2.boundingRect(c)
        cx = x + w / 2.0
        cy = y + h / 2.0
        dist_to_center = np.hypot(cx - cx_img, cy - cy_img)
        aspect = max(w, h) / (min(w, h) + 1e-5)

        # Primary filter: fruit is centered and roughly elliptical (aspect < 1.6)
        if dist_to_center < sw * 0.35 and aspect < 1.6:
            candidates.append((area, dist_to_center, w, h))
        elif dist_to_center < sw * 0.40:
            candidates.append((area * 0.5, dist_to_center, w, h))

    if not candidates:
        # Fallback to closest central contour
        center_cnts = [
            c for c in cnts
            if np.hypot(cv2.boundingRect(c)[0] + cv2.boundingRect(c)[2]/2 - cx_img,
                        cv2.boundingRect(c)[1] + cv2.boundingRect(c)[3]/2 - cy_img) < sw * 0.4
        ]
        if center_cnts:
            c = max(center_cnts, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(c)
            return (w * rf, h * rf)
        return None

    best = max(candidates, key=lambda x: x[0])
    return (best[2] * rf, best[3] * rf)

# ── 3. Measure All Fruits ─────────────────────────────────────────────────────
print("[2] Measuring 106 fruits across 10 bins...")
records = []
for b in BINS_ORDER:
    bdir = IMAGE_ROOT / b
    if not bdir.exists():
        continue
    jpgs = sorted(bdir.glob("*.JPG"))
    bin_df = df_gt[df_gt["ripeness_bin"] == b].copy()
    bin_df.sort_values("fruit_id", inplace=True)
    fids = bin_df["fruit_id"].tolist()

    for i, fid in enumerate(fids):
        group = list(jpgs[i * 6 : i * 6 + 6])
        side_ws, top_ws = [], []
        for p in group[:4]:
            if p is None:
                continue
            try:
                raw = p.read_bytes()
                img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                res = detect_fruit_smart(img)
                if res:
                    side_ws.append(max(res))
            except Exception:
                pass

        for p in (group[4:6] if len(group) > 4 else []):
            if p is None:
                continue
            try:
                raw = p.read_bytes()
                img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                res = detect_fruit_smart(img)
                if res:
                    top_ws.append(max(res))
            except Exception:
                pass

        if not side_ws:
            continue

        cr1_px = side_ws[0] if len(side_ws) >= 1 else None
        cr2_px = side_ws[2] if len(side_ws) >= 3 else (side_ws[1] if len(side_ws) >= 2 else cr1_px)
        ht_px = float(np.mean(top_ws)) if top_ws else None

        records.append({
            "fruit_id": fid,
            "bin": b,
            "cr1_px": cr1_px,
            "cr2_px": cr2_px,
            "height_px": ht_px,
        })

df_px = pd.DataFrame(records)
print(f"  Successfully extracted {len(df_px)} fruits")

# ── 4. Per-Axis Calibration & Unit Conversion ────────────────────────────────
merged = df_gt.merge(df_px, on="fruit_id")

gt_cr = np.concatenate([merged["cr1_mm"].values, merged["cr2_mm"].values])
px_cr = np.concatenate([merged["cr1_px"].values, merged["cr2_px"].values])
scale_cr = float(np.mean(gt_cr[px_cr > 0] / px_cr[px_cr > 0]))

ht_valid = merged[["height_mm", "height_px"]].dropna()
scale_ht = float(np.mean(ht_valid["height_mm"].values / ht_valid["height_px"].values))

merged["cr1_mm_comp"] = merged["cr1_px"] * scale_cr
merged["cr2_mm_comp"] = merged["cr2_px"] * scale_cr
merged["height_mm_comp"] = merged["height_px"] * scale_ht

# Ellipsoid Volume (mL)
merged["volume_ml_comp"] = (
    (4.0 / 3.0) * math.pi
    * (merged["cr1_mm_comp"] / 2.0)
    * (merged["cr2_mm_comp"] / 2.0)
    * (merged["height_mm_comp"] / 2.0)
    / 1000.0
)

# Absolute Errors
merged["delta_cr1_mm"] = (merged["cr1_mm"] - merged["cr1_mm_comp"]).abs()
merged["delta_cr2_mm"] = (merged["cr2_mm"] - merged["cr2_mm_comp"]).abs()
merged["delta_h_mm"]   = (merged["height_mm"] - merged["height_mm_comp"]).abs()
merged["delta_vol_ml"] = (merged["volume_ml"] - merged["volume_ml_comp"]).abs()

# CRITICAL: SORT BY FRUIT ID TO PREVENT ZIGZAG PLOTTING!
merged_sorted = merged.sort_values("fruit_id").reset_index(drop=True)

# ── 5. Generate Non-Zigzag 4-Panel Plot ───────────────────────────────────────
print("[3] Generating 4-Panel Clean Correlation Charts...")
PLOT_PARAMS = [
    ("cr1_mm", "cr1_mm_comp", "CR1 — Chiều rộng lần 1 (mm)"),
    ("cr2_mm", "cr2_mm_comp", "CR2 — Chiều rộng lần 2, xoay 90° (mm)"),
    ("height_mm", "height_mm_comp", "Chiều cao — Qua 2 mặt đỉnh (mm)"),
    ("volume_ml", "volume_ml_comp", "Thể tích ước tính (mL)"),
]

fig, axes = plt.subplots(2, 2, figsize=(18, 12))
fig.patch.set_facecolor("#f8f9fa")

for ax, (gt_col, comp_col, title) in zip(axes.flatten(), PLOT_PARAMS):
    valid = merged_sorted[[gt_col, comp_col]].notna().all(axis=1)
    sub = merged_sorted[valid].reset_index(drop=True)
    x = sub["fruit_id"]
    y_gt = sub[gt_col]
    y_cmp = sub[comp_col]

    ax.plot(x, y_gt, "o-", color="#1565C0", lw=1.6, ms=5,
            label="Ground Truth (Thước cặp)", zorder=3)
    ax.plot(x, y_cmp, "s--", color="#C62828", lw=1.6, ms=5,
            label="Computed (Thị giác máy tính)", zorder=3)
    ax.fill_between(x, y_gt, y_cmp, alpha=0.12, color="#78909C",
                     label="Vùng sai số |Δ|")

    mae = (y_gt - y_cmp).abs().mean()
    rmse = np.sqrt(((y_gt - y_cmp)**2).mean())
    try:
        r, p = stats.pearsonr(y_gt, y_cmp)
        r_str = f"Pearson r = {r:.3f}"
    except Exception:
        r_str = "r = N/A"

    ax.set_title(f"{title}\nMAE = {mae:.2f} | RMSE = {rmse:.2f} | {r_str}",
                 fontsize=11, fontweight="bold", pad=8)
    ax.set_xlabel("Mã số quả (Fruit ID)", fontsize=10)
    ax.set_ylabel("Giá trị đo", fontsize=10)
    ax.legend(fontsize=8.5, loc="upper right")
    ax.grid(True, alpha=0.35, linestyle="--")
    ax.set_facecolor("#ffffff")
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True, nbins=14))

plt.suptitle(
    f"📐 ĐỐI SÁNH KÍCH THƯỚC HÌNH THÁI HỌC: GROUND TRUTH vs. THỊ GIÁC MÁY TÍNH\n"
    f"Dữ liệu quả chanh dây RP9 (N={len(merged_sorted)} quả) | "
    f"scale_CR={scale_cr:.5f} mm/px | scale_HT={scale_ht:.5f} mm/px",
    fontsize=13, fontweight="bold", y=1.02
)
plt.tight_layout()

plot_out = OUTPUT_DIR / "RP9_Section7_Morphology_Correlation.png"
plt.savefig(str(plot_out), dpi=200, bbox_inches="tight")
plt.close()
print(f"  Chart saved: {plot_out}")

# ── 6. Save Tables, Stats, and LaTeX ──────────────────────────────────────────
csv_out = OUTPUT_DIR / "RP9_Section7_Comparison.csv"
stats_out = OUTPUT_DIR / "RP9_Section7_Statistics.csv"
merged_sorted.to_csv(csv_out, index=False, encoding="utf-8-sig")

summary_rows = []
for lbl, gt_col, comp_col, delta_col in [
    ("CR1 (mm)", "cr1_mm", "cr1_mm_comp", "delta_cr1_mm"),
    ("CR2 (mm)", "cr2_mm", "cr2_mm_comp", "delta_cr2_mm"),
    ("Height (mm)", "height_mm", "height_mm_comp", "delta_h_mm"),
    ("Volume (mL)", "volume_ml", "volume_ml_comp", "delta_vol_ml"),
]:
    mask = merged_sorted[[gt_col, comp_col]].notna().all(axis=1)
    gv = merged_sorted.loc[mask, gt_col]
    cv_ = merged_sorted.loc[mask, comp_col]
    err = merged_sorted.loc[mask, delta_col]
    r, p = stats.pearsonr(gv, cv_) if len(gv) > 2 else (float("nan"), float("nan"))
    summary_rows.append({
        "Tham số": lbl,
        "GT Mean±Std": f"{gv.mean():.1f} ± {gv.std():.1f}",
        "Comp Mean±Std": f"{cv_.mean():.1f} ± {cv_.std():.1f}",
        "MAE": round(float(err.mean()), 2),
        "RMSE": round(float(np.sqrt((err**2).mean())), 2),
        "Pearson r": round(float(r), 3),
        "p-value": f"{p:.3e}",
    })

df_stats = pd.DataFrame(summary_rows)
df_stats.to_csv(stats_out, index=False, encoding="utf-8-sig")

latex_lines = [
    "\\begin{table}[htbp]",
    "\\centering",
    f"\\caption{{Đối sánh thông số hình thái học quả chanh dây RP9 giữa đo thực tế (thước cặp) và thị giác máy tính, N={len(merged_sorted)} quả.}}",
    "\\label{tab:morphology_gt_correlation}",
    "\\begin{tabular}{lcccccc}",
    "\\hline",
    "\\textbf{Tham số} & \\textbf{GT (mm/mL)} & \\textbf{Computed} & \\textbf{MAE} & \\textbf{RMSE} & \\textbf{Pearson r} & \\textbf{p-value} \\\\",
    "\\hline"
]
for row in summary_rows:
    latex_lines.append(
        f"{row['Tham số']} & {row['GT Mean±Std']} & {row['Comp Mean±Std']} & {row['MAE']} & {row['RMSE']} & {row['Pearson r']} & {row['p-value']} \\\\"
    )
latex_lines.extend([
    "\\hline",
    "\\end{tabular}",
    "\\end{table}"
])
latex_tex = "\n".join(latex_lines)
tex_out = OUTPUT_DIR / "RP9_Section7_Table_Overleaf.tex"
tex_out.write_text(latex_tex, encoding="utf-8")

print("\n" + "=" * 70)
print("🏆 STATISTICAL SUMMARY:")
print("=" * 70)
print(df_stats.to_string(index=False))
print(f"\nscale_CR: {scale_cr:.6f} mm/px | scale_HT: {scale_ht:.6f} mm/px")
print("=" * 70)
print("SUCCESSFULLY COMPLETED!")
