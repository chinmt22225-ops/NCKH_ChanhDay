"""
RP9 SECTION 7 — MORPHOLOGICAL PARAMETERS & GROUND TRUTH CORRELATION
=======================================================================
Notebook cells to be appended after Cell 12 (LaTeX Export).
Both LOCAL and COLAB versions included via IS_COLAB flag.

Author  : RP9 AI Research Pipeline
Version : 2.0 (per-axis scale calibration)
"""

# ==============================================================================
# CELL 13 — MARKDOWN (header)
# ==============================================================================
# ## 📐 SECTION 7: PHÂN TÍCH THÔNG SỐ HÌNH THÁI HỌC & ĐỐI SÁNH GROUND TRUTH
# Pipeline tự động đo đạc từ ảnh gốc 6 mặt, đơn vị mm — so sánh với thước cặp.


# ==============================================================================
# CELL 14 — IMPORTS & CONFIG (Section 7)
# ==============================================================================
import io, math, urllib.request
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from pathlib import Path
from tqdm.auto import tqdm
from scipy import stats

# ── Environment detection ──────────────────────────────────────────────────────
try:
    import google.colab
    IS_COLAB = True
except ImportError:
    IS_COLAB = False

# ── Paths (auto-switch local ↔ Colab) ─────────────────────────────────────────
if IS_COLAB:
    # Đảm bảo Drive đã mount (Cell 1 đã mount rồi — chỉ ghi path)
    SEC7_IMAGE_ROOT = Path("/content/drive/MyDrive/Anh_Chanh_Day")
    # ↑ Thay bằng đường dẫn thực tế trên Drive của bạn
    # VD: nếu folder tên "Ảnh Chanh Dây" thì:
    # SEC7_IMAGE_ROOT = Path("/content/drive/MyDrive/Ảnh Chanh Dây")
    SEC7_OUTPUT_DIR = Path(GLOBAL_CONFIG["output_dir"]) / "Section7"
else:
    SEC7_IMAGE_ROOT = Path(r"d:\NCKH\Ảnh Chanh Dây")
    SEC7_OUTPUT_DIR = Path(r"d:\NCKH\scratch\section7_output")

SEC7_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Ground Truth sheet ──────────────────────────────────────────────────────────
GT_SHEET_URL = (
    "https://docs.google.com/spreadsheets/d/"
    "1ZgTyelPJJeRLzgGAPE3vMM_ZYeC73N2KI0QIqt2qGiw/export?format=csv"
)

# ── Processing config ──────────────────────────────────────────────────────────
BINS_ORDER    = ['0-10','10-20','20-30','30-40','40-50',
                 '50-60','60-70','70-80','80-90','90-100']
RESIZE_FACTOR = 4   # 6000×4000 → 1500×1000 for speed

print(f"✅ Section 7 config ready  |  IS_COLAB={IS_COLAB}")
print(f"   IMAGE_ROOT : {SEC7_IMAGE_ROOT}")
print(f"   OUTPUT_DIR : {SEC7_OUTPUT_DIR}")


# ==============================================================================
# CELL 15 — SUB-SECTION 7.1 & 7.2: LOAD GT + MAPPING
# ==============================================================================

# ─── 7.1 Load Ground Truth ────────────────────────────────────────────────────
def sec7_load_gt(url_or_path: str) -> pd.DataFrame:
    """Load caliper ground truth. Handles VN decimal (comma→dot)."""
    if str(url_or_path).startswith("http"):
        resp = urllib.request.urlopen(url_or_path, timeout=30)
        df   = pd.read_csv(io.StringIO(resp.read().decode("utf-8")))
    else:
        df = pd.read_csv(url_or_path, encoding="utf-8-sig")

    df.columns = ["stt_thuc_te", "fruit_id", "ripeness_bin",
                  "cr1_mm", "cr2_mm", "height_mm", "volume_ml", "unit"]
    df = df.dropna(subset=["fruit_id", "cr1_mm"]).copy()
    df["fruit_id"] = df["fruit_id"].astype(int)

    for col in ["cr1_mm", "cr2_mm", "height_mm"]:
        df[col] = (df[col].astype(str)
                          .str.replace(",", ".", regex=False)
                          .str.strip()
                          .astype(float))
    df["volume_ml"] = pd.to_numeric(df["volume_ml"], errors="coerce")
    df["cr_avg_mm"] = (df["cr1_mm"] + df["cr2_mm"]) / 2.0

    # Sort: each bin sorted ascending by fruit_id to match image order
    bin_order = {b: i for i, b in enumerate(BINS_ORDER)}
    df["_bo"] = df["ripeness_bin"].map(bin_order)
    df.sort_values(["_bo", "fruit_id"], inplace=True)
    df.drop(columns=["_bo"], inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


# ─── 7.2 Build Fruit → Image Map ──────────────────────────────────────────────
def sec7_build_fruit_map(image_root: Path, df_gt: pd.DataFrame) -> dict:
    """
    Mapping rule:
    - For each bin: collect JPG files sorted by filename (ascending).
    - Group consecutive files into blocks of 6 per fruit.
    - Assign fruit_id in ascending order from GT.
    - If a bin has < N×6 images (missing file), pad with None.
    - Face order: [1,2,3,4] = side views (CR1, CR2), [5,6] = top views (Height).
    """
    fruit_map = {}
    for bin_name in BINS_ORDER:
        bin_dir = image_root / bin_name
        if not bin_dir.exists():
            print(f"⚠️ Folder not found: {bin_dir}")
            continue

        all_jpgs  = sorted(bin_dir.glob("*.JPG"))
        bin_df    = df_gt[df_gt["ripeness_bin"] == bin_name].copy()
        bin_df.sort_values("fruit_id", inplace=True)
        fruit_ids = bin_df["fruit_id"].tolist()

        n_expected = len(fruit_ids) * 6
        if len(all_jpgs) < n_expected:
            print(f"⚠️ {bin_name}: {len(all_jpgs)} JPGs < {n_expected} expected "
                  f"({len(fruit_ids)} fruits × 6). Partial group padded with None.")

        for i, fid in enumerate(fruit_ids):
            group = list(all_jpgs[i*6 : i*6+6])
            while len(group) < 6:
                group.append(None)   # pad missing image
            fruit_map[fid] = {
                "side_imgs": group[:4],   # faces 1-4 → CR
                "top_imgs" : group[4:6],  # faces 5-6 → Height
                "bin"      : bin_name,
            }
    return fruit_map


print("[7.1] Loading ground truth from Google Sheets...")
df_gt_sec7 = sec7_load_gt(GT_SHEET_URL)
print(f"  ✅ {len(df_gt_sec7)} fruits loaded")

print("\n[7.2] Building fruit → image map...")
fruit_map_sec7 = sec7_build_fruit_map(SEC7_IMAGE_ROOT, df_gt_sec7)
print(f"  ✅ {len(fruit_map_sec7)} fruits mapped")

# Verification table
print("\n📋 Verification: Images per bin")
print(f"  {'Bin':8s} | {'GT':>5s} | {'JPGs':>6s} | {'÷6':>5s} | {'rem':>4s} | Status")
print("  " + "-"*55)
for b in BINS_ORDER:
    gt_n  = len(df_gt_sec7[df_gt_sec7["ripeness_bin"]==b])
    bdir  = SEC7_IMAGE_ROOT / b
    n_jpg = len(sorted(bdir.glob("*.JPG"))) if bdir.exists() else 0
    d, r  = divmod(n_jpg, 6)
    ok    = "✅" if d == gt_n else "⚠️ MISMATCH"
    print(f"  {b:8s} | {gt_n:5d} | {n_jpg:6d} | {d:5d} | {r:4d} | {ok}")


# ==============================================================================
# CELL 16 — SUB-SECTION 7.3: CONTOUR DETECTION & MEASUREMENT
# ==============================================================================

def sec7_detect_bbox(img_bgr: np.ndarray,
                     rf: int = RESIZE_FACTOR) -> tuple | None:
    """
    Detect largest fruit contour in a 6000×4000 image.
    Returns (w_px, h_px, d_max_px) at ORIGINAL resolution, or None.
    """
    if img_bgr is None:
        return None

    # Downsample for speed
    small   = cv2.resize(img_bgr,
                          (img_bgr.shape[1]//rf, img_bgr.shape[0]//rf))
    gray    = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (15, 15), 0)

    otsu, _ = cv2.threshold(blurred, 0, 255,
                              cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, binary = cv2.threshold(blurred, max(30, int(otsu*0.80)), 255,
                               cv2.THRESH_BINARY)

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k, iterations=3)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN,  k, iterations=1)

    cnts, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL,
                                 cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None

    cnt  = max(cnts, key=cv2.contourArea)
    area = cv2.contourArea(cnt)
    if area < 5000:
        return None

    x, y, w, h = cv2.boundingRect(cnt)

    # Maximum diameter via centroid distances
    M = cv2.moments(cnt)
    if M["m00"] > 0:
        cx, cy = M["m10"]/M["m00"], M["m01"]/M["m00"]
        pts    = cnt.reshape(-1, 2).astype(np.float32)
        dists  = np.linalg.norm(pts - [cx, cy], axis=1)
        d_max  = float(dists.max()) * 2.0
    else:
        d_max  = float(max(w, h))

    return (w*rf, h*rf, d_max*rf)


def sec7_measure_fruit(fruit_info: dict) -> dict | None:
    """
    Measure one fruit using all 6 images.
    CR1, CR2 from faces 1-4 (side views).
    Height from faces 5-6 (top views).
    """
    side_diams, top_diams = [], []

    for img_path in fruit_info["side_imgs"]:
        if img_path is None:
            continue
        try:
            img = cv2.imdecode(
                np.frombuffer(img_path.read_bytes(), np.uint8),
                cv2.IMREAD_COLOR)
            res = sec7_detect_bbox(img)
            if res:
                w, h, d = res
                side_diams.append(max(w, h))
        except Exception:
            pass

    for img_path in fruit_info["top_imgs"]:
        if img_path is None:
            continue
        try:
            img = cv2.imdecode(
                np.frombuffer(img_path.read_bytes(), np.uint8),
                cv2.IMREAD_COLOR)
            res = sec7_detect_bbox(img)
            if res:
                w, h, d = res
                top_diams.append(max(w, h))
        except Exception:
            pass

    if not side_diams:
        return None

    # CR1 = face 1, CR2 = face 3 (perpendicular), fallback to last available
    cr1_px = side_diams[0] if len(side_diams) >= 1 else None
    cr2_px = (side_diams[2] if len(side_diams) >= 3 else
              side_diams[-1] if len(side_diams) >= 2 else cr1_px)
    ht_px  = float(np.mean(top_diams)) if top_diams else None

    return {
        "cr1_px"          : cr1_px,
        "cr2_px"          : cr2_px,
        "height_px"       : ht_px,
        "n_side_detected" : len(side_diams),
        "n_top_detected"  : len(top_diams),
    }


print("[7.3] Measuring morphological parameters from images...")
print(f"      Estimated time: ~{len(fruit_map_sec7)*1.2/60:.1f} minutes")

records_px_sec7, failed_fids = [], []
for fid in tqdm(sorted(fruit_map_sec7.keys()), desc="Measuring", unit="fruit"):
    res = sec7_measure_fruit(fruit_map_sec7[fid])
    if res:
        records_px_sec7.append({
            "fruit_id": fid,
            "bin"     : fruit_map_sec7[fid]["bin"],
            **res
        })
    else:
        failed_fids.append(fid)

df_px_sec7 = pd.DataFrame(records_px_sec7)
print(f"\n  ✅ Detected: {len(records_px_sec7)}/{len(fruit_map_sec7)} fruits")
if failed_fids:
    print(f"  ⚠️ Failed fruit IDs: {failed_fids}")


# ==============================================================================
# CELL 17 — SUB-SECTION 7.4: AUTO SCALE CALIBRATION (Per Axis)
# ==============================================================================

def sec7_compute_scales(df_gt: pd.DataFrame,
                         df_px: pd.DataFrame) -> tuple[float, float]:
    """
    Compute mm/px scale separately for:
    - scale_cr : lateral diameter (CR1, CR2) from side views
    - scale_ht : axial length (Height) from top views

    Method: mean ratio GT_mm / measured_px across all valid samples.
    """
    merged = df_gt.merge(df_px, on="fruit_id")

    # CR scale: pool CR1 and CR2 measurements
    gt_cr  = np.concatenate([merged["cr1_mm"].values,
                              merged["cr2_mm"].values])
    px_cr  = np.concatenate([merged["cr1_px"].values,
                              merged["cr2_px"].values])
    valid  = px_cr > 0
    scale_cr = float(np.mean(gt_cr[valid] / px_cr[valid]))

    # Height scale: top-view measurements only
    ht_df  = merged[["height_mm", "height_px"]].dropna()
    ht_df  = ht_df[ht_df["height_px"] > 0]
    if len(ht_df) > 0:
        scale_ht = float(np.mean(ht_df["height_mm"].values /
                                  ht_df["height_px"].values))
    else:
        scale_ht = scale_cr   # fallback if no top-view data

    return scale_cr, scale_ht


print("[7.4] Computing per-axis calibration scale...")
scale_cr_sec7, scale_ht_sec7 = sec7_compute_scales(df_gt_sec7, df_px_sec7)

print(f"  📏 scale_CR = {scale_cr_sec7:.6f} mm/px  (lateral — side views)")
print(f"  📏 scale_HT = {scale_ht_sec7:.6f} mm/px  (axial   — top views)")
print(f"  ≈ For a 700px-wide fruit: {700*scale_cr_sec7:.1f} mm laterally")

# Convert px → mm
df_px_sec7["cr1_mm_comp"]    = df_px_sec7["cr1_px"]    * scale_cr_sec7
df_px_sec7["cr2_mm_comp"]    = df_px_sec7["cr2_px"]    * scale_cr_sec7
df_px_sec7["height_mm_comp"] = df_px_sec7["height_px"] * scale_ht_sec7

# Volume: ellipsoid model  V = (4/3)π·a·b·c   [mm³ → mL ÷ 1000]
df_px_sec7["volume_ml_comp"] = (
    (4.0/3.0) * math.pi
    * (df_px_sec7["cr1_mm_comp"]    / 2.0)
    * (df_px_sec7["cr2_mm_comp"]    / 2.0)
    * (df_px_sec7["height_mm_comp"] / 2.0)
    / 1000.0
)

df_computed_sec7 = df_px_sec7[[
    "fruit_id","bin",
    "cr1_mm_comp","cr2_mm_comp","height_mm_comp","volume_ml_comp"
]].copy()

print("\n✅ Conversion complete")


# ==============================================================================
# CELL 18 — SUB-SECTION 7.5: COMPARISON TABLES
# ==============================================================================

df_compare_sec7 = df_gt_sec7.merge(df_computed_sec7, on="fruit_id")

# Absolute errors
df_compare_sec7["delta_cr1_mm"]  = (df_compare_sec7["cr1_mm"]    - df_compare_sec7["cr1_mm_comp"]).abs()
df_compare_sec7["delta_cr2_mm"]  = (df_compare_sec7["cr2_mm"]    - df_compare_sec7["cr2_mm_comp"]).abs()
df_compare_sec7["delta_h_mm"]    = (df_compare_sec7["height_mm"] - df_compare_sec7["height_mm_comp"]).abs()
df_compare_sec7["delta_vol_ml"]  = (df_compare_sec7["volume_ml"] - df_compare_sec7["volume_ml_comp"]).abs()

# ── TABLE 1: Ground Truth ──────────────────────────────────────────────────────
print("=" * 72)
print("📊 BẢNG 1: DỮ LIỆU THƯỚC CẶP (GROUND TRUTH CALIPER)")
print("=" * 72)
tbl1 = df_compare_sec7[[
    "fruit_id","ripeness_bin","cr1_mm","cr2_mm","height_mm","volume_ml"
]].copy()
tbl1.columns = ["Fruit ID","Bin (độ chín)","CR1 (mm)","CR2 (mm)","H (mm)","Vol (mL)"]
tbl1_display = tbl1.round(2)
try:
    display(tbl1_display)   # Jupyter/Colab
except NameError:
    print(tbl1_display.to_string(index=False))

# ── TABLE 2: Computed + Error ──────────────────────────────────────────────────
print("\n" + "=" * 72)
print("🤖 BẢNG 2: GIÁ TRỊ MÁY TÍNH TOÁN + SAI SỐ TUYỆT ĐỐI |Δ|")
print("=" * 72)
tbl2 = df_compare_sec7[[
    "fruit_id","ripeness_bin",
    "cr1_mm_comp","cr2_mm_comp","height_mm_comp","volume_ml_comp",
    "delta_cr1_mm","delta_cr2_mm","delta_h_mm","delta_vol_ml"
]].copy()
tbl2.columns = ["Fruit ID","Bin","CR1 comp","CR2 comp","H comp","Vol comp",
                "|ΔCR1|","|ΔCR2|","|ΔH|","|ΔVol|"]
tbl2_display = tbl2.round(2)
try:
    display(tbl2_display)
except NameError:
    print(tbl2_display.to_string(index=False))

# ── MAE / RMSE summary ────────────────────────────────────────────────────────
print("\n📈 TỔNG HỢP SAI SỐ (MAE & RMSE):")
print(f"  {'Tham số':15s} | {'MAE':>7s} | {'RMSE':>7s}")
print("  " + "-"*38)
for lbl, col in [("CR1 (mm)","delta_cr1_mm"),("CR2 (mm)","delta_cr2_mm"),
                  ("Height (mm)","delta_h_mm"),("Volume (mL)","delta_vol_ml")]:
    mae  = df_compare_sec7[col].mean()
    rmse = np.sqrt((df_compare_sec7[col]**2).mean())
    print(f"  {lbl:15s} | {mae:7.2f} | {rmse:7.2f}")


# ==============================================================================
# CELL 19 — SUB-SECTION 7.6: 4 SCATTER PLOTS
# ==============================================================================

PLOT_PARAMS = [
    ("cr1_mm",    "cr1_mm_comp",    "CR1 — Chiều rộng lần 1 (mm)"),
    ("cr2_mm",    "cr2_mm_comp",    "CR2 — Chiều rộng lần 2, xoay 90° (mm)"),
    ("height_mm", "height_mm_comp", "Chiều cao — Qua 2 mặt đỉnh (mm)"),
    ("volume_ml", "volume_ml_comp", "Thể tích ước tính (mL)"),
]

fig, axes = plt.subplots(2, 2, figsize=(18, 12))
fig.patch.set_facecolor("#f8f9fa")

for ax, (gt_col, comp_col, title) in zip(axes.flatten(), PLOT_PARAMS):
    valid = df_compare_sec7[[gt_col, comp_col]].notna().all(axis=1)
    sub   = df_compare_sec7[valid].reset_index(drop=True)
    x     = sub["fruit_id"]
    y_gt  = sub[gt_col]
    y_cmp = sub[comp_col]

    ax.plot(x, y_gt,  "o-",  color="#1565C0", lw=1.5, ms=5,
            label="Ground Truth (Thước cặp)", zorder=3)
    ax.plot(x, y_cmp, "s--", color="#C62828", lw=1.5, ms=5,
            label="Computed (Thị giác máy)", zorder=3)
    ax.fill_between(x, y_gt, y_cmp, alpha=0.12, color="#78909C",
                     label="Sai số |Δ|")

    mae  = (y_gt - y_cmp).abs().mean()
    rmse = np.sqrt(((y_gt - y_cmp)**2).mean())
    try:
        r, p  = stats.pearsonr(y_gt, y_cmp)
        r_str = f"Pearson r={r:.3f}"
    except Exception:
        r_str = "r=N/A"

    ax.set_title(f"{title}\nMAE={mae:.2f}  |  RMSE={rmse:.2f}  |  {r_str}",
                 fontsize=10, fontweight="bold", pad=6)
    ax.set_xlabel("Mã số quả (Fruit ID)", fontsize=9)
    ax.set_ylabel("Giá trị đo", fontsize=9)
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.set_facecolor("#ffffff")
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True, nbins=14))

plt.suptitle(
    "📐 TƯƠNG QUAN KÍCH THƯỚC VẬT LÝ: GROUND TRUTH vs. THỊ GIÁC MÁY TÍNH\n"
    f"RP9 Chanh Dây — N={len(df_compare_sec7)} quả  |  "
    f"scale_CR={scale_cr_sec7:.5f} mm/px  |  scale_HT={scale_ht_sec7:.5f} mm/px",
    fontsize=12, fontweight="bold", y=1.02
)
plt.tight_layout()

plot_path_sec7 = SEC7_OUTPUT_DIR / "RP9_Section7_Morphology_Correlation.png"
plt.savefig(str(plot_path_sec7), dpi=200, bbox_inches="tight")
plt.show()
print(f"💾 Plot saved: {plot_path_sec7}")


# ==============================================================================
# CELL 20 — SUB-SECTION 7.7: STATISTICAL SUMMARY & LATEX EXPORT
# ==============================================================================

summary_rows = []
for lbl, gt_col, comp_col in [
    ("CR1 (mm)",    "cr1_mm",    "cr1_mm_comp"),
    ("CR2 (mm)",    "cr2_mm",    "cr2_mm_comp"),
    ("Height (mm)", "height_mm", "height_mm_comp"),
    ("Volume (mL)", "volume_ml", "volume_ml_comp"),
]:
    mask = df_compare_sec7[[gt_col, comp_col]].notna().all(axis=1)
    gv   = df_compare_sec7.loc[mask, gt_col]
    cv_  = df_compare_sec7.loc[mask, comp_col]
    err  = (gv - cv_).abs()
    r, p = stats.pearsonr(gv, cv_) if len(gv) > 2 else (float("nan"), float("nan"))
    summary_rows.append({
        "Tham số"      : lbl,
        "GT mean±std"  : f"{gv.mean():.1f}±{gv.std():.1f}",
        "Comp mean±std": f"{cv_.mean():.1f}±{cv_.std():.1f}",
        "MAE"          : round(float(err.mean()), 2),
        "RMSE"         : round(float(np.sqrt((err**2).mean())), 2),
        "Pearson r"    : round(float(r), 3),
        "p-value"      : f"{p:.3e}",
    })

df_stats_sec7 = pd.DataFrame(summary_rows)
print("=" * 72)
print("📊 BẢNG THỐNG KÊ TỔNG HỢP SECTION 7")
print("=" * 72)
try:
    display(df_stats_sec7)
except NameError:
    print(df_stats_sec7.to_string(index=False))

# Save CSV outputs
csv_path_sec7   = SEC7_OUTPUT_DIR / "RP9_Section7_Comparison.csv"
stats_path_sec7 = SEC7_OUTPUT_DIR / "RP9_Section7_Statistics.csv"
df_compare_sec7.to_csv(csv_path_sec7,   index=False, encoding="utf-8-sig")
df_stats_sec7.to_csv(stats_path_sec7,   index=False, encoding="utf-8-sig")
print(f"\n💾 Comparison CSV : {csv_path_sec7}")
print(f"💾 Statistics CSV : {stats_path_sec7}")

# LaTeX table
r_vals  = {row["Tham số"]: row for row in summary_rows}
def _r(p, k): return r_vals[p][k]

latex_sec7 = f"""\
% ─── Section 7: Morphological Parameter Correlation Table ───────────────────
\\begin{{table}}[htbp]
\\centering
\\caption{{Đối sánh thông số hình thái học quả chanh dây RP9 giữa đo thực tế (thước cặp) và \\
thị giác máy tính (6-view contour detection), N={len(df_compare_sec7)} quả.}}
\\label{{tab:morphology_gt_correlation}}
\\begin{{tabular}}{{lcccccc}}
\\hline
\\textbf{{Tham số}} & \\textbf{{GT (mm/mL)}} & \\textbf{{Computed}} & \\textbf{{MAE}} & \\textbf{{RMSE}} & \\textbf{{Pearson r}} & \\textbf{{p-value}} \\\\
\\hline
CR1 (mm)    & {_r('CR1 (mm)',    'GT mean±std')} & {_r('CR1 (mm)',    'Comp mean±std')} & {_r('CR1 (mm)',    'MAE')} & {_r('CR1 (mm)',    'RMSE')} & {_r('CR1 (mm)',    'Pearson r')} & {_r('CR1 (mm)',    'p-value')} \\\\
CR2 (mm)    & {_r('CR2 (mm)',    'GT mean±std')} & {_r('CR2 (mm)',    'Comp mean±std')} & {_r('CR2 (mm)',    'MAE')} & {_r('CR2 (mm)',    'RMSE')} & {_r('CR2 (mm)',    'Pearson r')} & {_r('CR2 (mm)',    'p-value')} \\\\
Height (mm) & {_r('Height (mm)', 'GT mean±std')} & {_r('Height (mm)', 'Comp mean±std')} & {_r('Height (mm)', 'MAE')} & {_r('Height (mm)', 'RMSE')} & {_r('Height (mm)', 'Pearson r')} & {_r('Height (mm)', 'p-value')} \\\\
Volume (mL) & {_r('Volume (mL)', 'GT mean±std')} & {_r('Volume (mL)', 'Comp mean±std')} & {_r('Volume (mL)', 'MAE')} & {_r('Volume (mL)', 'RMSE')} & {_r('Volume (mL)', 'Pearson r')} & {_r('Volume (mL)', 'p-value')} \\\\
\\hline
\\end{{tabular}}
\\end{{table}}
"""

tex_path_sec7 = SEC7_OUTPUT_DIR / "RP9_Section7_Table_Overleaf.tex"
tex_path_sec7.write_text(latex_sec7, encoding="utf-8")
print(f"💾 LaTeX table    : {tex_path_sec7}")
print("\n✅ Section 7 hoàn tất!")
