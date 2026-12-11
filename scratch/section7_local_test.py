"""
RP9 Section 7 — Morphological Parameters Extraction & Ground Truth Correlation
LOCAL TEST SCRIPT
"""
import sys, io, math, urllib.request
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # non-interactive backend for local test
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from pathlib import Path
from tqdm import tqdm
from scipy import stats

sys.stdout.reconfigure(encoding='utf-8')

# =============================================================================
# CONFIG
# =============================================================================
BINS = ['0-10','10-20','20-30','30-40','40-50','50-60','60-70','70-80','80-90','90-100']

# fruit_id ordered within each bin (ascending)
# GT has fruit_id 121-226, grouped by bin (lower id = more ripe bin in their system)
# Mapping is: sort images by filename → group into blocks of 6 → assign fruit_id

IMAGE_ROOT    = Path("d:/NCKH/Ảnh Chanh Dây")
OUTPUT_DIR    = Path("d:/NCKH/scratch/section7_output")
GT_SHEET_URL  = "https://docs.google.com/spreadsheets/d/1ZgTyelPJJeRLzgGAPE3vMM_ZYeC73N2KI0QIqt2qGiw/export?format=csv"

# Resize factor for contour detection (6000×4000 → 1500×1000)
RESIZE_FACTOR = 4

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# =============================================================================
# STEP 1: LOAD GROUND TRUTH
# =============================================================================
def load_ground_truth(url_or_path: str) -> pd.DataFrame:
    if url_or_path.startswith("http"):
        resp = urllib.request.urlopen(url_or_path, timeout=30)
        raw  = resp.read().decode("utf-8")
        df   = pd.read_csv(io.StringIO(raw), header=0)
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

    df["volume_ml"]  = pd.to_numeric(df["volume_ml"], errors="coerce")
    df["cr_avg_mm"]  = (df["cr1_mm"] + df["cr2_mm"]) / 2.0

    # Sort: each bin sorted ascending by fruit_id
    bin_order = {b: i for i, b in enumerate(BINS)}
    df["_bord"] = df["ripeness_bin"].map(bin_order)
    df.sort_values(["_bord", "fruit_id"], inplace=True)
    df.drop(columns=["_bord"], inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


# =============================================================================
# STEP 2: BUILD FRUIT → IMAGE MAP
# =============================================================================
def build_fruit_image_map(image_root: Path, df_gt: pd.DataFrame) -> dict:
    """
    Strategy:
    - For each bin, collect JPG files sorted by filename.
    - Group every 6 consecutive JPGs → one fruit.
    - Assign fruit_id in order (sorted ascending within bin from GT).
    - If a bin has remainder (not divisible by 6), partial group gets padded 
      with None so that the fruit_id assignment still holds.
    """
    fruit_map = {}
    warnings  = []

    for bin_name in BINS:
        bin_dir = image_root / bin_name
        if not bin_dir.exists():
            warnings.append(f"[WARN] Bin folder not found: {bin_dir}")
            continue

        all_jpgs = sorted(bin_dir.glob("*.JPG"))
        bin_df   = df_gt[df_gt["ripeness_bin"] == bin_name].copy()
        bin_df.sort_values("fruit_id", inplace=True)
        fruit_ids = bin_df["fruit_id"].tolist()

        n_fruits  = len(fruit_ids)
        n_expected = n_fruits * 6

        if len(all_jpgs) < n_expected:
            warnings.append(
                f"[WARN] {bin_name}: {len(all_jpgs)} JPGs < {n_expected} expected "
                f"({n_fruits} fruits × 6). Last fruit may be partial."
            )

        for i, fid in enumerate(fruit_ids):
            start = i * 6
            group = all_jpgs[start : start + 6]
            # Pad with None if partial
            while len(group) < 6:
                group.append(None)
            fruit_map[fid] = {
                "side_imgs": group[:4],   # faces 1-4 → CR1, CR2
                "top_imgs" : group[4:6],  # faces 5-6 → Height
                "bin"      : bin_name,
            }

    for w in warnings:
        print(w)
    return fruit_map


# =============================================================================
# STEP 3: CONTOUR DETECTION
# =============================================================================
def detect_fruit_bbox_px(img_bgr: np.ndarray, resize_factor: int = RESIZE_FACTOR):
    """
    Detect largest fruit contour and return bounding-box width × height (px)
    at ORIGINAL resolution.
    Returns (w_px, h_px, diameter_max_px) or None.
    """
    if img_bgr is None:
        return None

    small   = cv2.resize(img_bgr,
                         (img_bgr.shape[1] // resize_factor,
                          img_bgr.shape[0] // resize_factor))
    gray    = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (15, 15), 0)

    otsu_val, _ = cv2.threshold(blurred, 0, 255,
                                cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresh_val  = max(30, int(otsu_val * 0.80))
    _, binary   = cv2.threshold(blurred, thresh_val, 255, cv2.THRESH_BINARY)

    kernel  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    binary  = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=3)
    binary  = cv2.morphologyEx(binary, cv2.MORPH_OPEN,  kernel, iterations=1)

    cnts, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL,
                                cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None

    cnt = max(cnts, key=cv2.contourArea)
    area = cv2.contourArea(cnt)
    if area < 5000:   # too small — likely noise
        return None

    x, y, w, h = cv2.boundingRect(cnt)

    # Diameter from centroid distances
    M   = cv2.moments(cnt)
    if M["m00"] > 0:
        cx = M["m10"] / M["m00"]
        cy = M["m01"] / M["m00"]
        pts = cnt.reshape(-1, 2).astype(np.float32)
        dists = np.linalg.norm(pts - np.array([cx, cy]), axis=1)
        r_max = float(dists.max())
        d_max = r_max * 2.0
    else:
        d_max = float(max(w, h))

    # Scale back to original resolution
    return (w * resize_factor, h * resize_factor, d_max * resize_factor)


def measure_fruit(fruit_info: dict) -> dict | None:
    """
    Measure CR1, CR2 (from 4 side images) and Height (from 2 top images).
    CR is the max-diameter of the fruit silhouette from each view.
    """
    side_diameters = []
    for img_path in fruit_info["side_imgs"]:
        if img_path is None:
            continue
        try:
            raw = img_path.read_bytes()
            img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            res = detect_fruit_bbox_px(img)
            if res:
                w_px, h_px, d_max_px = res
                side_diameters.append(max(w_px, h_px))   # widest extent
        except Exception as e:
            pass

    top_diameters = []
    for img_path in fruit_info["top_imgs"]:
        if img_path is None:
            continue
        try:
            raw = img_path.read_bytes()
            img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            res = detect_fruit_bbox_px(img)
            if res:
                w_px, h_px, d_max_px = res
                top_diameters.append(max(w_px, h_px))
        except Exception as e:
            pass

    if not side_diameters:
        return None

    # CR1 = view 0 (face 1), CR2 = view 2 (face 3, rotated ~90°)
    cr1_px = side_diameters[0] if len(side_diameters) >= 1 else None
    cr2_px = (side_diameters[2] if len(side_diameters) >= 3
              else side_diameters[-1] if side_diameters else None)
    ht_px  = float(np.mean(top_diameters)) if top_diameters else None

    return {
        "cr1_px"          : cr1_px,
        "cr2_px"          : cr2_px,
        "height_px"       : ht_px,
        "n_side_detected" : len(side_diameters),
        "n_top_detected"  : len(top_diameters),
    }


# =============================================================================
# STEP 4: AUTO SCALE CALIBRATION
# =============================================================================
def compute_auto_scale(df_gt: pd.DataFrame,
                       records_px: list[dict]) -> float:
    """
    Compute mm/px scale using least-squares:
    scale = sum(gt_cr * comp_cr_px) / sum(comp_cr_px^2)
    (weighted average to be robust to outliers)
    """
    df_px = pd.DataFrame(records_px)
    merged = df_gt.merge(df_px, on="fruit_id")

    gt_cr_vals   = merged["cr_avg_mm"].values
    comp_cr_vals = ((merged["cr1_px"] + merged["cr2_px"]) / 2.0).values

    # Simple mean ratio
    valid = comp_cr_vals > 0
    scale = float(np.mean(gt_cr_vals[valid] / comp_cr_vals[valid]))
    return scale


# =============================================================================
# MAIN
# =============================================================================
def run_section7(image_root: Path = IMAGE_ROOT,
                 gt_url: str = GT_SHEET_URL,
                 output_dir: Path = OUTPUT_DIR,
                 max_fruits: int | None = None,   # set for quick test
                 verbose: bool = True):
    print("=" * 70)
    print("📐 SECTION 7: MORPHOLOGICAL PARAMETERS & GROUND TRUTH CORRELATION")
    print("=" * 70)

    # ── 7.1 Load GT ──────────────────────────────────────────────────────────
    print("\n[7.1] Loading ground truth...")
    df_gt = load_ground_truth(gt_url)
    print(f"  ✅ {len(df_gt)} fruits loaded")

    # ── 7.2 Build image map ───────────────────────────────────────────────────
    print("\n[7.2] Mapping images to fruit IDs...")
    fruit_map = build_fruit_image_map(image_root, df_gt)
    print(f"  ✅ {len(fruit_map)} fruits mapped")

    # ── Quick test: limit fruits ──────────────────────────────────────────────
    fids_to_run = list(fruit_map.keys())
    if max_fruits:
        fids_to_run = fids_to_run[:max_fruits]
        print(f"  [TEST MODE] Running on first {max_fruits} fruits only")

    # ── 7.3 Measure (px) ──────────────────────────────────────────────────────
    print(f"\n[7.3] Measuring {len(fids_to_run)} fruits from images...")
    records_px = []
    failed     = []
    for fid in tqdm(fids_to_run, desc="Measuring", unit="fruit"):
        res = measure_fruit(fruit_map[fid])
        if res:
            records_px.append({"fruit_id": fid, "bin": fruit_map[fid]["bin"], **res})
        else:
            failed.append(fid)

    print(f"  ✅ Detected: {len(records_px)}/{len(fids_to_run)} "
          f"(failed: {len(failed)})")
    if failed:
        print(f"  [WARN] Failed fruit IDs: {failed}")

    # ── 7.4 Auto scale ────────────────────────────────────────────────────────
    print("\n[7.4] Computing auto-scale (mm/px)...")
    scale_mm_px = compute_auto_scale(df_gt, records_px)
    print(f"  📏 AUTO_SCALE = {scale_mm_px:.6f} mm/px")
    print(f"       → For 6000px image: fruit ~{scale_mm_px * 900:.1f} mm if 900px wide")

    # ── Convert px → mm ───────────────────────────────────────────────────────
    df_px = pd.DataFrame(records_px)
    df_px["cr1_mm_comp"]    = df_px["cr1_px"]    * scale_mm_px
    df_px["cr2_mm_comp"]    = df_px["cr2_px"]    * scale_mm_px
    df_px["height_mm_comp"] = df_px["height_px"] * scale_mm_px

    # Volume (ellipsoid): V = (4/3)π * (a)(b)(c) where a=CR1/2, b=CR2/2, c=H/2
    # Units: mm³ → cm³ = mL  (÷ 1000)
    df_px["volume_ml_comp"] = (
        (4.0 / 3.0) * math.pi
        * (df_px["cr1_mm_comp"]    / 2.0)
        * (df_px["cr2_mm_comp"]    / 2.0)
        * (df_px["height_mm_comp"] / 2.0)
        / 1000.0
    )

    df_computed = df_px[["fruit_id", "bin",
                          "cr1_mm_comp", "cr2_mm_comp",
                          "height_mm_comp", "volume_ml_comp"]].copy()

    # ── 7.5 Merge & error ─────────────────────────────────────────────────────
    df_compare = df_gt.merge(df_computed, on="fruit_id")
    df_compare["delta_cr1_mm"]  = (df_compare["cr1_mm"]    - df_compare["cr1_mm_comp"]).abs()
    df_compare["delta_cr2_mm"]  = (df_compare["cr2_mm"]    - df_compare["cr2_mm_comp"]).abs()
    df_compare["delta_h_mm"]    = (df_compare["height_mm"] - df_compare["height_mm_comp"]).abs()
    df_compare["delta_vol_ml"]  = (df_compare["volume_ml"] - df_compare["volume_ml_comp"]).abs()

    # ── 7.6 Print tables ──────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("📊 TABLE 1: GROUND TRUTH (CALIPER MEASUREMENTS)")
    print("=" * 70)
    tbl_gt = df_compare[["fruit_id","ripeness_bin",
                          "cr1_mm","cr2_mm","height_mm","volume_ml"]].copy()
    tbl_gt.columns = ["Fruit ID","Bin","CR1 (mm)","CR2 (mm)","H (mm)","Vol (mL)"]
    print(tbl_gt.round(2).to_string(index=False))

    print("\n" + "=" * 70)
    print("🤖 TABLE 2: COMPUTED (COMPUTER VISION) + ABSOLUTE ERROR |Δ|")
    print("=" * 70)
    tbl_comp = df_compare[["fruit_id","ripeness_bin",
                            "cr1_mm_comp","cr2_mm_comp",
                            "height_mm_comp","volume_ml_comp",
                            "delta_cr1_mm","delta_cr2_mm",
                            "delta_h_mm","delta_vol_ml"]].copy()
    tbl_comp.columns = ["Fruit ID","Bin",
                        "CR1 comp","CR2 comp","H comp","Vol comp",
                        "Δ CR1","Δ CR2","Δ H","Δ Vol"]
    print(tbl_comp.round(2).to_string(index=False))

    print("\n📈 MAE SUMMARY:")
    params = [
        ("CR1 (mm)",    "delta_cr1_mm"),
        ("CR2 (mm)",    "delta_cr2_mm"),
        ("Height (mm)", "delta_h_mm"),
        ("Volume (mL)", "delta_vol_ml"),
    ]
    for label, col in params:
        mae  = df_compare[col].mean()
        rmse = np.sqrt((df_compare[col]**2).mean())
        print(f"  {label:14s}: MAE={mae:.2f}  RMSE={rmse:.2f}")

    # ── 7.7 Scatter plots ─────────────────────────────────────────────────────
    print("\n[7.7] Generating scatter plots...")
    PLOT_PARAMS = [
        ("cr1_mm",    "cr1_mm_comp",    "CR1 — Chiều rộng lần 1 (mm)"),
        ("cr2_mm",    "cr2_mm_comp",    "CR2 — Chiều rộng lần 2 xoay 90° (mm)"),
        ("height_mm", "height_mm_comp", "Chiều cao — 2 mặt đỉnh (mm)"),
        ("volume_ml", "volume_ml_comp", "Thể tích ước tính (mL)"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(18, 12))
    fig.patch.set_facecolor("#f8f9fa")

    for ax, (gt_col, comp_col, title) in zip(axes.flatten(), PLOT_PARAMS):
        valid = df_compare[[gt_col, comp_col]].notna().all(axis=1)
        sub   = df_compare[valid].copy().reset_index(drop=True)
        x     = sub["fruit_id"]
        y_gt  = sub[gt_col]
        y_cmp = sub[comp_col]

        ax.plot(x, y_gt,  "o-",  color="#1565C0", lw=1.5, ms=5,
                label="Ground Truth (Caliper)", zorder=3)
        ax.plot(x, y_cmp, "s--", color="#C62828", lw=1.5, ms=5,
                label="Computed (CV)", zorder=3)
        ax.fill_between(x, y_gt, y_cmp, alpha=0.12, color="#78909C",
                         label="Sai số |Δ|")

        mae  = (y_gt - y_cmp).abs().mean()
        rmse = np.sqrt(((y_gt - y_cmp)**2).mean())
        try:
            r, p = stats.pearsonr(y_gt, y_cmp)
            r_str = f"Pearson r={r:.3f}"
        except Exception:
            r_str = "r=N/A"

        ax.set_title(f"{title}\nMAE={mae:.2f} | RMSE={rmse:.2f} | {r_str}",
                     fontsize=10, fontweight="bold", pad=6)
        ax.set_xlabel("Mã số quả (Fruit ID)", fontsize=9)
        ax.set_ylabel("Giá trị đo", fontsize=9)
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(True, alpha=0.3, linestyle="--")
        ax.set_facecolor("#ffffff")
        ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True, nbins=12))

    plt.suptitle(
        "📐 TƯƠNG QUAN KÍCH THƯỚC VẬT LÝ: GROUND TRUTH vs. THỊ GIÁC MÁY TÍNH\n"
        f"RP9 Passion Fruit — N={len(df_compare)} quả | Scale={scale_mm_px:.5f} mm/px",
        fontsize=13, fontweight="bold", y=1.02
    )
    plt.tight_layout()

    plot_path = output_dir / "RP9_Section7_Morphology_Correlation.png"
    plt.savefig(str(plot_path), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  💾 Plot saved: {plot_path}")

    # ── 7.8 Save CSV & Stats ──────────────────────────────────────────────────
    csv_path = output_dir / "RP9_Section7_Comparison.csv"
    df_compare.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"  💾 CSV saved: {csv_path}")

    # Stats summary
    summary_rows = []
    for label, gt_col, comp_col in [
        ("CR1 (mm)",    "cr1_mm",    "cr1_mm_comp"),
        ("CR2 (mm)",    "cr2_mm",    "cr2_mm_comp"),
        ("Height (mm)", "height_mm", "height_mm_comp"),
        ("Volume (mL)", "volume_ml", "volume_ml_comp"),
    ]:
        mask = df_compare[[gt_col, comp_col]].notna().all(axis=1)
        gt_v, cp_v = df_compare.loc[mask, gt_col], df_compare.loc[mask, comp_col]
        err = (gt_v - cp_v).abs()
        r, p = stats.pearsonr(gt_v, cp_v) if len(gt_v) > 2 else (float("nan"), float("nan"))
        summary_rows.append({
            "Parameter"     : label,
            "GT_mean"       : round(float(gt_v.mean()), 2),
            "GT_std"        : round(float(gt_v.std()), 2),
            "Comp_mean"     : round(float(cp_v.mean()), 2),
            "Comp_std"      : round(float(cp_v.std()), 2),
            "MAE"           : round(float(err.mean()), 2),
            "RMSE"          : round(float(np.sqrt((err**2).mean())), 2),
            "Pearson_r"     : round(float(r), 3),
            "p_value"       : f"{p:.3e}",
        })

    df_stats = pd.DataFrame(summary_rows)
    stats_path = output_dir / "RP9_Section7_Statistics.csv"
    df_stats.to_csv(stats_path, index=False, encoding="utf-8-sig")
    print(f"  💾 Stats saved: {stats_path}")

    print("\n" + "=" * 70)
    print("✅ Section 7 complete!")
    print("=" * 70)
    return {
        "df_gt"      : df_gt,
        "df_computed": df_computed,
        "df_compare" : df_compare,
        "df_stats"   : df_stats,
        "scale_mm_px": scale_mm_px,
        "plot_path"  : plot_path,
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true",
                        help="Quick test: run on first 5 fruits only")
    args = parser.parse_args()

    run_section7(max_fruits=5 if args.test else None)
