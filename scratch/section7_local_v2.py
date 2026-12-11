"""
RP9 Section 7 — Morphological Parameters Extraction & Ground Truth Correlation
LOCAL TEST SCRIPT v2 (with per-axis auto-scale calibration)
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
from tqdm import tqdm
from scipy import stats

sys.stdout.reconfigure(encoding='utf-8')

# =============================================================================
# CONFIG
# =============================================================================
BINS = ['0-10','10-20','20-30','30-40','40-50','50-60','60-70','70-80','80-90','90-100']

IMAGE_ROOT   = Path("d:/NCKH/Ảnh Chanh Dây")
OUTPUT_DIR   = Path("d:/NCKH/scratch/section7_output")
GT_SHEET_URL = ("https://docs.google.com/spreadsheets/d/"
                "1ZgTyelPJJeRLzgGAPE3vMM_ZYeC73N2KI0QIqt2qGiw/export?format=csv")
RESIZE_FACTOR = 4   # 6000→1500, 4000→1000
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# 7.1 LOAD GROUND TRUTH
# =============================================================================
def load_ground_truth(url_or_path: str) -> pd.DataFrame:
    if url_or_path.startswith("http"):
        resp = urllib.request.urlopen(url_or_path, timeout=30)
        df   = pd.read_csv(io.StringIO(resp.read().decode("utf-8")))
    else:
        df = pd.read_csv(url_or_path, encoding="utf-8-sig")

    df.columns = ["stt_thuc_te","fruit_id","ripeness_bin",
                  "cr1_mm","cr2_mm","height_mm","volume_ml","unit"]
    df = df.dropna(subset=["fruit_id","cr1_mm"]).copy()
    df["fruit_id"] = df["fruit_id"].astype(int)

    for col in ["cr1_mm","cr2_mm","height_mm"]:
        df[col] = (df[col].astype(str)
                          .str.replace(",",".").str.strip().astype(float))
    df["volume_ml"] = pd.to_numeric(df["volume_ml"], errors="coerce")
    df["cr_avg_mm"] = (df["cr1_mm"] + df["cr2_mm"]) / 2.0

    bin_order = {b:i for i,b in enumerate(BINS)}
    df["_bo"] = df["ripeness_bin"].map(bin_order)
    df.sort_values(["_bo","fruit_id"], inplace=True)
    df.drop(columns=["_bo"], inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


# =============================================================================
# 7.2 BUILD FRUIT → IMAGE MAP
# =============================================================================
def build_fruit_image_map(image_root: Path, df_gt: pd.DataFrame) -> dict:
    fruit_map = {}
    for bin_name in BINS:
        bin_dir  = image_root / bin_name
        if not bin_dir.exists():
            print(f"[WARN] Folder not found: {bin_dir}")
            continue
        all_jpgs = sorted(bin_dir.glob("*.JPG"))
        bin_df   = df_gt[df_gt["ripeness_bin"]==bin_name].copy()
        bin_df.sort_values("fruit_id", inplace=True)
        fruit_ids = bin_df["fruit_id"].tolist()

        n_expected = len(fruit_ids) * 6
        if len(all_jpgs) < n_expected:
            print(f"[WARN] {bin_name}: {len(all_jpgs)} JPGs < {n_expected} expected "
                  f"({len(fruit_ids)}×6). Partial group handled.")

        for i, fid in enumerate(fruit_ids):
            start = i * 6
            group = list(all_jpgs[start:start+6])
            while len(group) < 6:
                group.append(None)   # pad missing
            fruit_map[fid] = {
                "side_imgs": group[:4],
                "top_imgs" : group[4:6],
                "bin"      : bin_name,
            }
    return fruit_map


# =============================================================================
# 7.3 CONTOUR DETECTION
# =============================================================================
def detect_fruit_bbox_px(img_bgr: np.ndarray, rf: int = RESIZE_FACTOR):
    """Returns (w_px, h_px, d_max_px) at ORIGINAL resolution, or None."""
    if img_bgr is None:
        return None
    small   = cv2.resize(img_bgr,
                         (img_bgr.shape[1]//rf, img_bgr.shape[0]//rf))
    gray    = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (15,15), 0)
    otsu, _ = cv2.threshold(blurred, 0, 255,
                             cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, bin_ = cv2.threshold(blurred, max(30,int(otsu*0.80)), 255,
                             cv2.THRESH_BINARY)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9))
    bin_ = cv2.morphologyEx(bin_, cv2.MORPH_CLOSE, k, iterations=3)
    bin_ = cv2.morphologyEx(bin_, cv2.MORPH_OPEN,  k, iterations=1)

    cnts,_ = cv2.findContours(bin_, cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    cnt  = max(cnts, key=cv2.contourArea)
    area = cv2.contourArea(cnt)
    if area < 5000:
        return None

    x,y,w,h = cv2.boundingRect(cnt)

    M = cv2.moments(cnt)
    if M["m00"] > 0:
        cx = M["m10"]/M["m00"]; cy = M["m01"]/M["m00"]
        pts   = cnt.reshape(-1,2).astype(np.float32)
        dists = np.linalg.norm(pts - [cx,cy], axis=1)
        d_max = float(dists.max()) * 2.0
    else:
        d_max = float(max(w,h))

    return (w*rf, h*rf, d_max*rf)


def measure_fruit(fruit_info: dict) -> dict | None:
    side_diams = []
    for p in fruit_info["side_imgs"]:
        if p is None: continue
        try:
            img = cv2.imdecode(np.frombuffer(p.read_bytes(),np.uint8),
                               cv2.IMREAD_COLOR)
            res = detect_fruit_bbox_px(img)
            if res:
                w,h,d = res
                side_diams.append(max(w,h))
        except: pass

    top_diams = []
    for p in fruit_info["top_imgs"]:
        if p is None: continue
        try:
            img = cv2.imdecode(np.frombuffer(p.read_bytes(),np.uint8),
                               cv2.IMREAD_COLOR)
            res = detect_fruit_bbox_px(img)
            if res:
                w,h,d = res
                top_diams.append(max(w,h))
        except: pass

    if not side_diams:
        return None

    cr1_px = side_diams[0] if len(side_diams)>=1 else None
    cr2_px = (side_diams[2] if len(side_diams)>=3 else
              side_diams[-1] if len(side_diams)>=2 else cr1_px)
    ht_px  = float(np.mean(top_diams)) if top_diams else None

    return {
        "cr1_px"          : cr1_px,
        "cr2_px"          : cr2_px,
        "height_px"       : ht_px,
        "n_side_detected" : len(side_diams),
        "n_top_detected"  : len(top_diams),
    }


# =============================================================================
# 7.4 AUTO SCALE — Per axis (CR and Height may differ)
# =============================================================================
def compute_scales(df_gt: pd.DataFrame, df_px: pd.DataFrame):
    """
    Compute two separate scales:
    - scale_cr   : mm/px for CR1 and CR2 (from side views)
    - scale_ht   : mm/px for Height (from top views)
    Both computed as mean ratio GT/px to handle systematic camera differences.
    """
    merged = df_gt.merge(df_px, on="fruit_id")

    # CR scale: use all valid CR1 and CR2 pairs
    cr_gt  = np.concatenate([merged["cr1_mm"].values,
                              merged["cr2_mm"].values])
    cr_px_ = np.concatenate([merged["cr1_px"].values,
                              merged["cr2_px"].values])
    mask   = cr_px_ > 0
    scale_cr = float(np.mean(cr_gt[mask] / cr_px_[mask]))

    # Height scale: use valid height pairs only
    ht_valid = merged[["height_mm","height_px"]].dropna()
    ht_valid = ht_valid[ht_valid["height_px"] > 0]
    if len(ht_valid) > 0:
        scale_ht = float(np.mean(ht_valid["height_mm"].values /
                                  ht_valid["height_px"].values))
    else:
        scale_ht = scale_cr   # fallback

    return scale_cr, scale_ht


# =============================================================================
# MAIN
# =============================================================================
def run_section7(image_root: Path = IMAGE_ROOT,
                 gt_url: str = GT_SHEET_URL,
                 output_dir: Path = OUTPUT_DIR,
                 max_fruits: int | None = None):

    print("="*70)
    print("SECTION 7: MORPHOLOGICAL PARAMETERS & GROUND TRUTH CORRELATION")
    print("="*70)

    # 7.1
    print("\n[7.1] Loading ground truth...")
    df_gt = load_ground_truth(gt_url)
    print(f"  Loaded {len(df_gt)} fruits")

    # 7.2
    print("\n[7.2] Mapping images...")
    fruit_map = build_fruit_image_map(image_root, df_gt)
    print(f"  Mapped {len(fruit_map)} fruits")

    fids = list(fruit_map.keys())
    if max_fruits:
        fids = fids[:max_fruits]
        print(f"  [TEST] First {max_fruits} fruits only")

    # 7.3 Measure
    print(f"\n[7.3] Measuring {len(fids)} fruits (~{len(fids)*1.2:.0f}s)...")
    records_px, failed = [], []
    for fid in tqdm(fids, desc="Measuring", unit="fruit"):
        res = measure_fruit(fruit_map[fid])
        if res:
            records_px.append({"fruit_id":fid, "bin":fruit_map[fid]["bin"], **res})
        else:
            failed.append(fid)

    print(f"  Detected: {len(records_px)}/{len(fids)}  |  Failed: {failed}")
    df_px = pd.DataFrame(records_px)

    # 7.4 Scale calibration (per axis)
    print("\n[7.4] Computing auto-scale per axis...")
    scale_cr, scale_ht = compute_scales(df_gt, df_px)
    print(f"  scale_CR = {scale_cr:.6f} mm/px   (side views)")
    print(f"  scale_HT = {scale_ht:.6f} mm/px   (top views)")

    # px → mm
    df_px["cr1_mm_comp"]    = df_px["cr1_px"]    * scale_cr
    df_px["cr2_mm_comp"]    = df_px["cr2_px"]    * scale_cr
    df_px["height_mm_comp"] = df_px["height_px"] * scale_ht

    # Volume ellipsoid (mm³ → mL = cm³ = ÷1000)
    df_px["volume_ml_comp"] = (
        (4/3) * math.pi
        * (df_px["cr1_mm_comp"]/2)
        * (df_px["cr2_mm_comp"]/2)
        * (df_px["height_mm_comp"]/2)
        / 1000.0
    )

    df_comp = df_px[["fruit_id","bin",
                      "cr1_mm_comp","cr2_mm_comp",
                      "height_mm_comp","volume_ml_comp"]].copy()

    # 7.5 Merge & error
    df_cmp = df_gt.merge(df_comp, on="fruit_id")
    df_cmp["delta_cr1"]  = (df_cmp["cr1_mm"]    - df_cmp["cr1_mm_comp"]).abs()
    df_cmp["delta_cr2"]  = (df_cmp["cr2_mm"]    - df_cmp["cr2_mm_comp"]).abs()
    df_cmp["delta_ht"]   = (df_cmp["height_mm"] - df_cmp["height_mm_comp"]).abs()
    df_cmp["delta_vol"]  = (df_cmp["volume_ml"] - df_cmp["volume_ml_comp"]).abs()

    # 7.6 Print
    COLS_GT   = ["fruit_id","ripeness_bin","cr1_mm","cr2_mm","height_mm","volume_ml"]
    COLS_COMP = ["fruit_id","ripeness_bin",
                 "cr1_mm_comp","cr2_mm_comp","height_mm_comp","volume_ml_comp",
                 "delta_cr1","delta_cr2","delta_ht","delta_vol"]
    COL_NAMES_GT   = ["Fruit ID","Bin","CR1 (mm)","CR2 (mm)","H (mm)","Vol (mL)"]
    COL_NAMES_COMP = ["Fruit ID","Bin","CR1 comp","CR2 comp","H comp","Vol comp",
                      "|dCR1|","|dCR2|","|dH|","|dVol|"]

    print("\n" + "="*70)
    print("TABLE 1: GROUND TRUTH (Caliper)")
    print("="*70)
    t1 = df_cmp[COLS_GT].copy(); t1.columns = COL_NAMES_GT
    print(t1.round(2).to_string(index=False))

    print("\n" + "="*70)
    print("TABLE 2: COMPUTED (Computer Vision) + Error")
    print("="*70)
    t2 = df_cmp[COLS_COMP].copy(); t2.columns = COL_NAMES_COMP
    print(t2.round(2).to_string(index=False))

    print("\nMAE SUMMARY:")
    err_pairs = [("CR1(mm)","delta_cr1"),("CR2(mm)","delta_cr2"),
                 ("H(mm)","delta_ht"),("Vol(mL)","delta_vol")]
    for lbl, col in err_pairs:
        mae = df_cmp[col].mean(); rmse = np.sqrt((df_cmp[col]**2).mean())
        print(f"  {lbl:12s}: MAE={mae:.2f}  RMSE={rmse:.2f}")

    # 7.7 Scatter plots
    print("\n[7.7] Generating scatter plots...")
    PLOT_PARAMS = [
        ("cr1_mm","cr1_mm_comp","CR1 — Chieu rong lan 1 (mm)"),
        ("cr2_mm","cr2_mm_comp","CR2 — Chieu rong lan 2, xoay 90 (mm)"),
        ("height_mm","height_mm_comp","Chieu cao — 2 mat dinh (mm)"),
        ("volume_ml","volume_ml_comp","The tich uoc tinh (mL)"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(18, 12))
    fig.patch.set_facecolor("#f8f9fa")

    for ax, (gc, cc, ttl) in zip(axes.flatten(), PLOT_PARAMS):
        mask = df_cmp[[gc,cc]].notna().all(axis=1)
        sub  = df_cmp[mask].reset_index(drop=True)
        x    = sub["fruit_id"]
        yg, yc = sub[gc], sub[cc]

        ax.plot(x, yg, "o-",  color="#1565C0", lw=1.5, ms=5,
                label="Ground Truth (Caliper)", zorder=3)
        ax.plot(x, yc, "s--", color="#C62828", lw=1.5, ms=5,
                label="Computed (CV)", zorder=3)
        ax.fill_between(x, yg, yc, alpha=0.12, color="#78909C",
                         label="Error |delta|")

        mae  = (yg-yc).abs().mean()
        rmse = np.sqrt(((yg-yc)**2).mean())
        try:
            r,p = stats.pearsonr(yg, yc)
            rs  = f"Pearson r={r:.3f}"
        except:
            rs = "r=N/A"

        ax.set_title(f"{ttl}\nMAE={mae:.2f} | RMSE={rmse:.2f} | {rs}",
                     fontsize=10, fontweight="bold", pad=6)
        ax.set_xlabel("Ma so qua (Fruit ID)", fontsize=9)
        ax.set_ylabel("Gia tri do", fontsize=9)
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(True, alpha=0.3, ls="--")
        ax.set_facecolor("#ffffff")
        ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True, nbins=14))

    fig.suptitle(
        "TUONG QUAN KICH THUOC VAT LY: GROUND TRUTH vs. THI GIAC MAY TINH\n"
        f"RP9 Passion Fruit | N={len(df_cmp)} qua | "
        f"scale_CR={scale_cr:.5f} mm/px | scale_HT={scale_ht:.5f} mm/px",
        fontsize=12, fontweight="bold", y=1.02
    )
    plt.tight_layout()

    plot_path = output_dir / "RP9_Section7_Morphology_Correlation_v2.png"
    plt.savefig(str(plot_path), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Plot: {plot_path}")

    # 7.8 Save
    csv_path = output_dir / "RP9_Section7_Comparison_v2.csv"
    df_cmp.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"  CSV : {csv_path}")

    # Stats
    rows = []
    for lbl,gc,cc in [
        ("CR1 (mm)","cr1_mm","cr1_mm_comp"),
        ("CR2 (mm)","cr2_mm","cr2_mm_comp"),
        ("Height (mm)","height_mm","height_mm_comp"),
        ("Volume (mL)","volume_ml","volume_ml_comp"),
    ]:
        m = df_cmp[[gc,cc]].notna().all(axis=1)
        gv,cv_ = df_cmp.loc[m,gc], df_cmp.loc[m,cc]
        err = (gv-cv_).abs()
        r,p = stats.pearsonr(gv,cv_) if len(gv)>2 else (float('nan'),float('nan'))
        rows.append({
            "Parameter":lbl,
            "GT_mean": round(float(gv.mean()),2),
            "GT_std" : round(float(gv.std()),2),
            "Comp_mean": round(float(cv_.mean()),2),
            "Comp_std" : round(float(cv_.std()),2),
            "MAE" : round(float(err.mean()),2),
            "RMSE": round(float(np.sqrt((err**2).mean())),2),
            "Pearson_r": round(float(r),3),
            "p_value": f"{p:.3e}",
        })

    df_stats = pd.DataFrame(rows)
    stats_path = output_dir / "RP9_Section7_Statistics_v2.csv"
    df_stats.to_csv(stats_path, index=False, encoding="utf-8-sig")
    print(f"  Stats: {stats_path}")

    print("\n" + "="*70)
    print("Section 7 complete!")
    print("="*70)
    return dict(df_gt=df_gt, df_computed=df_comp, df_compare=df_cmp,
                df_stats=df_stats, scale_cr=scale_cr, scale_ht=scale_ht,
                plot_path=plot_path)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--test", action="store_true")
    a = p.parse_args()
    run_section7(max_fruits=5 if a.test else None)
