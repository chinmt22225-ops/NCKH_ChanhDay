"""
Script to append Section 7 cells to RP9_SOTA_V4_Supervised_Pipeline.ipynb
"""
import json, sys, shutil
from pathlib import Path
sys.stdout.reconfigure(encoding='utf-8')

NB_PATH = Path(r'd:\NCKH\RP9_SOTA_V4_Supervised_Pipeline.ipynb')
BACKUP  = NB_PATH.with_suffix('.ipynb.bak')

# ── Load notebook ──────────────────────────────────────────────────────────────
with open(NB_PATH, 'r', encoding='utf-8') as f:
    nb = json.load(f)

print(f'Loaded notebook: {len(nb["cells"])} cells')

# ── Backup ─────────────────────────────────────────────────────────────────────
shutil.copy2(NB_PATH, BACKUP)
print(f'Backup saved: {BACKUP}')

def markdown_cell(src: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in src.split("\n")]
    }

def code_cell(src: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in src.split("\n")]
    }

# ══════════════════════════════════════════════════════════════════════════════
# CELL 13 — Section 7 Header (Markdown)
# ══════════════════════════════════════════════════════════════════════════════
cell_13_md = """## 📐 SECTION 7: TRÍCH XUẤT THÔNG SỐ HÌNH THÁI HỌC & ĐỐI SÁNH GROUND TRUTH (mm)

Pipeline tự động trích xuất các thông số hình thái học:
- **Chiều rộng CR1, CR2** (đo 2 hướng vuông góc qua 4 ảnh mặt bên xung quanh)
- **Chiều cao Height** (đo qua 2 ảnh mặt đỉnh/cuống)
- **Thể tích ước tính Volume** (mô hình Ellipsoid $V = \\frac{4}{3}\\pi \\cdot \\frac{CR_1}{2} \\cdot \\frac{CR_2}{2} \\cdot \\frac{H}{2}$, đơn vị mL)

Dữ liệu tính toán được đối sánh trực tiếp với số liệu đo thực tế bằng thước cặp (Caliper Ground Truth, 106 quả chanh dây).
Hỗ trợ chuyển đổi mượt mà giữa môi trường **Local (Windows)** và **Google Colab**."""

# ══════════════════════════════════════════════════════════════════════════════
# CELL 14 — Imports & Config
# ══════════════════════════════════════════════════════════════════════════════
cell_14_code = """# ==============================================================================
# SECTION 7 — IMPORTS & CONFIGURATION (Local / Colab Compatibility)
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

# ── 1. Tự động nhận diện môi trường (Local / Google Colab) ────────────────────
try:
    import google.colab
    IS_COLAB = True
except ImportError:
    IS_COLAB = False

# ── 2. Đường dẫn dữ liệu ───────────────────────────────────────────────────────
if IS_COLAB:
    # Trên Colab: Thư mục chứa 10 subfolder độ chín (0-10, 10-20, ..., 90-100)
    # Lưu ý: Điều chỉnh đường dẫn nếu bạn đặt trong thư mục Drive khác
    SEC7_IMAGE_ROOT = Path("/content/drive/MyDrive/Ảnh Chanh Dây")
    SEC7_OUTPUT_DIR = Path("/content/drive/MyDrive/RP9_Output/Section7")
else:
    # Trên máy Local
    SEC7_IMAGE_ROOT = Path(r"d:/NCKH/Ảnh Chanh Dây")
    SEC7_OUTPUT_DIR = Path(r"d:/NCKH/scratch/section7_output")

SEC7_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ── 3. Google Sheets Ground Truth (Caliper) ───────────────────────────────────
GT_SHEET_URL = (
    "https://docs.google.com/spreadsheets/d/"
    "1ZgTyelPJJeRLzgGAPE3vMM_ZYeC73N2KI0QIqt2qGiw/export?format=csv"
)

# 10 ngưỡng độ chín tiêu chuẩn
BINS_ORDER = [
    '0-10', '10-20', '20-30', '30-40', '40-50',
    '50-60', '60-70', '70-80', '80-90', '90-100'
]
RESIZE_FACTOR = 4   # Tối ưu tốc độ xử lý ảnh 6000x4000 (xuống 1500x1000)

print(f"✅ Section 7 Config Sẵn Sàng | IS_COLAB = {IS_COLAB}")
print(f"   📁 Thư mục ảnh  : {SEC7_IMAGE_ROOT}")
print(f"   📁 Thư mục xuất : {SEC7_OUTPUT_DIR}")"""

# ══════════════════════════════════════════════════════════════════════════════
# CELL 15 — Load GT + Mapping (Sub 7.1 & 7.2)
# ══════════════════════════════════════════════════════════════════════════════
cell_15_code = """# ==============================================================================
# 7.1 — TẢI & CHUẨN HÓA GROUND TRUTH  |  7.2 — MAPPING ẢNH ↔ FRUIT_ID
# ==============================================================================

def sec7_load_gt(url_or_path: str) -> pd.DataFrame:
    \"\"\"Tải và làm sạch dữ liệu Ground Truth từ Google Sheets / CSV.\"\"\"
    if str(url_or_path).startswith("http"):
        req = urllib.request.Request(url_or_path, headers={'User-Agent': 'Mozilla/5.0'})
        resp = urllib.request.urlopen(req, timeout=30)
        df = pd.read_csv(io.StringIO(resp.read().decode("utf-8")))
    else:
        df = pd.read_csv(url_or_path, encoding="utf-8-sig")

    df.columns = [
        "stt_thuc_te", "fruit_id", "ripeness_bin",
        "cr1_mm", "cr2_mm", "height_mm", "volume_ml", "unit"
    ]
    df = df.dropna(subset=["fruit_id", "cr1_mm"]).copy()
    df["fruit_id"] = df["fruit_id"].astype(int)

    # Chuẩn hóa dấu thập phân tiếng Việt (dấu phẩy ',' -> dấu chấm '.')
    for col in ["cr1_mm", "cr2_mm", "height_mm"]:
        df[col] = (df[col].astype(str)
                          .str.replace(",", ".", regex=False)
                          .str.strip()
                          .astype(float))
    df["volume_ml"] = pd.to_numeric(df["volume_ml"], errors="coerce")
    df["cr_avg_mm"] = (df["cr1_mm"] + df["cr2_mm"]) / 2.0

    # Sắp xếp theo bin chuẩn và fruit_id tăng dần
    bin_map = {b: i for i, b in enumerate(BINS_ORDER)}
    df["_sort_bin"] = df["ripeness_bin"].map(bin_map)
    df.sort_values(["_sort_bin", "fruit_id"], inplace=True)
    df.drop(columns=["_sort_bin"], inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def sec7_build_fruit_map(image_root: Path, df_gt: pd.DataFrame) -> dict:
    \"\"\"
    Chiến lược mapping tuần tự:
    - Trong mỗi folder bin: sort file ảnh JPG theo tên (IMG_xxxx)
    - Cứ 6 ảnh liên tiếp tương ứng 1 quả (4 ảnh mặt bên + 2 ảnh đỉnh/cuống)
    - Gán với danh sách fruit_id tăng dần trong GT của bin đó
    \"\"\"
    fruit_map = {}
    for bin_name in BINS_ORDER:
        bin_dir = image_root / bin_name
        if not bin_dir.exists():
            print(f"⚠️ Không tìm thấy folder bin: {bin_dir}")
            continue

        all_jpgs = sorted(bin_dir.glob("*.JPG"))
        bin_df = df_gt[df_gt["ripeness_bin"] == bin_name].copy()
        bin_df.sort_values("fruit_id", inplace=True)
        fruit_ids = bin_df["fruit_id"].tolist()

        n_expected = len(fruit_ids) * 6
        if len(all_jpgs) < n_expected:
            print(f"ℹ️ {bin_name}: có {len(all_jpgs)} JPGs / kỳ vọng {n_expected} ({len(fruit_ids)} quả × 6)")

        for i, fid in enumerate(fruit_ids):
            group = list(all_jpgs[i*6 : i*6+6])
            while len(group) < 6:
                group.append(None)
            fruit_map[fid] = {
                "side_imgs": group[:4],   # 4 mặt xung quanh -> CR1, CR2
                "top_imgs": group[4:6],   # 2 mặt đỉnh -> Height
                "bin": bin_name,
            }
    return fruit_map


print("[7.1] Tải dữ liệu Ground Truth từ Google Sheets...")
df_gt_sec7 = sec7_load_gt(GT_SHEET_URL)
print(f"  ✅ Đã nạp {len(df_gt_sec7)} quả (fruit_id: {df_gt_sec7['fruit_id'].min()} - {df_gt_sec7['fruit_id'].max()})")

print("\\n[7.2] Xây dựng bản đồ ánh xạ 6 ảnh ↔ Quả...")
fruit_map_sec7 = sec7_build_fruit_map(SEC7_IMAGE_ROOT, df_gt_sec7)
print(f"  ✅ Đã ánh xạ {len(fruit_map_sec7)} quả")

print("\\n📋 Kiểm tra số lượng ảnh từng ngưỡng (Bin):")
print(f"  {'Ngưỡng Bin':12s} | {'GT':>4s} | {'Số JPG':>6s} | {'Số quả (÷6)':>11s} | Trạng thái")
print("  " + "-"*56)
for b in BINS_ORDER:
    gt_n = len(df_gt_sec7[df_gt_sec7["ripeness_bin"] == b])
    bdir = SEC7_IMAGE_ROOT / b
    n_jpg = len(sorted(bdir.glob("*.JPG"))) if bdir.exists() else 0
    d, r = divmod(n_jpg, 6)
    ok = "✅ Khớp" if d == gt_n else f"⚠️ Lệch (+{r} ảnh)"
    print(f"  {b:12s} | {gt_n:4d} | {n_jpg:6d} | {d:11d} | {ok}")"""

# ══════════════════════════════════════════════════════════════════════════════
# CELL 16 — Contour Detection & Measurement (Sub 7.3)
# ══════════════════════════════════════════════════════════════════════════════
cell_16_code = """# ==============================================================================
# 7.3 — THỊ GIÁC MÁY TÍNH: TRÍCH XUẤT ĐƯỜNG BAO & KÍCH THƯỚC (PX)
# ==============================================================================

def sec7_detect_bbox(img_bgr: np.ndarray, rf: int = RESIZE_FACTOR):
    \"\"\"
    Tách contour quả chanh dây trên phông nền tối.
    Trả về kích thước (w_px, h_px) ở độ phân giải gốc.
    \"\"\"
    if img_bgr is None:
        return None
    small = cv2.resize(img_bgr, (img_bgr.shape[1] // rf, img_bgr.shape[0] // rf))
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (11, 11), 0)

    # Phông nền chụp buồng tối (BGR ~15), quả có độ sáng > 40
    _, binary = cv2.threshold(blur, 40, 255, cv2.THRESH_BINARY)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k, iterations=4)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k, iterations=2)

    cnts, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    cnt = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(cnt) < 5000:
        return None
    x, y, w, h = cv2.boundingRect(cnt)
    return (w * rf, h * rf)


def sec7_measure_fruit(fruit_info: dict) -> dict | None:
    \"\"\"
    Đo đạc 1 quả từ bộ 6 ảnh:
    - CR1, CR2: Lấy từ 4 ảnh mặt bên (sử dụng median để lọc nhiễu góc nghiêng)
    - Height: Lấy từ 2 ảnh mặt đỉnh
    \"\"\"
    side_ws, top_ws = [], []
    for p in fruit_info["side_imgs"]:
        if p is None:
            continue
        try:
            raw = p.read_bytes()
            img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            res = sec7_detect_bbox(img)
            if res:
                side_ws.append(max(res))
        except Exception:
            pass

    for p in fruit_info["top_imgs"]:
        if p is None:
            continue
        try:
            raw = p.read_bytes()
            img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            res = sec7_detect_bbox(img)
            if res:
                top_ws.append(max(res))
        except Exception:
            pass

    if not side_ws:
        return None

    # Tách 2 cặp góc vuông góc nhau: mặt 1,3 -> CR1; mặt 2,4 -> CR2
    cr1_px = float(np.median([side_ws[i] for i in [0, 2] if i < len(side_ws)]))
    cr2_px = float(np.median([side_ws[i] for i in [1, 3] if i < len(side_ws)])) if len(side_ws) > 1 else cr1_px
    ht_px = float(np.mean(top_ws)) if top_ws else None

    return {
        "cr1_px": cr1_px,
        "cr2_px": cr2_px,
        "height_px": ht_px,
        "n_side_detected": len(side_ws),
        "n_top_detected": len(top_ws),
    }


print(f"[7.3] Đang tiến hành đo đạc {len(fruit_map_sec7)} quả từ ảnh gốc 6000x4000...")
records_px_sec7, failed_fids = [], []

for fid in tqdm(sorted(fruit_map_sec7.keys()), desc="Đo Kích Thước Quả", unit="quả"):
    res = sec7_measure_fruit(fruit_map_sec7[fid])
    if res:
        records_px_sec7.append({
            "fruit_id": fid,
            "bin": fruit_map_sec7[fid]["bin"],
            **res
        })
    else:
        failed_fids.append(fid)

df_px_sec7 = pd.DataFrame(records_px_sec7)
print(f"\\n  ✅ Đo thành công: {len(records_px_sec7)}/{len(fruit_map_sec7)} quả")
if failed_fids:
    print(f"  ⚠️ Quả chưa trích xuất được: {failed_fids}")"""

# ══════════════════════════════════════════════════════════════════════════════
# CELL 17 — Scale Calibration + Convert (Sub 7.4)
# ══════════════════════════════════════════════════════════════════════════════
cell_17_code = """# ==============================================================================
# 7.4 — HIỆU CHUẨN TỈ LỆ SCALE THEO TRỤC (PER-AXIS) & QUY ĐỔI RA MM, ML
# ==============================================================================

def sec7_compute_scales(df_gt: pd.DataFrame, df_px: pd.DataFrame):
    \"\"\"
    Hiệu chuẩn scale mm/pixel riêng cho từng góc nhìn:
    - scale_cr: mặt bên xung quanh (chiều rộng CR1, CR2)
    - scale_ht: mặt đỉnh/cuống (chiều cao Height)
    \"\"\"
    merged = df_gt.merge(df_px, on="fruit_id")

    # Chiều ngang (CR)
    gt_cr = np.concatenate([merged["cr1_mm"].values, merged["cr2_mm"].values])
    px_cr = np.concatenate([merged["cr1_px"].values, merged["cr2_px"].values])
    valid_cr = px_cr > 0
    scale_cr = float(np.mean(gt_cr[valid_cr] / px_cr[valid_cr]))

    # Chiều dọc (Height)
    ht_df = merged[["height_mm", "height_px"]].dropna()
    ht_df = ht_df[ht_df["height_px"] > 0]
    scale_ht = (float(np.mean(ht_df["height_mm"].values / ht_df["height_px"].values))
                if len(ht_df) > 0 else scale_cr)

    return scale_cr, scale_ht


print("[7.4] Tính toán hệ số scale chuyển đổi px -> mm...")
scale_cr_sec7, scale_ht_sec7 = sec7_compute_scales(df_gt_sec7, df_px_sec7)
print(f"  📏 Hệ số scale Chiều Rộng (CR): {scale_cr_sec7:.6f} mm/px")
print(f"  📏 Hệ số scale Chiều Cao  (HT): {scale_ht_sec7:.6f} mm/px")

# Quy đổi kích thước pixel -> mm
df_px_sec7["cr1_mm_comp"] = df_px_sec7["cr1_px"] * scale_cr_sec7
df_px_sec7["cr2_mm_comp"] = df_px_sec7["cr2_px"] * scale_cr_sec7
df_px_sec7["height_mm_comp"] = df_px_sec7["height_px"] * scale_ht_sec7

# Ước tính Thể tích theo mô hình Elip 3 trục (Ellipsoid):
# V = (4/3) * pi * (a * b * c)  [mm³ -> mL chia cho 1000]
df_px_sec7["volume_ml_comp"] = (
    (4.0 / 3.0) * math.pi
    * (df_px_sec7["cr1_mm_comp"] / 2.0)
    * (df_px_sec7["cr2_mm_comp"] / 2.0)
    * (df_px_sec7["height_mm_comp"] / 2.0)
    / 1000.0
)

df_computed_sec7 = df_px_sec7[[
    "fruit_id", "bin",
    "cr1_mm_comp", "cr2_mm_comp", "height_mm_comp", "volume_ml_comp"
]].copy()

print("\\n✅ Hoàn tất trích xuất thông số vật lý (mm & mL)!")
display(df_computed_sec7.round(2).head())"""

# ══════════════════════════════════════════════════════════════════════════════
# CELL 18 — Comparison Tables (Sub 7.5)
# ══════════════════════════════════════════════════════════════════════════════
cell_18_code = """# ==============================================================================
# 7.5 — HAI BẢNG ĐỐI SÁNH SONG SONG: GROUND TRUTH vs. COMPUTED (CV)
# ==============================================================================

df_compare_sec7 = df_gt_sec7.merge(df_computed_sec7, on="fruit_id")

# Tính sai số tuyệt đối
df_compare_sec7["delta_cr1_mm"] = (df_compare_sec7["cr1_mm"] - df_compare_sec7["cr1_mm_comp"]).abs()
df_compare_sec7["delta_cr2_mm"] = (df_compare_sec7["cr2_mm"] - df_compare_sec7["cr2_mm_comp"]).abs()
df_compare_sec7["delta_h_mm"]   = (df_compare_sec7["height_mm"] - df_compare_sec7["height_mm_comp"]).abs()
df_compare_sec7["delta_vol_ml"] = (df_compare_sec7["volume_ml"] - df_compare_sec7["volume_ml_comp"]).abs()

# ── BẢNG 1: Dữ liệu thực tế đo bằng thước cặp (Ground Truth) ───────────────────
print("=" * 76)
print("📊 BẢNG 1: DỮ LIỆU THỰC TẾ ĐO BẰNG THƯỚC CẶP (GROUND TRUTH CALIPER)")
print("=" * 76)
tbl1 = df_compare_sec7[[
    "fruit_id", "ripeness_bin", "cr1_mm", "cr2_mm", "height_mm", "volume_ml"
]].copy()
tbl1.columns = ["Fruit ID", "Độ chín (Bin)", "CR1 (mm)", "CR2 (mm)", "Chiều cao H (mm)", "Thể tích (mL)"]
display(tbl1.round(2))

# ── BẢNG 2: Dữ liệu máy tính toán (CV) + Cột sai số tuyệt đối |Δ| ─────────────
print("\\n" + "=" * 76)
print("🤖 BẢNG 2: DỮ LIỆU THỊ GIÁC MÁY TÍNH TOÁN + SAI SỐ TUYỆT ĐỐI |Δ|")
print("=" * 76)
tbl2 = df_compare_sec7[[
    "fruit_id", "ripeness_bin",
    "cr1_mm_comp", "cr2_mm_comp", "height_mm_comp", "volume_ml_comp",
    "delta_cr1_mm", "delta_cr2_mm", "delta_h_mm", "delta_vol_ml"
]].copy()
tbl2.columns = [
    "Fruit ID", "Bin",
    "CR1 comp", "CR2 comp", "H comp", "Vol comp",
    "|ΔCR1|", "|ΔCR2|", "|ΔH|", "|ΔVol|"
]
display(tbl2.round(2))

# ── Bảng tổng hợp chỉ số sai số MAE & RMSE ────────────────────────────────────
print("\\n📈 TỔNG HỢP SAI SỐ TRUNG BÌNH (MAE & RMSE):")
print(f"  {'Thông số':18s} | {'MAE':>8s} | {'RMSE':>8s}")
print("  " + "-"*40)
for lbl, col in [
    ("CR1 (mm)", "delta_cr1_mm"),
    ("CR2 (mm)", "delta_cr2_mm"),
    ("Chiều cao H (mm)", "delta_h_mm"),
    ("Thể tích Vol (mL)", "delta_vol_ml")
]:
    mae = df_compare_sec7[col].mean()
    rmse = np.sqrt((df_compare_sec7[col]**2).mean())
    print(f"  {lbl:18s} | {mae:8.2f} | {rmse:8.2f}")"""

# ══════════════════════════════════════════════════════════════════════════════
# CELL 19 — 4 Scatter Plots (Sub 7.6)
# ══════════════════════════════════════════════════════════════════════════════
cell_19_code = """# ==============================================================================
# 7.6 — 4 BIỂU ĐỒ SO SÁNH TƯƠNG QUAN VẬT LÝ (Ox: Quả, Oy: Giá Trị)
# ==============================================================================

PLOT_PARAMS = [
    ("cr1_mm", "cr1_mm_comp", "CR1 — Chiều rộng lần 1 (mm)"),
    ("cr2_mm", "cr2_mm_comp", "CR2 — Chiều rộng lần 2, xoay 90° (mm)"),
    ("height_mm", "height_mm_comp", "Chiều cao — Qua 2 mặt đỉnh (mm)"),
    ("volume_ml", "volume_ml_comp", "Thể tích ước tính (mL)"),
]

fig, axes = plt.subplots(2, 2, figsize=(18, 12))
fig.patch.set_facecolor("#f8f9fa")

for ax, (gt_col, comp_col, title) in zip(axes.flatten(), PLOT_PARAMS):
    valid = df_compare_sec7[[gt_col, comp_col]].notna().all(axis=1)
    sub = df_compare_sec7[valid].reset_index(drop=True)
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

    ax.set_title(f"{title}\\nMAE = {mae:.2f} | RMSE = {rmse:.2f} | {r_str}",
                 fontsize=11, fontweight="bold", pad=8)
    ax.set_xlabel("Mã số quả (Fruit ID)", fontsize=10)
    ax.set_ylabel("Giá trị đo", fontsize=10)
    ax.legend(fontsize=8.5, loc="upper right")
    ax.grid(True, alpha=0.35, linestyle="--")
    ax.set_facecolor("#ffffff")
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True, nbins=14))

plt.suptitle(
    "📐 ĐỐI SÁNH KÍCH THƯỚC HÌNH THÁI HỌC: GROUND TRUTH vs. THỊ GIÁC MÁY TÍNH\\n"
    f"Dữ liệu quả chanh dây RP9 (N={len(df_compare_sec7)} quả) | "
    f"scale_CR={scale_cr_sec7:.5f} mm/px | scale_HT={scale_ht_sec7:.5f} mm/px",
    fontsize=13, fontweight="bold", y=1.02
)
plt.tight_layout()

plot_path_sec7 = SEC7_OUTPUT_DIR / "RP9_Section7_Morphology_Correlation.png"
plt.savefig(str(plot_path_sec7), dpi=200, bbox_inches="tight")
plt.show()
print(f"💾 Biểu đồ đã lưu tại: {plot_path_sec7}")"""

# ══════════════════════════════════════════════════════════════════════════════
# CELL 20 — Statistical Summary & LaTeX Export (Sub 7.7)
# ══════════════════════════════════════════════════════════════════════════════
cell_20_code = """# ==============================================================================
# 7.7 — BẢNG TỔNG HỢP THỐNG KÊ KHOA HỌC & XUẤT MÃ LATEX
# ==============================================================================

summary_rows = []
for lbl, gt_col, comp_col in [
    ("CR1 (mm)", "cr1_mm", "cr1_mm_comp"),
    ("CR2 (mm)", "cr2_mm", "cr2_mm_comp"),
    ("Height (mm)", "height_mm", "height_mm_comp"),
    ("Volume (mL)", "volume_ml", "volume_ml_comp"),
]:
    mask = df_compare_sec7[[gt_col, comp_col]].notna().all(axis=1)
    gv = df_compare_sec7.loc[mask, gt_col]
    cv_ = df_compare_sec7.loc[mask, comp_col]
    err = (gv - cv_).abs()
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

df_stats_sec7 = pd.DataFrame(summary_rows)
print("=" * 76)
print("🏆 BẢNG TỔNG HỢP KẾT QUẢ ĐỐI SÁNH THỐNG KÊ (SECTION 7)")
print("=" * 76)
display(df_stats_sec7)

# Lưu CSV
csv_path_sec7 = SEC7_OUTPUT_DIR / "RP9_Section7_Comparison.csv"
stats_path_sec7 = SEC7_OUTPUT_DIR / "RP9_Section7_Statistics.csv"
df_compare_sec7.to_csv(csv_path_sec7, index=False, encoding="utf-8-sig")
df_stats_sec7.to_csv(stats_path_sec7, index=False, encoding="utf-8-sig")

# Tạo bảng LaTeX
latex_lines = [
    "\\\\begin{table}[htbp]",
    "\\\\centering",
    f"\\\\caption{{Đối sánh thông số hình thái học quả chanh dây RP9 giữa đo thực tế (thước cặp) và thị giác máy tính, N={len(df_compare_sec7)} quả.}}",
    "\\\\label{tab:morphology_gt_correlation}",
    "\\\\begin{tabular}{lcccccc}",
    "\\\\hline",
    "\\\\textbf{Tham số} & \\\\textbf{GT (mm/mL)} & \\\\textbf{Computed} & \\\\textbf{MAE} & \\\\textbf{RMSE} & \\\\textbf{Pearson r} & \\\\textbf{p-value} \\\\\\\\",
    "\\\\hline"
]
for row in summary_rows:
    latex_lines.append(
        f"{row['Tham số']} & {row['GT Mean±Std']} & {row['Comp Mean±Std']} & {row['MAE']} & {row['RMSE']} & {row['Pearson r']} & {row['p-value']} \\\\\\\\"
    )
latex_lines.extend([
    "\\\\hline",
    "\\\\end{tabular}",
    "\\\\end{table}"
])
latex_sec7 = "\\n".join(latex_lines)

tex_path_sec7 = SEC7_OUTPUT_DIR / "RP9_Section7_Table_Overleaf.tex"
tex_path_sec7.write_text(latex_sec7, encoding="utf-8")

print(f"\\n💾 Dữ liệu so sánh chi tiết CSV : {csv_path_sec7}")
print(f"💾 Bảng thống kê tổng hợp CSV   : {stats_path_sec7}")
print(f"💾 Mã bảng LaTeX Overleaf        : {tex_path_sec7}")
print("\\n✅ Hoàn thành toàn bộ Section 7!")"""

# ── Assemble all cells ─────────────────────────────────────────────────────────
new_cells = [
    markdown_cell(cell_13_md),
    code_cell(cell_14_code),
    code_cell(cell_15_code),
    code_cell(cell_16_code),
    code_cell(cell_17_code),
    code_cell(cell_18_code),
    code_cell(cell_19_code),
    code_cell(cell_20_code),
]

# Clean any existing Section 7 cells if re-run
clean_cells = []
for c in nb['cells']:
    src_text = "".join(c.get('source', ''))
    if "SECTION 7:" in src_text or "sec7_" in src_text:
        continue
    clean_cells.append(c)

clean_cells.extend(new_cells)
nb['cells'] = clean_cells
print(f'Final cell count: {len(nb["cells"])} cells')

# ── Save notebook ──────────────────────────────────────────────────────────────
with open(NB_PATH, 'w', encoding='utf-8') as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print(f'Successfully updated: {NB_PATH}')
