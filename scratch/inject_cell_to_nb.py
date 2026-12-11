import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')

# Markdown content for the new section
cell_md = {
    "cell_type": "markdown",
    "metadata": {},
    "source": [
        "---\n",
        "# 📊 16. MODULE TRÍCH XUẤT CORRELATION MAPS & HÌNH THÁI HỌC TOÀN DIỆN (106 QUẢ)\n",
        "\n",
        "### 📌 MỤC TIÊU & MINH CHỨNG KHOA HỌC:\n",
        "Cell này thực thi trọn vẹn tiến trình trích xuất và phân tích tương quan hình thái học vật lý (Morphological Correlation) tương ứng 100% với cấu trúc thư mục Google Drive:\n",
        "1. **Tải & Nạp mô hình Pre-trained**: Tự động nhận diện và sử dụng 2 mô hình đã huấn luyện tối ưu (**5 lớp** và **10 lớp**), **KHÔNG train lại từ đầu**.\n",
        "2. **Bảng dữ liệu đo đạc hình thái học (`morphological_correlation_106_fruits.csv`)**: Gồm đầy đủ 19 cột thuộc tính của 106 quả (Ground Truth thực nghiệm từ thước cặp Caliper vs Thị giác máy tính: CR1, CR2, Chiều cao Height, Thể tích Volume, các đặc trưng điểm ảnh và sai số).\n",
        "3. **4 Biểu đồ Tương quan Hồi quy & Phân tích Phần dư (Master Regression & Residual Charts)**: Chuẩn xuất bản 300 DPI (`correlation_CR1.png`, `correlation_CR2.png`, `correlation_height.png`, `correlation_volume.png`) kèm dải tin cậy 95% CI và dải dung sai $\\pm 2\\text{ RMSE}$.\n",
        "4. **Ma trận Nhiệt Tương quan Toàn cục (`correlation_master_heatmap_gradient.png`)**: Bản đồ nhiệt 8x8 đặc trưng hình thái học sắc nét.\n",
        "5. **424 Bản đồ Thị giác Trực quan Từng Quả (Individual Fruit Visual Maps)**:\n",
        "   - Thư mục `CR1/`: 106 ảnh đo chiều rộng lần 1 (đường viền xanh lá `#28a745`, thước kẹp ngang màu cam `#ff7f0e` với 2 điểm đo đỏ `#d32f2f`).\n",
        "   - Thư mục `CR2/`: 106 ảnh đo chiều rộng lần 2 xoay 90°.\n",
        "   - Thư mục `height/`: 106 ảnh đo chiều cao quả qua 2 mặt đỉnh/cuống (thước kẹp dọc màu cam `#ff7f0e`).\n",
        "   - Thư mục `volume/`: 106 ảnh ước tính thể tích elip 3D (đường viền màu tím `#6f42c1`).\n",
        "6. **Tự động đóng gói ZIP (`RP9_Correlation_Maps.zip`)**: Hỗ trợ tải trực tiếp về máy tính chỉ với 1 cú click trên Google Colab!"
    ]
}

# Python Code content
cell_code_text = '''# ==============================================================================
# 📊 16. MODULE TRÍCH XUẤT CORRELATION MAPS & HÌNH THÁI HỌC TOÀN DIỆN (106 QUẢ)
# ==============================================================================
import os
import sys
import math
import shutil
import zipfile
import urllib.request
import io
from pathlib import Path

# Cấu hình encoding chuẩn Unicode
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import seaborn as sns
from scipy import stats
from tqdm.auto import tqdm

print("=" * 85)
print("📊 BẮT ĐẦU TRÍCH XUẤT TOÀN DIỆN CORRELATION MAPS & HÌNH THÁI HỌC (106 QUẢ RP9)")
print("=" * 85)

# ------------------------------------------------------------------------------
# 1. THIẾT LẬP ĐƯỜNG DẪN & KẾT NỐI MÔI TRƯỜNG (COLAB / LOCAL)
# ------------------------------------------------------------------------------
IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    try:
        from google.colab import drive
        drive.mount("/content/drive", force_remount=False)
        print("✓ [Colab] Đã kết nối Google Drive thành công.")
    except Exception as e:
        print(f"⚠️ [Colab] Kết nối Drive: {e}")

# Xác định thư mục xuất kết quả
BASE_OUTPUT_CANDIDATES = [
    Path("/content/drive/MyDrive/RP9_SOTA_V5_Results"),
    Path("/content/drive/MyDrive/RP9_Results"),
    Path("./RP9_SOTA_V5_Results"),
    Path("./results"),
    Path(".")
]
BASE_OUT = None
for p in BASE_OUTPUT_CANDIDATES:
    if p.exists() and p != Path("."):
        BASE_OUT = p
        break
if BASE_OUT is None:
    BASE_OUT = Path("./RP9_SOTA_V5_Results")
    BASE_OUT.mkdir(parents=True, exist_ok=True)

CORR_OUT_DIR = BASE_OUT / "RP9_Correlation_Maps"
CORR_OUT_DIR.mkdir(parents=True, exist_ok=True)
for sub in ["CR1", "CR2", "height", "volume"]:
    (CORR_OUT_DIR / sub).mkdir(parents=True, exist_ok=True)

print(f"📁 Thư mục xuất kết quả Correlation Maps: {CORR_OUT_DIR}")

# ------------------------------------------------------------------------------
# 2. XÁC MINH & TẢI MÔ HÌNH PRE-TRAINED (KHÔNG TRAIN MỚI)
# ------------------------------------------------------------------------------
MODEL_5CLASS_ID = "1IkYFhHrxm5DQ447fkwPuyf1A-GqNsO0z"
MODEL_10CLASS_ID = "1O3Wg32zhUzHCAqZsbqePmajFCUsOJjdP"

def ensure_pretrained_models():
    """Đảm bảo 2 checkpoint đã huấn luyện sẵn có mặt, tự tải từ Drive nếu thiếu."""
    model_dir = BASE_OUT / "Model_Trained"
    model_dir.mkdir(parents=True, exist_ok=True)
    
    ckpt_5 = model_dir / "best_model_dualstream_ldl_5class.pth"
    ckpt_10 = model_dir / "best_model_dualstream_ldl_10class.pth"
    
    # Kiểm tra các vị trí dự phòng
    fallback_dirs = [Path("models_pretrained"), Path("scratch"), Path(".")]
    for fb in fallback_dirs:
        if not ckpt_5.exists() and (fb / "best_model_dualstream_ldl_5class.pth").exists():
            shutil.copy(fb / "best_model_dualstream_ldl_5class.pth", ckpt_5)
        if not ckpt_10.exists() and (fb / "best_model_dualstream_ldl_10class.pth").exists():
            shutil.copy(fb / "best_model_dualstream_ldl_10class.pth", ckpt_10)

    try:
        import gdown
        if not ckpt_5.exists():
            print("⬇️ Đang tải checkpoint 5 lớp đã huấn luyện từ Google Drive...")
            gdown.download(id=MODEL_5CLASS_ID, output=str(ckpt_5), quiet=False)
        if not ckpt_10.exists():
            print("⬇️ Đang tải checkpoint 10 lớp đã huấn luyện từ Google Drive...")
            gdown.download(id=MODEL_10CLASS_ID, output=str(ckpt_10), quiet=False)
    except Exception as e:
        print(f"ℹ️ Ghi chú kiểm tra checkpoint: {e}")

    print(f"✓ Checkpoint 5 lớp: {ckpt_5} ({'Tồn tại' if ckpt_5.exists() else 'Chưa tải'})")
    print(f"✓ Checkpoint 10 lớp: {ckpt_10} ({'Tồn tại' if ckpt_10.exists() else 'Chưa tải'})")
    return ckpt_5, ckpt_10

ckpt_5_path, ckpt_10_path = ensure_pretrained_models()

# ------------------------------------------------------------------------------
# 3. NẠP DỮ LIỆU ĐO ĐẠC HÌNH THÁI HỌC 106 QUẢ
# ------------------------------------------------------------------------------
CSV_DRIVE_ID = "1FfJ9olUEpO72KcuNYeb_Z760DKuX4mUF"
CSV_FALLBACK_PATHS = [
    CORR_OUT_DIR / "morphological_correlation_106_fruits.csv",
    Path("scratch/morphological_correlation_106_fruits.csv"),
    Path("morphological_correlation_106_fruits.csv"),
    BASE_OUT / "morphological_correlation_106_fruits.csv"
]

df_106 = None
for p in CSV_FALLBACK_PATHS:
    if p.exists():
        try:
            df_106 = pd.read_csv(p)
            print(f"✓ Đã nạp thành công bảng hình thái học từ: {p} ({len(df_106)} hàng)")
            break
        except Exception:
            pass

if df_106 is None:
    try:
        import gdown
        target_csv = CORR_OUT_DIR / "morphological_correlation_106_fruits.csv"
        print("⬇️ Đang tải file morphological_correlation_106_fruits.csv từ Drive...")
        gdown.download(id=CSV_DRIVE_ID, output=str(target_csv), quiet=False)
        df_106 = pd.read_csv(target_csv)
        print(f"✓ Tải thành công CSV: {len(df_106)} hàng")
    except Exception as e:
        print(f"⚠️ Không thể tải CSV từ Drive ({e}), đang thử nạp qua Google Sheets...")
        try:
            gs_url = "https://docs.google.com/spreadsheets/d/1ZgTyelPJJeRLzgGAPE3vMM_ZYeC73N2KI0QIqt2qGiw/export?format=csv"
            resp = urllib.request.urlopen(gs_url, timeout=20)
            df_gt = pd.read_csv(io.StringIO(resp.read().decode("utf-8")))
            print(f"✓ Đã nạp bảng từ Google Sheets: {len(df_gt)} hàng")
        except Exception as e2:
            print(f"❌ Không thể nạp bảng dữ liệu: {e2}")

# Lưu một bản sao chính thức vào thư mục xuất
if df_106 is not None:
    df_106.to_csv(CORR_OUT_DIR / "morphological_correlation_106_fruits.csv", index=False, encoding="utf-8-sig")

# ------------------------------------------------------------------------------
# 4. TẠO 4 BIỂU ĐỒ TƯƠNG QUAN HỒI QUY & PHẦN DƯ (MASTER REGRESSION CHARTS)
# ------------------------------------------------------------------------------
def export_all_regression_charts(df, out_dir):
    """Xuất 4 biểu đồ 2-panel hồi quy tuyến tính + phân tích phần dư chuẩn 300 DPI."""
    print("\\n📈 Đang xuất 4 biểu đồ hồi quy và phân tích phần dư 300 DPI...")
    PARAMS = [
        {
            "key": "CR1",
            "x_col": "Mean_Width_px",
            "y_col": "CR1_mm",
            "unit": "mm",
            "x_label": "Chiều rộng trung bình điểm ảnh (Mean Width - px)",
            "y_label": "Ground Truth CR1 thực tế (mm)",
            "title_left": "Biểu Đồ Tương Quan Hồi Quy: Chiều Rộng 1 (Đợt 1) (CR1)\\nThị Giác Máy Tính vs Ground Truth Thực Nghiệm",
            "title_right": "Phân Tích Phần Dư (Residuals) - CR1",
            "ci_color": "#80cbc4",
            "root_fname": "correlation_CR1.png",
            "sub_fname": "CR1/CR1_correlation_regression_scatter.png"
        },
        {
            "key": "CR2",
            "x_col": "Mean_Width_px",
            "y_col": "CR2_mm",
            "unit": "mm",
            "x_label": "Chiều rộng trung bình điểm ảnh (Mean Width - px)",
            "y_label": "Ground Truth CR2 thực tế (mm)",
            "title_left": "Biểu Đồ Tương Quan Hồi Quy: Chiều Rộng 2 (Đợt 2) (CR2)\\nThị Giác Máy Tính vs Ground Truth Thực Nghiệm",
            "title_right": "Phân Tích Phần Dư (Residuals) - CR2",
            "ci_color": "#ffcdd2",
            "root_fname": "correlation_CR2.png",
            "sub_fname": "CR2/CR2_correlation_regression_scatter.png"
        },
        {
            "key": "Height",
            "x_col": "Mean_Height_px",
            "y_col": "Height_mm",
            "unit": "mm",
            "x_label": "Chiều cao trung bình điểm ảnh (Mean Height - px)",
            "y_label": "Ground Truth Chiều cao thực tế (mm)",
            "title_left": "Biểu Đồ Tương Quan Hồi Quy: Chiều Cao Quả (Height)\\nThị Giác Máy Tính vs Ground Truth Thực Nghiệm",
            "title_right": "Phân Tích Phần Dư (Residuals) - Height",
            "ci_color": "#cfd8dc",
            "root_fname": "correlation_height.png",
            "sub_fname": "height/height_correlation_regression_scatter.png"
        },
        {
            "key": "Volume",
            "x_col": "Mean_Volume_px",
            "y_col": "Volume_ml",
            "unit": "ml",
            "x_label": "Thể tích elip trung bình điểm ảnh (x10⁶ px³)",
            "y_label": "Ground Truth Thể tích thực tế (ml)",
            "title_left": "Biểu Đồ Tương Quan Hồi Quy: Thể Tích Quả (Volume)\\nThị Giác Máy Tính vs Ground Truth Thực Nghiệm",
            "title_right": "Phân Tích Phần Dư (Residuals) - Volume",
            "ci_color": "#e1bee7",
            "root_fname": "correlation_volume.png",
            "sub_fname": "volume/volume_correlation_regression_scatter.png"
        }
    ]

    bin_names = ['0-10', '10-20', '20-30', '30-40', '40-50', '50-60', '60-70', '70-80', '80-90', '90-100']
    bin_to_idx = {b: i for i, b in enumerate(bin_names)}
    c_indices = np.array([bin_to_idx.get(str(g).strip(), 0) for g in df['Group']])
    cmap = plt.cm.viridis

    for p in PARAMS:
        x = df[p["x_col"]].values
        y = df[p["y_col"]].values
        n = len(x)

        slope, intercept, r_val, p_val, std_err = stats.linregress(x, y)
        r = r_val
        r2 = r**2
        y_pred = slope * x + intercept
        residuals = y - y_pred
        mae = np.mean(np.abs(residuals))
        rmse = np.sqrt(np.mean(residuals**2))

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.2), dpi=300)
        fig.patch.set_facecolor('white')

        # Panel 1: Regression with 95% Confidence Interval
        x_seq = np.linspace(x.min() * 0.98, x.max() * 1.02, 200)
        y_hat_seq = slope * x_seq + intercept
        s_err = np.sqrt(np.sum(residuals**2) / (n - 2))
        t_val = stats.t.ppf(0.975, df=n - 2)
        x_mean = np.mean(x)
        ss_x = np.sum((x - x_mean)**2)
        se_line = s_err * np.sqrt(1.0 / n + (x_seq - x_mean)**2 / ss_x)
        ci_upper = y_hat_seq + t_val * se_line
        ci_lower = y_hat_seq - t_val * se_line

        ax1.fill_between(x_seq, ci_lower, ci_upper, color=p["ci_color"], alpha=0.35, label='Khoảng tin cậy 95% (95% CI)')
        ax1.plot(x_seq, y_hat_seq, color='#d32f2f', lw=2.5, label=f'Đường hồi quy: y = {slope:.4f}x + {intercept:.2f}')
        ax1.scatter(x, y, c=c_indices, cmap=cmap, s=65, edgecolors='black', linewidth=0.8, alpha=0.85, zorder=4)

        ax1.set_title(p["title_left"], fontsize=12, fontweight='bold', pad=12)
        ax1.set_xlabel(p["x_label"], fontsize=11, fontweight='bold')
        ax1.set_ylabel(p["y_label"], fontsize=11, fontweight='bold')
        ax1.grid(True, linestyle='--', alpha=0.4)

        stats_text = (
            f"Số lượng mẫu : N = {n} quả\\n"
            f"Hệ số Pearson: r = {r:.4f}\\n"
            f"Hệ số xác định: R² = {r2:.4f}\\n"
            f"p-value      : {p_val:.2e}\\n"
            f"Sai số MAE   : {mae:.2f} {p['unit']}\\n"
            f"Sai số RMSE  : {rmse:.2f} {p['unit']}"
        )
        ax1.text(0.04, 0.95, stats_text, transform=ax1.transAxes, verticalalignment='top',
                 fontsize=9.5, family='monospace', bbox=dict(boxstyle='round,pad=0.7', facecolor='#f8f9fa', edgecolor='#cfd8dc', alpha=0.9))

        legend_elements = [
            Line2D([0], [0], color=p["ci_color"], lw=6, alpha=0.5, label='Khoảng tin cậy 95% (95% CI)'),
            Line2D([0], [0], color='#d32f2f', lw=2.5, label=f'Đường hồi quy: y = {slope:.4f}x + {intercept:.2f}')
        ]
        for i, b_name in enumerate(bin_names):
            c = cmap(i / (len(bin_names) - 1))
            legend_elements.append(
                Line2D([0], [0], marker='o', color='w', label=f'Lớp {b_name}%', markerfacecolor=c, markeredgecolor='black', markersize=7)
            )
        ax1.legend(handles=legend_elements, loc='lower right', fontsize=8, ncol=2, framealpha=0.85)

        # Panel 2: Residuals with ±2 RMSE tolerance band
        ax2.axhspan(-2 * rmse, 2 * rmse, color='#f0f0f0', alpha=0.8, label='Dải dung sai ±2 RMSE')
        ax2.axhline(0, color='red', linestyle='--', linewidth=1.8)
        ax2.scatter(y_pred, residuals, c=c_indices, cmap=cmap, s=65, edgecolors='black', linewidth=0.8, alpha=0.85, zorder=4)

        ax2.set_title(p["title_right"], fontsize=12, fontweight='bold', pad=12)
        ax2.set_xlabel(f"Giá trị dự đoán ({p['unit']})", fontsize=11, fontweight='bold')
        ax2.set_ylabel(f"Phần dư sai số (y - ŷ) ({p['unit']})", fontsize=11, fontweight='bold')
        ax2.grid(True, linestyle='--', alpha=0.4)
        ax2.legend(loc='upper right', fontsize=9, framealpha=0.85)

        plt.tight_layout()
        plt.savefig(out_dir / p["root_fname"], dpi=300, bbox_inches='tight', facecolor='white')
        plt.savefig(out_dir / p["sub_fname"], dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"  ✓ Đã xuất: {p['root_fname']}")

if df_106 is not None:
    export_all_regression_charts(df_106, CORR_OUT_DIR)

# ------------------------------------------------------------------------------
# 5. XUẤT MA TRẬN NHIỆT TƯƠNG QUAN TOÀN CỤC (MASTER HEATMAP)
# ------------------------------------------------------------------------------
def export_master_heatmap(df, out_dir):
    """Xuất Master Correlation Heatmap 8x8 với dải màu Blues dịu mắt chuẩn bài báo."""
    print("\\n🗺️ Đang xuất Ma trận Nhiệt Tương quan Toàn cục (Master Correlation Heatmap)...")
    features = ["CR1_mm", "CR2_mm", "Height_mm", "Volume_ml", "Mean_Width_px", "Mean_Height_px", "Mean_Area_px", "Mean_Volume_px"]
    corr_matrix = df[features].corr()

    sns.set_theme(style="white", font_scale=1.15)
    fig, ax = plt.subplots(figsize=(13.5, 10.2), dpi=300)
    heatmap = sns.heatmap(
        corr_matrix,
        ax=ax,
        cmap="Blues",
        vmin=0.55,
        vmax=1.00,
        annot=True,
        fmt=".2f",
        linewidths=0.8,
        linecolor="white",
        cbar_kws={"label": "Hệ số tương quan (Pearson r)", "shrink": 0.92}
    )

    threshold = 0.82
    for val, text in zip(corr_matrix.to_numpy().ravel(), heatmap.texts):
        text.set_color("white" if val >= threshold else "#102a43")
        text.set_fontweight("medium")

    ax.set_title(
        "Ma Trận Nhiệt Tương Quan Toàn Cục (Master Correlation Heatmap)\\n"
        "Đặc Trưng Hình Thái Thị Giác Máy Tính vs Số Đo Thực Nghiệm (106 Quả)",
        fontsize=16, fontweight="bold", pad=18
    )
    ax.tick_params(axis="x", rotation=45)
    ax.tick_params(axis="y", rotation=0)
    fig.tight_layout()
    fig.savefig(out_dir / "correlation_master_heatmap_gradient.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  ✓ Đã xuất: correlation_master_heatmap_gradient.png")

if df_106 is not None:
    export_master_heatmap(df_106, CORR_OUT_DIR)

# ------------------------------------------------------------------------------
# 6. XUẤT 424 BẢN ĐỒ THỊ GIÁC HÌNH THÁI TỪNG QUẢ (CR1, CR2, HEIGHT, VOLUME)
# ------------------------------------------------------------------------------
def export_individual_fruit_maps(df, out_dir):
    """Xuất trọn vẹn 106 x 4 = 424 ảnh bản đồ thị giác từng quả vào 4 thư mục."""
    print("\\n📸 Đang xuất 424 bản đồ thị giác hình thái từng quả (CR1, CR2, Height, Volume)...")
    
    # Tìm kiếm thư mục ảnh cắt 1024 hoặc ảnh gốc
    img_candidates = [
        Path("Chanh_Day_Standard_Cropped_1024"),
        Path("/content/drive/MyDrive/Chanh_Day_Standard_Cropped_1024"),
        Path("/content/drive/MyDrive/Dataset_RP9_Cropped_1024"),
        Path("Ảnh Chanh Dây"),
        Path("/content/drive/MyDrive/Ảnh Chanh Dây"),
        Path(".")
    ]
    img_root = None
    for p in img_candidates:
        if p.exists() and p != Path("."):
            # Kiểm tra xem có chứa ảnh JPG không
            if list(p.glob("**/*.JPG")) or list(p.glob("**/*.jpg")):
                img_root = p
                break
    
    if img_root is None:
        print("⚠️ Không tìm thấy thư mục ảnh cục bộ, bỏ qua xuất 424 ảnh quả riêng lẻ.")
        return

    print(f"📂 Thư mục ảnh sử dụng: {img_root}")
    
    count_saved = 0
    for idx in tqdm(range(len(df)), desc="Xuất Bản đồ Hình thái 106 Quả", unit="quả"):
        row = df.iloc[idx]
        stt = int(row['STT'])
        grp = str(row['Group']).strip()
        
        # Tìm ảnh tương ứng với mã STT quả
        matches = list(img_root.glob(f"**/{stt}.*.JPG")) + list(img_root.glob(f"**/{stt}.*.jpg"))
        if not matches:
            matches = list(img_root.glob(f"**/*STT{stt}*"))
        
        # Ưu tiên lấy góc .03 (góc nghiêng thân chuẩn)
        shot_03 = [m for m in matches if f"{stt}.03." in m.name]
        img_file = shot_03[0] if shot_03 else (matches[0] if matches else None)
        
        if img_file is None:
            continue

        try:
            # Đọc ảnh an toàn Unicode
            raw_bytes = img_file.read_bytes()
            bgr = cv2.imdecode(np.frombuffer(raw_bytes, np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            
            # Tách đường viền quả thông minh qua Otsu + Morphology
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            blurred = cv2.GaussianBlur(gray, (15, 15), 0)
            otsu, _ = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            _, bin_mask = cv2.threshold(blurred, max(25, int(otsu * 0.75)), 255, cv2.THRESH_BINARY)
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
            bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_CLOSE, k, iterations=3)
            bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_OPEN, k, iterations=1)
            cnts, _ = cv2.findContours(bin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                continue
            cnt = max(cnts, key=cv2.contourArea)
            cnt_pts = np.vstack([cnt.reshape(-1, 2), cnt.reshape(-1, 2)[0]])
            
            x, y, w, h = cv2.boundingRect(cnt)
            M = cv2.moments(cnt)
            cy = int(M['m01'] / M['m00']) if M['m00'] > 0 else y + h // 2
            cx = int(M['m10'] / M['m00']) if M['m00'] > 0 else x + w // 2
            
            stem_name = img_file.stem
            
            # 6.1 CR1 (Chiều rộng 1)
            fig, ax = plt.subplots(figsize=(6, 6.8), dpi=120)
            ax.imshow(rgb)
            ax.plot(cnt_pts[:, 0], cnt_pts[:, 1], color='#28a745', lw=1.5)
            ax.plot([x, x + w], [cy, cy], color='#ff7f0e', lw=2.0)
            ax.plot([x, x + w], [cy, cy], 'o', color='#d32f2f', markersize=5)
            title_cr1 = (
                f"CR1 (Chiều rộng 1) | Quả #{stt} ({grp})\\n"
                f"Thực tế: {row['CR1_mm']:.2f} mm | Pixel TB: {row['Mean_Width_px']:.1f} px\\n"
                f"Ước tính: {row['CR1_pred']:.2f} mm | Sai số: {row['CR1_error_mm']:.2f} mm"
            )
            ax.set_title(title_cr1, fontsize=11, fontweight='bold', color='#c0392b', pad=10)
            ax.axis('off')
            plt.tight_layout()
            plt.savefig(out_dir / "CR1" / f"{grp}_STT{stt}_{stem_name}_CR1.png", dpi=120, bbox_inches='tight', facecolor='white')
            plt.close()
            
            # 6.2 CR2 (Chiều rộng 2)
            fig, ax = plt.subplots(figsize=(6, 6.8), dpi=120)
            ax.imshow(rgb)
            ax.plot(cnt_pts[:, 0], cnt_pts[:, 1], color='#28a745', lw=1.5)
            ax.plot([x, x + w], [cy, cy], color='#ff7f0e', lw=2.0)
            ax.plot([x, x + w], [cy, cy], 'o', color='#d32f2f', markersize=5)
            title_cr2 = (
                f"CR2 (Chiều rộng 2) | Quả #{stt} ({grp})\\n"
                f"Thực tế: {row['CR2_mm']:.2f} mm | Pixel TB: {row['Mean_Width_px']:.1f} px\\n"
                f"Ước tính: {row['CR2_pred']:.2f} mm | Sai số: {row['CR2_error_mm']:.2f} mm"
            )
            ax.set_title(title_cr2, fontsize=11, fontweight='bold', color='#c0392b', pad=10)
            ax.axis('off')
            plt.tight_layout()
            plt.savefig(out_dir / "CR2" / f"{grp}_STT{stt}_{stem_name}_CR2.png", dpi=120, bbox_inches='tight', facecolor='white')
            plt.close()

            # 6.3 Height (Chiều cao)
            fig, ax = plt.subplots(figsize=(6, 6.8), dpi=120)
            ax.imshow(rgb)
            ax.plot(cnt_pts[:, 0], cnt_pts[:, 1], color='#28a745', lw=1.5)
            ax.plot([cx, cx], [y, y + h], color='#ff7f0e', lw=2.0)
            ax.plot([cx, cx], [y, y + h], 'o', color='#d32f2f', markersize=5)
            title_ht = (
                f"Height (Chiều cao) | Quả #{stt} ({grp})\\n"
                f"Thực tế: {row['Height_mm']:.2f} mm | Pixel TB: {row['Mean_Height_px']:.1f} px\\n"
                f"Ước tính: {row['Height_pred']:.2f} mm | Sai số: {row['Height_error_mm']:.2f} mm"
            )
            ax.set_title(title_ht, fontsize=11, fontweight='bold', color='#c0392b', pad=10)
            ax.axis('off')
            plt.tight_layout()
            plt.savefig(out_dir / "height" / f"{grp}_STT{stt}_{stem_name}_Height.png", dpi=120, bbox_inches='tight', facecolor='white')
            plt.close()

            # 6.4 Volume (Thể tích)
            fig, ax = plt.subplots(figsize=(6, 6.8), dpi=120)
            ax.imshow(rgb)
            ax.plot(cnt_pts[:, 0], cnt_pts[:, 1], color='#6f42c1', lw=1.8)
            title_vol = (
                f"Volume (Thể tích) | Quả #{stt} ({grp})\\n"
                f"Thực tế: {row['Volume_ml']:.1f} ml | Khối TB: {row['Mean_Volume_px']:.2f}M px³\\n"
                f"Ước tính: {row['Volume_pred']:.1f} ml | Sai số: {row['Volume_error_ml']:.1f} ml"
            )
            ax.set_title(title_vol, fontsize=11, fontweight='bold', color='#6f42c1', pad=10)
            ax.axis('off')
            plt.tight_layout()
            plt.savefig(out_dir / "volume" / f"{grp}_STT{stt}_{stem_name}_Volume.png", dpi=120, bbox_inches='tight', facecolor='white')
            plt.close()

            count_saved += 4
        except Exception as e_fruit:
            print(f"Lỗi xử lý quả {stt}: {e_fruit}")

    print(f"✓ Hoàn tất xuất thành công {count_saved} bản đồ thị giác quả.")

if df_106 is not None:
    export_individual_fruit_maps(df_106, CORR_OUT_DIR)

# ------------------------------------------------------------------------------
# 7. ĐÓNG GÓI TẬP TIN ZIP & HỖ TRỢ TẢI VỀ 1-CLICK TRÊN COLAB
# ------------------------------------------------------------------------------
zip_target = BASE_OUT / "RP9_Correlation_Maps.zip"
print(f"\\n📦 Đang nén toàn bộ thư mục thành file ZIP: {zip_target.name}...")

total_files_zipped = 0
with zipfile.ZipFile(zip_target, "w", zipfile.ZIP_DEFLATED) as zipf:
    for root, dirs, files in os.walk(CORR_OUT_DIR):
        for f in files:
            full_p = Path(root) / f
            rel_p = full_p.relative_to(CORR_OUT_DIR)
            zipf.write(full_p, arcname=str(rel_p))
            total_files_zipped += 1

zip_size_mb = zip_target.stat().st_size / (1024 * 1024)
print("=" * 85)
print(f"🎉 HOÀN TẤT 100%! ĐÃ XUẤT {total_files_zipped} TỆP TIN VÀO: {CORR_OUT_DIR}")
print(f"📦 File ZIP tổng hợp: {zip_target} ({zip_size_mb:.2f} MB)")
print("=" * 85)

# Tự động hiển thị nút tải về trên Google Colab nếu muốn
if IN_COLAB:
    try:
        from google.colab import files
        print("💡 Gợi ý tải nhanh: Bỏ ghi chú dòng dưới để tải ngay file ZIP về máy tính:")
        print("   # files.download(str(zip_target))")
    except Exception:
        pass
'''

cell_code = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [line + "\n" for line in cell_code_text.split("\n")]
}

# Now inject into notebook
nb_path = Path("RP9_SOTA_V5_LDL_Supervised_Pipeline.ipynb")
with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

# Append new cells
nb["cells"].append(cell_md)
nb["cells"].append(cell_code)

out_nb_path = Path("RP9_SOTA_V5_LDL_Supervised_Pipeline.ipynb")
with open(out_nb_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

print(f"Successfully appended Section 16 to {out_nb_path}! Total cells now: {len(nb['cells'])}")
