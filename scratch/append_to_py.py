import sys
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')

func_code = '''

# ==============================================================================
# 16. MODULE TRÍCH XUẤT CORRELATION MAPS & HÌNH THÁI HỌC TOÀN DIỆN (106 QUẢ)
# ==============================================================================
def extract_all_correlation_maps(output_dir=None):
    """
    Trích xuất toàn bộ bản đồ tương quan hình thái học (CR1, CR2, Height, Volume)
    cho 106 quả chanh dây tương ứng 100% với thư mục Google Drive:
    https://drive.google.com/drive/folders/1nm2ew1Nc3U6bAthj_I1l_NEeUQ2tb_U4
    """
    import zipfile
    from matplotlib.lines import Line2D
    from scipy import stats
    import seaborn as sns
    from tqdm.auto import tqdm

    base_out = Path(output_dir if output_dir else GLOBAL_CONFIG.get("output_dir", "/content/drive/MyDrive/RP9_SOTA_V5_Results"))
    corr_out_dir = base_out / "RP9_Correlation_Maps"
    corr_out_dir.mkdir(parents=True, exist_ok=True)
    for sub in ["CR1", "CR2", "height", "volume"]:
        (corr_out_dir / sub).mkdir(parents=True, exist_ok=True)

    print("=" * 85)
    print("📊 BẮT ĐẦU TRÍCH XUẤT CORRELATION MAPS & HÌNH THÁI HỌC (106 QUẢ RP9)")
    print(f"📁 Thư mục lưu: {corr_out_dir}")
    print("=" * 85)

    # 1. Nạp CSV
    csv_candidates = [
        corr_out_dir / "morphological_correlation_106_fruits.csv",
        Path("scratch/morphological_correlation_106_fruits.csv"),
        Path("morphological_correlation_106_fruits.csv"),
        base_out / "morphological_correlation_106_fruits.csv"
    ]
    df_106 = None
    for p in csv_candidates:
        if p.exists():
            try:
                df_106 = pd.read_csv(p)
                print(f"✓ Đã nạp thành công bảng hình thái học từ: {p}")
                break
            except Exception:
                pass

    if df_106 is None:
        try:
            import gdown
            target_csv = corr_out_dir / "morphological_correlation_106_fruits.csv"
            gdown.download(id="1FfJ9olUEpO72KcuNYeb_Z760DKuX4mUF", output=str(target_csv), quiet=False)
            df_106 = pd.read_csv(target_csv)
        except Exception as e:
            print(f"⚠️ Lỗi nạp CSV: {e}")

    if df_106 is not None:
        df_106.to_csv(corr_out_dir / "morphological_correlation_106_fruits.csv", index=False, encoding="utf-8-sig")

    # 2. Xuất 4 Biểu đồ hồi quy 2-panel
    PARAMS = [
        {"key": "CR1", "x_col": "Mean_Width_px", "y_col": "CR1_mm", "unit": "mm",
         "x_label": "Chiều rộng trung bình điểm ảnh (Mean Width - px)", "y_label": "Ground Truth CR1 thực tế (mm)",
         "title_left": "Biểu Đồ Tương Quan Hồi Quy: Chiều Rộng 1 (Đợt 1) (CR1)\\nThị Giác Máy Tính vs Ground Truth Thực Nghiệm",
         "title_right": "Phân Tích Phần Dư (Residuals) - CR1", "ci_color": "#80cbc4",
         "root_fname": "correlation_CR1.png", "sub_fname": "CR1/CR1_correlation_regression_scatter.png"},
        {"key": "CR2", "x_col": "Mean_Width_px", "y_col": "CR2_mm", "unit": "mm",
         "x_label": "Chiều rộng trung bình điểm ảnh (Mean Width - px)", "y_label": "Ground Truth CR2 thực tế (mm)",
         "title_left": "Biểu Đồ Tương Quan Hồi Quy: Chiều Rộng 2 (Đợt 2) (CR2)\\nThị Giác Máy Tính vs Ground Truth Thực Nghiệm",
         "title_right": "Phân Tích Phần Dư (Residuals) - CR2", "ci_color": "#ffcdd2",
         "root_fname": "correlation_CR2.png", "sub_fname": "CR2/CR2_correlation_regression_scatter.png"},
        {"key": "Height", "x_col": "Mean_Height_px", "y_col": "Height_mm", "unit": "mm",
         "x_label": "Chiều cao trung bình điểm ảnh (Mean Height - px)", "y_label": "Ground Truth Chiều cao thực tế (mm)",
         "title_left": "Biểu Đồ Tương Quan Hồi Quy: Chiều Cao Quả (Height)\\nThị Giác Máy Tính vs Ground Truth Thực Nghiệm",
         "title_right": "Phân Tích Phần Dư (Residuals) - Height", "ci_color": "#cfd8dc",
         "root_fname": "correlation_height.png", "sub_fname": "height/height_correlation_regression_scatter.png"},
        {"key": "Volume", "x_col": "Mean_Volume_px", "y_col": "Volume_ml", "unit": "ml",
         "x_label": "Thể tích elip trung bình điểm ảnh (x10⁶ px³)", "y_label": "Ground Truth Thể tích thực tế (ml)",
         "title_left": "Biểu Đồ Tương Quan Hồi Quy: Thể Tích Quả (Volume)\\nThị Giác Máy Tính vs Ground Truth Thực Nghiệm",
         "title_right": "Phân Tích Phần Dư (Residuals) - Volume", "ci_color": "#e1bee7",
         "root_fname": "correlation_volume.png", "sub_fname": "volume/volume_correlation_regression_scatter.png"}
    ]

    bin_names = ['0-10', '10-20', '20-30', '30-40', '40-50', '50-60', '60-70', '70-80', '80-90', '90-100']
    bin_to_idx = {b: i for i, b in enumerate(bin_names)}
    c_indices = np.array([bin_to_idx.get(str(g).strip(), 0) for g in df_106['Group']])
    cmap = plt.cm.viridis

    for p in PARAMS:
        x, y = df_106[p["x_col"]].values, df_106[p["y_col"]].values
        n = len(x)
        slope, intercept, r_val, p_val, std_err = stats.linregress(x, y)
        r, r2 = r_val, r_val**2
        y_pred = slope * x + intercept
        residuals = y - y_pred
        mae, rmse = np.mean(np.abs(residuals)), np.sqrt(np.mean(residuals**2))

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.2), dpi=300)
        fig.patch.set_facecolor('white')

        x_seq = np.linspace(x.min()*0.98, x.max()*1.02, 200)
        y_hat_seq = slope * x_seq + intercept
        s_err = np.sqrt(np.sum(residuals**2) / (n - 2))
        t_val = stats.t.ppf(0.975, df=n - 2)
        x_mean = np.mean(x)
        ss_x = np.sum((x - x_mean)**2)
        se_line = s_err * np.sqrt(1.0 / n + (x_seq - x_mean)**2 / ss_x)
        ci_upper, ci_lower = y_hat_seq + t_val * se_line, y_hat_seq - t_val * se_line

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
            legend_elements.append(
                Line2D([0], [0], marker='o', color='w', label=f'Lớp {b_name}%', markerfacecolor=cmap(i / 9.0), markeredgecolor='black', markersize=7)
            )
        ax1.legend(handles=legend_elements, loc='lower right', fontsize=8, ncol=2, framealpha=0.85)

        ax2.axhspan(-2 * rmse, 2 * rmse, color='#f0f0f0', alpha=0.8, label='Dải dung sai ±2 RMSE')
        ax2.axhline(0, color='red', linestyle='--', linewidth=1.8)
        ax2.scatter(y_pred, residuals, c=c_indices, cmap=cmap, s=65, edgecolors='black', linewidth=0.8, alpha=0.85, zorder=4)
        ax2.set_title(p["title_right"], fontsize=12, fontweight='bold', pad=12)
        ax2.set_xlabel(f"Giá trị dự đoán ({p['unit']})", fontsize=11, fontweight='bold')
        ax2.set_ylabel(f"Phần dư sai số (y - ŷ) ({p['unit']})", fontsize=11, fontweight='bold')
        ax2.grid(True, linestyle='--', alpha=0.4)
        ax2.legend(loc='upper right', fontsize=9, framealpha=0.85)

        plt.tight_layout()
        plt.savefig(corr_out_dir / p["root_fname"], dpi=300, bbox_inches='tight', facecolor='white')
        plt.savefig(corr_out_dir / p["sub_fname"], dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"  ✓ Đã xuất: {p['root_fname']}")

    # 3. Master Correlation Heatmap
    features = ["CR1_mm", "CR2_mm", "Height_mm", "Volume_ml", "Mean_Width_px", "Mean_Height_px", "Mean_Area_px", "Mean_Volume_px"]
    corr_matrix = df_106[features].corr()
    sns.set_theme(style="white", font_scale=1.15)
    fig, ax = plt.subplots(figsize=(13.5, 10.2), dpi=300)
    heatmap = sns.heatmap(
        corr_matrix, ax=ax, cmap="Blues", vmin=0.55, vmax=1.00, annot=True, fmt=".2f",
        linewidths=0.8, linecolor="white", cbar_kws={"label": "Hệ số tương quan (Pearson r)", "shrink": 0.92}
    )
    for val, text in zip(corr_matrix.to_numpy().ravel(), heatmap.texts):
        text.set_color("white" if val >= 0.82 else "#102a43")
        text.set_fontweight("medium")
    ax.set_title(
        "Ma Trận Nhiệt Tương Quan Toàn Cục (Master Correlation Heatmap)\\n"
        "Đặc Trưng Hình Thái Thị Giác Máy Tính vs Số Đo Thực Nghiệm (106 Quả)",
        fontsize=16, fontweight="bold", pad=18
    )
    ax.tick_params(axis="x", rotation=45); ax.tick_params(axis="y", rotation=0)
    fig.tight_layout()
    fig.savefig(corr_out_dir / "correlation_master_heatmap_gradient.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  ✓ Đã xuất: correlation_master_heatmap_gradient.png")

    # 4. 424 Bản đồ hình thái từng quả
    img_candidates = [
        Path("Chanh_Day_Standard_Cropped_1024"),
        Path("/content/drive/MyDrive/Chanh_Day_Standard_Cropped_1024"),
        Path("Ảnh Chanh Dây"),
        Path("/content/drive/MyDrive/Ảnh Chanh Dây"),
        Path(".")
    ]
    img_root = None
    for p in img_candidates:
        if p.exists() and p != Path("."):
            if list(p.glob("**/*.JPG")) or list(p.glob("**/*.jpg")):
                img_root = p; break

    if img_root:
        count_saved = 0
        for idx in tqdm(range(len(df_106)), desc="Xuất Bản đồ Hình thái 106 Quả", unit="quả"):
            row = df_106.iloc[idx]
            stt = int(row['STT'])
            grp = str(row['Group']).strip()
            matches = list(img_root.glob(f"**/{stt}.*.JPG")) + list(img_root.glob(f"**/{stt}.*.jpg"))
            if not matches: matches = list(img_root.glob(f"**/*STT{stt}*"))
            shot_03 = [m for m in matches if f"{stt}.03." in m.name]
            img_file = shot_03[0] if shot_03 else (matches[0] if matches else None)
            if img_file is None: continue
            try:
                raw_bytes = img_file.read_bytes()
                bgr = cv2.imdecode(np.frombuffer(raw_bytes, np.uint8), cv2.IMREAD_COLOR)
                if bgr is None: continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                blurred = cv2.GaussianBlur(gray, (15, 15), 0)
                otsu, _ = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                _, bin_mask = cv2.threshold(blurred, max(25, int(otsu * 0.75)), 255, cv2.THRESH_BINARY)
                k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
                bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_CLOSE, k, iterations=3)
                bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_OPEN, k, iterations=1)
                cnts, _ = cv2.findContours(bin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if not cnts: continue
                cnt = max(cnts, key=cv2.contourArea)
                cnt_pts = np.vstack([cnt.reshape(-1, 2), cnt.reshape(-1, 2)[0]])
                x, y, w, h = cv2.boundingRect(cnt)
                M = cv2.moments(cnt)
                cy = int(M['m01'] / M['m00']) if M['m00'] > 0 else y + h // 2
                cx = int(M['m10'] / M['m00']) if M['m00'] > 0 else x + w // 2
                stem_name = img_file.stem

                # CR1
                fig, ax = plt.subplots(figsize=(6, 6.8), dpi=120)
                ax.imshow(rgb); ax.plot(cnt_pts[:, 0], cnt_pts[:, 1], color='#28a745', lw=1.5)
                ax.plot([x, x + w], [cy, cy], color='#ff7f0e', lw=2.0)
                ax.plot([x, x + w], [cy, cy], 'o', color='#d32f2f', markersize=5)
                ax.set_title(f"CR1 (Chiều rộng 1) | Quả #{stt} ({grp})\\nThực tế: {row['CR1_mm']:.2f} mm | Pixel TB: {row['Mean_Width_px']:.1f} px\\nƯớc tính: {row['CR1_pred']:.2f} mm | Sai số: {row['CR1_error_mm']:.2f} mm", fontsize=11, fontweight='bold', color='#c0392b', pad=10)
                ax.axis('off'); plt.tight_layout()
                plt.savefig(corr_out_dir / "CR1" / f"{grp}_STT{stt}_{stem_name}_CR1.png", dpi=120, bbox_inches='tight', facecolor='white')
                plt.close()

                # CR2
                fig, ax = plt.subplots(figsize=(6, 6.8), dpi=120)
                ax.imshow(rgb); ax.plot(cnt_pts[:, 0], cnt_pts[:, 1], color='#28a745', lw=1.5)
                ax.plot([x, x + w], [cy, cy], color='#ff7f0e', lw=2.0)
                ax.plot([x, x + w], [cy, cy], 'o', color='#d32f2f', markersize=5)
                ax.set_title(f"CR2 (Chiều rộng 2) | Quả #{stt} ({grp})\\nThực tế: {row['CR2_mm']:.2f} mm | Pixel TB: {row['Mean_Width_px']:.1f} px\\nƯớc tính: {row['CR2_pred']:.2f} mm | Sai số: {row['CR2_error_mm']:.2f} mm", fontsize=11, fontweight='bold', color='#c0392b', pad=10)
                ax.axis('off'); plt.tight_layout()
                plt.savefig(corr_out_dir / "CR2" / f"{grp}_STT{stt}_{stem_name}_CR2.png", dpi=120, bbox_inches='tight', facecolor='white')
                plt.close()

                # Height
                fig, ax = plt.subplots(figsize=(6, 6.8), dpi=120)
                ax.imshow(rgb); ax.plot(cnt_pts[:, 0], cnt_pts[:, 1], color='#28a745', lw=1.5)
                ax.plot([cx, cx], [y, y + h], color='#ff7f0e', lw=2.0)
                ax.plot([cx, cx], [y, y + h], 'o', color='#d32f2f', markersize=5)
                ax.set_title(f"Height (Chiều cao) | Quả #{stt} ({grp})\\nThực tế: {row['Height_mm']:.2f} mm | Pixel TB: {row['Mean_Height_px']:.1f} px\\nƯớc tính: {row['Height_pred']:.2f} mm | Sai số: {row['Height_error_mm']:.2f} mm", fontsize=11, fontweight='bold', color='#c0392b', pad=10)
                ax.axis('off'); plt.tight_layout()
                plt.savefig(corr_out_dir / "height" / f"{grp}_STT{stt}_{stem_name}_Height.png", dpi=120, bbox_inches='tight', facecolor='white')
                plt.close()

                # Volume
                fig, ax = plt.subplots(figsize=(6, 6.8), dpi=120)
                ax.imshow(rgb); ax.plot(cnt_pts[:, 0], cnt_pts[:, 1], color='#6f42c1', lw=1.8)
                ax.set_title(f"Volume (Thể tích) | Quả #{stt} ({grp})\\nThực tế: {row['Volume_ml']:.1f} ml | Khối TB: {row['Mean_Volume_px']:.2f}M px³\\nƯớc tính: {row['Volume_pred']:.1f} ml | Sai số: {row['Volume_error_ml']:.1f} ml", fontsize=11, fontweight='bold', color='#6f42c1', pad=10)
                ax.axis('off'); plt.tight_layout()
                plt.savefig(corr_out_dir / "volume" / f"{grp}_STT{stt}_{stem_name}_Volume.png", dpi=120, bbox_inches='tight', facecolor='white')
                plt.close()

                count_saved += 4
            except Exception as e_f:
                pass
        print(f"✓ Đã xuất {count_saved} ảnh quả vào các thư mục CR1, CR2, height, volume.")

    # 5. Đóng gói ZIP
    zip_path = base_out / "RP9_Correlation_Maps.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zipf:
        for root, dirs, files in os.walk(corr_out_dir):
            for f in files:
                fp = Path(root) / f
                zipf.write(fp, arcname=str(fp.relative_to(corr_out_dir)))
    print(f"📦 Đã đóng gói toàn bộ kết quả vào: {zip_path} ({zip_path.stat().st_size / (1024**2):.2f} MB)")
    print("=" * 85)
    return corr_out_dir, zip_path
'''

with open("rp9_sota_v5_ldl_supervised_pipeline.py", "a", encoding="utf-8") as f:
    f.write(func_code)

print("Successfully appended extract_all_correlation_maps to rp9_sota_v5_ldl_supervised_pipeline.py!")
