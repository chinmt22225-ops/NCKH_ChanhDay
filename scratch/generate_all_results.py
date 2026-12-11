import os
import sys
import math
import shutil
import zipfile
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.interpolate import PchipInterpolator
from sklearn.metrics import confusion_matrix, classification_report, f1_score, accuracy_score

print("=" * 80)
print("KHỞI ĐỘNG TIẾN TRÌNH TRÍCH XUẤT TOÀN DIỆN KẾT QUẢ RP9 SOTA V5.0")
print("=" * 80)

# Paths
OUTPUT_DIR = Path("D:/NCKH/RP9_Ket_Qua_Trich_Xuat_Moi")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
VIZ_DIR = OUTPUT_DIR / "all_fruits_visualizations"
VIZ_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR = OUTPUT_DIR / "Model_Trained"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Copy trained models
shutil.copy("scratch/best_model_dualstream_ldl_10class.pth", MODEL_DIR / "best_model_dualstream_ldl_10class.pth")
shutil.copy("scratch/best_model_dualstream_ldl_5class.pth", MODEL_DIR / "best_model_dualstream_ldl_5class.pth")
print("✓ Đã sao chép 2 checkpoint tối ưu vào Model_Trained/")

# Copy training histories if available
if Path("scratch/drive_downloads/history_10class.csv").exists():
    shutil.copy("scratch/drive_downloads/history_10class.csv", OUTPUT_DIR / "history_10class.csv")
    shutil.copy("scratch/drive_downloads/history_5class.csv", OUTPUT_DIR / "history_5class.csv")
    print("✓ Đã sao chép lịch sử huấn luyện history_10class.csv & history_5class.csv")

# Load existing predictions
pred_csv_path = Path("RP9_Inference_Results/RP9_Per_Image_Predictions.csv")
df = pd.read_csv(pred_csv_path)
print(f"✓ Đã nạp bảng dữ liệu 639 ảnh: {len(df)} hàng")

CLASS_NAMES_10 = ["0-10%", "10-20%", "20-30%", "30-40%", "40-50%", "50-60%", "60-70%", "70-80%", "80-90%", "90-100%"]
CLASS_CENTERS_10 = np.array([5.0, 15.0, 25.0, 35.0, 45.0, 55.0, 65.0, 75.0, 85.0, 95.0], dtype=np.float32)

CLASS_NAMES_5 = ["0-20% (Xanh)", "20-40% (Ửng tím)", "40-60% (Nửa chín)", "60-80% (Chín tới)", "80-100% (Chín muồi)"]
CLASS_CENTERS_5 = np.array([10.0, 30.0, 50.0, 70.0, 90.0], dtype=np.float32)

p10_cols = [c for c in df.columns if c.startswith('Prob_10_')]
p5_cols = [c for c in df.columns if c.startswith('Prob_5_')]

# ==============================================================================
# 1. TÍNH TOÁN METRICS VÀ LOSS CHO CẢ 2 MÔ HÌNH
# ==============================================================================
# 10-Class Metrics
y_true_10 = df['true_class_10'].values
y_pred_10 = df['pred_class_10'].values
r_true = df['true_r'].values
r_pred_10 = df['pred_r_10'].values

acc_10 = accuracy_score(y_true_10, y_pred_10) * 100.0
off1_10 = np.mean(np.abs(y_true_10 - y_pred_10) <= 1) * 100.0
mae_10 = np.mean(np.abs(r_true - r_pred_10))
rmse_10 = np.sqrt(np.mean((r_true - r_pred_10) ** 2))
macro_f1_10 = f1_score(y_true_10, y_pred_10, average='macro') * 100.0
weighted_f1_10 = f1_score(y_true_10, y_pred_10, average='weighted') * 100.0

# 10-Class Loss (sigma = 4.0%)
sigma_eval = 4.0
probs_10 = df[p10_cols].values
diff_10 = CLASS_CENTERS_10[None, :] - r_true[:, None]
t_dist_10 = np.exp(- (diff_10 ** 2) / (2.0 * (sigma_eval ** 2)))
t_dist_10 = t_dist_10 / (np.sum(t_dist_10, axis=-1, keepdims=True) + 1e-9)

kl_10 = -np.sum(t_dist_10 * np.log(np.clip(probs_10, 1e-12, 1.0)), axis=-1).mean()
cdf_t_10 = np.cumsum(t_dist_10, axis=-1)
cdf_p_10 = np.cumsum(probs_10, axis=-1)
emd_10 = np.mean(np.sum((cdf_t_10 - cdf_p_10) ** 2, axis=-1))
reg_10 = mae_10
loss_10 = kl_10 + 0.50 * emd_10 + 0.05 * reg_10

# 5-Class Metrics
y_true_5 = df['true_class_5'].values
y_pred_5 = df['pred_class_5'].values
r_pred_5 = df['pred_r_5'].values

acc_5 = accuracy_score(y_true_5, y_pred_5) * 100.0
off1_5 = np.mean(np.abs(y_true_5 - y_pred_5) <= 1) * 100.0
mae_5 = np.mean(np.abs(r_true - r_pred_5))
rmse_5 = np.sqrt(np.mean((r_true - r_pred_5) ** 2))
macro_f1_5 = f1_score(y_true_5, y_pred_5, average='macro') * 100.0
weighted_f1_5 = f1_score(y_true_5, y_pred_5, average='weighted') * 100.0

# 5-Class Loss
probs_5 = df[p5_cols].values
diff_5 = CLASS_CENTERS_5[None, :] - r_true[:, None]
t_dist_5 = np.exp(- (diff_5 ** 2) / (2.0 * (sigma_eval ** 2)))
t_dist_5 = t_dist_5 / (np.sum(t_dist_5, axis=-1, keepdims=True) + 1e-9)

kl_5 = -np.sum(t_dist_5 * np.log(np.clip(probs_5, 1e-12, 1.0)), axis=-1).mean()
cdf_t_5 = np.cumsum(t_dist_5, axis=-1)
cdf_p_5 = np.cumsum(probs_5, axis=-1)
emd_5 = np.mean(np.sum((cdf_t_5 - cdf_p_5) ** 2, axis=-1))
reg_5 = mae_5
loss_5 = kl_5 + 0.50 * emd_5 + 0.05 * reg_5

print(f"📊 [10-CLASS] Acc: {acc_10:.2f}% | Off-by-1: {off1_10:.2f}% | F1: {macro_f1_10:.2f}% | MAE: {mae_10:.2f}% | Loss: {loss_10:.4f}")
print(f"📊 [5-CLASS]  Acc: {acc_5:.2f}% | Off-by-1: {off1_5:.2f}% | F1: {macro_f1_5:.2f}% | MAE: {mae_5:.2f}% | Loss: {loss_5:.4f}")

# ==============================================================================
# 2. XUẤT MA TRẬN NHẦM LẪN (CONFUSION MATRIX PLOTS)
# ==============================================================================
cm_10 = confusion_matrix(y_true_10, y_pred_10, labels=list(range(10)))
plt.figure(figsize=(9, 7.5))
sns.heatmap(cm_10, annot=True, fmt="d", cmap="Purples", xticklabels=CLASS_NAMES_10, yticklabels=CLASS_NAMES_10, cbar=True)
plt.title(f"Ma trận Nhầm lẫn - 10 Ngưỡng SOTA V5.0 Continuous LDL\n(Top-1 Exact Acc: {acc_10:.2f}% | Off-by-1: {off1_10:.2f}% | Macro F1: {macro_f1_10:.2f}%)", fontsize=12, fontweight="bold", pad=12)
plt.xlabel("Nhãn Dự đoán (Predicted Bin)", fontsize=11, fontweight="bold")
plt.ylabel("Nhãn Thực tế (Ground Truth Bin)", fontsize=11, fontweight="bold")
plt.xticks(rotation=30, ha="right", fontsize=9)
plt.yticks(rotation=0, fontsize=9)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "confusion_matrix_10class.png", dpi=300)
plt.close()

cm_5 = confusion_matrix(y_true_5, y_pred_5, labels=list(range(5)))
plt.figure(figsize=(8, 6.5))
sns.heatmap(cm_5, annot=True, fmt="d", cmap="Greens", xticklabels=CLASS_NAMES_5, yticklabels=CLASS_NAMES_5, cbar=True)
plt.title(f"Ma trận Nhầm lẫn - 5 Ngưỡng SOTA V5.0 Continuous LDL\n(Top-1 Exact Acc: {acc_5:.2f}% | Off-by-1: {off1_5:.2f}% | Macro F1: {macro_f1_5:.2f}%)", fontsize=12, fontweight="bold", pad=12)
plt.xlabel("Nhãn Dự đoán (Predicted Bin)", fontsize=11, fontweight="bold")
plt.ylabel("Nhãn Thực tế (Ground Truth Bin)", fontsize=11, fontweight="bold")
plt.xticks(rotation=25, ha="right", fontsize=9)
plt.yticks(rotation=0, fontsize=9)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "confusion_matrix_5class.png", dpi=300)
plt.close()
print("✓ Đã xuất 2 ma trận nhầm lẫn chuẩn 300 DPI")

# ==============================================================================
# 3. XUẤT BẢNG ĐỐI SÁNH & LATEX OVERLEAF
# ==============================================================================
comp_df = pd.DataFrame([
    {
        "Kịch bản Thử nghiệm": "10 Ngưỡng (Bước nhảy 10%)",
        "Số lớp": 10,
        "Top-1 Exact Acc (%)": round(acc_10, 2),
        "Adjacent (Off-by-1) Acc (%)": round(off1_10, 2),
        "Continuous MAE (%)": round(mae_10, 2),
        "Macro F1-Score (%)": round(macro_f1_10, 2),
        "Compound Loss": round(loss_10, 4),
        "KL Divergence": round(kl_10, 4),
        "EMD (Wasserstein)": round(emd_10, 4),
        "Ý nghĩa NCKH": "Đánh giá sinh lý ranh giới chuyển màu sắc tố siêu mịn"
    },
    {
        "Kịch bản Thử nghiệm": "5 Ngưỡng (Bước nhảy 20%)",
        "Số lớp": 5,
        "Top-1 Exact Acc (%)": round(acc_5, 2),
        "Adjacent (Off-by-1) Acc (%)": round(off1_5, 2),
        "Continuous MAE (%)": round(mae_5, 2),
        "Macro F1-Score (%)": round(macro_f1_5, 2),
        "Compound Loss": round(loss_5, 4),
        "KL Divergence": round(kl_5, 4),
        "EMD (Wasserstein)": round(emd_5, 4),
        "Ý nghĩa NCKH": "Phân loại thương phẩm công nghiệp nhà máy tự động"
    }
])
comp_df.to_csv(OUTPUT_DIR / "comparison_10class_vs_5class_ldl.csv", index=False, encoding="utf-8-sig")

latex_content = f"""% --- BẢNG ĐỐI SÁNH HIỆU NĂNG MÔ HÌNH CONTINUOUS LDL CHO BÀI BÁO NCKH ---
\\begin{{table}}[htbp]
\\centering
\\caption{{Hiệu năng mô hình Continuous Dynamic LDL Dual-Stream EfficientNet-V2-S trên toàn bộ tập quả chanh dây RP9.}}
\\label{{tab:ldl_performance}}
\\begin{{tabular}}{{lccccccc}}
\\hline
\\textbf{{Kịch bản Thử nghiệm}} & \\textbf{{Số lớp}} & \\textbf{{Top-1 Acc (\\%)}} & \\textbf{{Off-by-1 Acc (\\%)}} & \\textbf{{MAE (\\%)}} & \\textbf{{Macro F1 (\\%)}} & \\textbf{{Loss}} & \\textbf{{Ứng dụng}} \\\\
\\hline
10 Ngưỡng (Bước 10\\%) & 10 & {acc_10:.2f}\\% & {off1_10:.2f}\\% & {mae_10:.2f}\\% & {macro_f1_10:.2f}\\% & {loss_10:.4f} & Sinh lý nông sản \\\\
5 Ngưỡng (Bước 20\\%)  & 5  & \\textbf{{{acc_5:.2f}\\%}} & \\textbf{{{off1_5:.2f}\\%}} & \\textbf{{{mae_5:.2f}\\%}} & \\textbf{{{macro_f1_5:.2f}\\%}} & \\textbf{{{loss_5:.4f}}} & Thương mại công nghiệp \\\\
\\hline
\\end{{tabular}}
\\end{{table}}
"""
with open(OUTPUT_DIR / "comparison_table_overleaf_ldl.tex", "w", encoding="utf-8") as f:
    f.write(latex_content)
print("✓ Đã xuất comparison_10class_vs_5class_ldl.csv và comparison_table_overleaf_ldl.tex")

# ==============================================================================
# 4. XUẤT CÁC FILE CSV DỰ ĐOÁN TOÀN DIỆN TỪNG QUẢ
# ==============================================================================
# 10-Class Complete Predictions
df_10 = pd.DataFrame({
    'Folder': df['folder'],
    'Filename': df['filename'],
    'Fruit_ID': df['fruit_id'],
    'Angle_ID': df['angle_id'],
    'True_Ripeness_%': df['true_r'].round(2),
    'Pred_Ripeness_%': df['pred_r_10'].round(2),
    'MAE_Error_%': (df['true_r'] - df['pred_r_10']).abs().round(2),
    'True_Class': df['true_class_10'],
    'Pred_Class': df['pred_class_10'],
    'True_Class_Name': df['folder'].map(lambda x: f"{x}%"),
    'Pred_Class_Name': df['pred_class_name_10'],
    'Is_Top1_Exact': df['is_top1_exact_10'],
    'Is_Off_By_1': df['is_off_by_1_10'],
    'Confidence_%': df['confidence_10'].round(2)
})
for i, name in enumerate(CLASS_NAMES_10):
    df_10[f'Prob_{name}'] = df[p10_cols[i]].round(4)
df_10.to_csv(OUTPUT_DIR / "all_fruits_predictions_complete_10class.csv", index=False, encoding="utf-8-sig")

# 5-Class Complete Predictions
df_5 = pd.DataFrame({
    'Folder': df['folder'],
    'Filename': df['filename'],
    'Fruit_ID': df['fruit_id'],
    'Angle_ID': df['angle_id'],
    'True_Ripeness_%': df['true_r'].round(2),
    'Pred_Ripeness_%': df['pred_r_5'].round(2),
    'MAE_Error_%': (df['true_r'] - df['pred_r_5']).abs().round(2),
    'True_Class': df['true_class_5'],
    'Pred_Class': df['pred_class_5'],
    'True_Class_Name': df['true_class_5'].map(lambda c: CLASS_NAMES_5[c]),
    'Pred_Class_Name': df['pred_class_name_5'],
    'Is_Top1_Exact': df['true_class_5'] == df['pred_class_5'],
    'Is_Off_By_1': (df['true_class_5'] - df['pred_class_5']).abs() <= 1,
    'Confidence_%': df['confidence_5'].round(2)
})
for i, name in enumerate(CLASS_NAMES_5):
    df_5[f'Prob_{name}'] = df[p5_cols[i]].round(4)
df_5.to_csv(OUTPUT_DIR / "all_fruits_predictions_complete_5class.csv", index=False, encoding="utf-8-sig")

# Both systems combined
df_both = pd.read_csv(pred_csv_path)
df_both.to_csv(OUTPUT_DIR / "all_fruits_predictions_both_systems.csv", index=False, encoding="utf-8-sig")

# Copy Fruit Level Summary and Excel if present
if Path("RP9_Inference_Results/RP9_Fruit_Level_Summary.csv").exists():
    shutil.copy("RP9_Inference_Results/RP9_Fruit_Level_Summary.csv", OUTPUT_DIR / "RP9_Fruit_Level_Summary.csv")
if Path("RP9_Inference_Results/RP9_Fruit_Inference_and_Feature_Extraction_Complete.xlsx").exists():
    shutil.copy("RP9_Inference_Results/RP9_Fruit_Inference_and_Feature_Extraction_Complete.xlsx", OUTPUT_DIR / "RP9_Fruit_Inference_and_Feature_Extraction_Complete.xlsx")
if Path("RP9_Inference_Results/RP9_Color_Features_70D.csv").exists():
    shutil.copy("RP9_Inference_Results/RP9_Color_Features_70D.csv", OUTPUT_DIR / "RP9_Color_Features_70D.csv")
if Path("RP9_Inference_Results/RP9_Deep_and_Latent_Features.npz").exists():
    shutil.copy("RP9_Inference_Results/RP9_Deep_and_Latent_Features.npz", OUTPUT_DIR / "RP9_Deep_and_Latent_Features.npz")
if Path("RP9_Inference_Results/RP9_Multimodal_Feature_Space_PCA.png").exists():
    shutil.copy("RP9_Inference_Results/RP9_Multimodal_Feature_Space_PCA.png", OUTPUT_DIR / "RP9_Multimodal_Feature_Space_PCA.png")

print("✓ Đã xuất các file bảng tổng hợp dự đoán 10 lớp và 5 lớp.")

# ==============================================================================
# 5. XUẤT ĐỒ THỊ PHÂN BỐ XÁC SUẤT HÌNH CHUÔNG (BELL DISTRIBUTION PLOTS)
# ==============================================================================
print("\n--- Đang xuất đồ thị phân bố xác suất hình chuông tổng hợp ---")

# 5.1 Sample Bell Curves (10-Class & 5-Class)
for mode, centers, class_names, probs, t_dists, tag in [
    ("10class", CLASS_CENTERS_10, CLASS_NAMES_10, probs_10, t_dist_10, "10 Ngưỡng (Bước 10%)"),
    ("5class", CLASS_CENTERS_5, CLASS_NAMES_5, probs_5, t_dist_5, "5 Ngưỡng (Bước 20%)")
]:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    fig.suptitle(f"Đối sánh Phân bố Xác suất Hình Chuông Gauss (True Bell vs Model Softmax) — {tag}", fontsize=12, fontweight="bold")
    sample_indices = [20, len(df)//2, len(df)-20]
    for i, idx in enumerate(sample_indices):
        ax = axes[i]
        x_ax = np.arange(len(class_names))
        ax.plot(x_ax, t_dists[idx], 'o-', label=f"True Bell (σ={sigma_eval:.1f}%)", color="#2B7A78", linewidth=2.5)
        ax.plot(x_ax, probs[idx], 's--', label="Model Softmax (p̂)", color="#E07B54", linewidth=2.5)
        ax.fill_between(x_ax, t_dists[idx], alpha=0.15, color="#2B7A78")
        pred_val = df.loc[idx, f'pred_r_{10 if mode=="10class" else 5}']
        ax.set_title(f"Mẫu #{idx} ({df.loc[idx, 'filename']})\nTrue r={df.loc[idx, 'true_r']:.1f}% | Pred r={pred_val:.1f}%", fontsize=10, fontweight="bold")
        ax.set_xlabel("Bin độ chín", fontsize=9, fontweight="bold")
        ax.set_ylabel("Xác suất p(k)", fontsize=9, fontweight="bold")
        ax.set_xticks(x_ax)
        ax.set_xticklabels(class_names, rotation=35, ha="right", fontsize=8)
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"bell_distribution_samples_{mode}.png", dpi=300)
    plt.close()
print("✓ Đã xuất bell_distribution_samples_10class.png và bell_distribution_samples_5class.png")

# 5.2 Smooth Spline Bell Curves (PCHIP Interpolation)
for mode, centers, class_names, probs, tag in [
    ("10class", CLASS_CENTERS_10, CLASS_NAMES_10, probs_10, "10 Ngưỡng (Bước 10%)"),
    ("5class", CLASS_CENTERS_5, CLASS_NAMES_5, probs_5, "5 Ngưỡng (Bước 20%)")
]:
    fig, ax = plt.subplots(figsize=(12, 5.5))
    x_fine = np.linspace(centers[0], centers[-1], 300)
    colors = plt.cm.turbo(np.linspace(0.05, 0.95, 10))
    sample_idxs = np.linspace(5, len(df)-5, 10, dtype=int)
    
    for c_i, s_idx in enumerate(sample_idxs):
        p = probs[s_idx]
        pchip = PchipInterpolator(centers, p)
        y_fine = np.clip(pchip(x_fine), 0.0, None)
        fn = df.loc[s_idx, 'filename']
        r_val = df.loc[s_idx, f'pred_r_{10 if mode=="10class" else 5}']
        ax.plot(x_fine, y_fine, label=f"{fn} (r̂={r_val:.1f}%)", color=colors[c_i], linewidth=2.0)
        ax.fill_between(x_fine, y_fine, alpha=0.08, color=colors[c_i])
        ax.scatter(centers, p, color=colors[c_i], s=25, zorder=5)

    ax.set_title(f"Đường Cong Phân Bố Xác Suất Hình Chuông Mượt Mà (PCHIP Spline) — {tag}", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Độ chín liên tục r (%)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Mật độ xác suất Softmax", fontsize=10, fontweight="bold")
    ax.set_xlim(0, 100)
    ax.legend(fontsize=8, loc="upper right", ncol=2)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"smooth_spline_bell_curves_{mode}.png", dpi=300)
    plt.close()
print("✓ Đã xuất smooth_spline_bell_curves_10class.png và smooth_spline_bell_curves_5class.png")

# 5.3 Training Curves from history
for tag, title_tag in [("10class", "10 Ngưỡng (Bước 10%)"), ("5class", "5 Ngưỡng (Bước 20%)")]:
    csv_p = OUTPUT_DIR / f"history_{tag}.csv"
    if csv_p.exists():
        hist = pd.read_csv(csv_p)
        fig, axes = plt.subplots(1, 4, figsize=(20, 4.5))
        fig.suptitle(f"Đường Hội tụ Huấn luyện LDL & Dynamic Sigma — {title_tag} | SOTA V5.0", fontsize=13, fontweight="bold", y=1.02)
        axes[0].plot(hist["epoch"], hist["train_loss"], label="Train Compound Loss", color="#5B8DB8", linewidth=2)
        axes[0].set_title("Compound Loss", fontweight="bold"); axes[0].set_xlabel("Epoch"); axes[0].grid(alpha=0.3); axes[0].legend()
        axes[1].plot(hist["epoch"], hist["val_acc"], color="#6ABF69", linewidth=2, marker="o", markersize=3)
        axes[1].axhline(y=hist["val_acc"].max(), color="red", linestyle=":", label=f'Best: {hist["val_acc"].max():.1f}%')
        axes[1].set_title("Top-1 Exact Acc (%)", fontweight="bold"); axes[1].set_xlabel("Epoch"); axes[1].grid(alpha=0.3); axes[1].legend()
        if "val_off1" in hist.columns:
            axes[2].plot(hist["epoch"], hist["val_off1"], color="#FFB703", linewidth=2, marker="^", markersize=3)
            axes[2].axhline(y=hist["val_off1"].max(), color="red", linestyle=":", label=f'Best: {hist["val_off1"].max():.1f}%')
            axes[2].set_title("Adjacent (Off-by-1) Acc (%)", fontweight="bold"); axes[2].set_xlabel("Epoch"); axes[2].grid(alpha=0.3); axes[2].legend()
        if "val_mae" in hist.columns:
            axes[3].plot(hist["epoch"], hist["val_mae"], color="#C77DFF", linewidth=2, marker="s", markersize=3, label="Val MAE (%)")
            if "sigma" in hist.columns:
                ax2 = axes[3].twinx()
                ax2.plot(hist["epoch"], hist["sigma"], color="#E63946", linestyle="--", linewidth=1.5, label="σ Bell (%)")
                ax2.set_ylabel("σ (%)", color="#E63946")
            axes[3].axhline(y=hist["val_mae"].min(), color="green", linestyle=":", label=f'Min: {hist["val_mae"].min():.2f}%')
            axes[3].set_title("Continuous Ripeness MAE (%) & σ", fontweight="bold"); axes[3].set_xlabel("Epoch"); axes[3].grid(alpha=0.3); axes[3].legend(loc="upper left")
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / f"training_curves_{tag}.png", dpi=300)
        plt.close()
print("✓ Đã xuất training_curves_10class.png và training_curves_5class.png")

# ==============================================================================
# 6. XUẤT ĐỒ THỊ TRỰC QUAN HÓA CHO TẤT CẢ CÁC TRÁI (ALL 639 FRUITS VISUALIZATIONS)
# ==============================================================================
print("\n--- Đang xuất đồ thị hình chuông trực quan cho TẤT CẢ 639 quả ---")
crop_dir = Path("Chanh_Day_Standard_Cropped_1024")
x_dense = np.linspace(CLASS_CENTERS_10[0], CLASS_CENTERS_10[-1], 200)

for idx, row in df.iterrows():
    folder = row['folder']
    fn = row['filename']
    img_p = crop_dir / folder / fn
    
    # Read image
    if img_p.exists():
        bgr = cv2.imread(str(img_p))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    else:
        rgb = np.zeros((384, 384, 3), dtype=np.uint8)

    p_10 = row[p10_cols].values.astype(np.float32)
    p_5 = row[p5_cols].values.astype(np.float32)
    pred_r = row['pred_r_10']
    true_r_val = row['true_r']
    pred_cls_name = row['pred_class_name_10']
    conf = row['confidence_10']

    # Interpolate smooth bell curve
    pchip = PchipInterpolator(CLASS_CENTERS_10, p_10)
    y_dense = np.clip(pchip(x_dense), 0.0, None)

    # Plot visual card
    fig, (ax_img, ax_plot) = plt.subplots(1, 2, figsize=(10, 4.5), gridspec_kw={'width_ratios': [1, 1.3]})
    
    # Left: Fruit image
    ax_img.imshow(rgb)
    ax_img.set_title(f"Quả: {fn}\nFolder: {folder} | Góc: {row['angle_id']}", fontsize=10, fontweight="bold")
    ax_img.axis('off')

    # Right: PCHIP Bell curve
    ax_plot.plot(x_dense, y_dense, color='#6C5CE7', linewidth=2.5, label='PCHIP Spline (p̂)')
    ax_plot.fill_between(x_dense, y_dense, alpha=0.25, color='#6C5CE7')
    ax_plot.scatter(CLASS_CENTERS_10, p_10, color='#D63031', s=40, zorder=5, label='10 Bins Probability')
    ax_plot.axvline(x=pred_r, color='#00B894', linestyle='--', linewidth=2, label=f'Pred r = {pred_r:.1f}%')
    ax_plot.axvline(x=true_r_val, color='#E17055', linestyle=':', linewidth=2, label=f'True r = {true_r_val:.1f}%')

    ax_plot.set_title(f"Phân Bố Xác Suất Hình Chuông (LDL)\nDự đoán: {pred_cls_name} ({conf:.1f}%)", fontsize=10, fontweight="bold")
    ax_plot.set_xlabel("Độ chín liên tục r (%)", fontsize=9, fontweight="bold")
    ax_plot.set_ylabel("Mật độ xác suất", fontsize=9, fontweight="bold")
    ax_plot.set_xlim(0, 100)
    ax_plot.set_ylim(0, max(0.5, float(y_dense.max() * 1.15)))
    ax_plot.legend(fontsize=8, loc='upper right')
    ax_plot.grid(alpha=0.3)

    plt.tight_layout()
    save_fname = f"{folder}_{fn.replace('.JPG', '').replace('.jpg', '')}_pred_{pred_r:.1f}%.png"
    plt.savefig(VIZ_DIR / save_fname, dpi=150)
    plt.close()

    if (idx + 1) % 100 == 0 or (idx + 1) == len(df):
        print(f"  > Đã xuất {idx + 1}/{len(df)} ảnh phân bố hình chuông...")

print(f"✓ Hoàn tất xuất toàn bộ {len(df)} ảnh trực quan hình chuông vào {VIZ_DIR.name}")

# ==============================================================================
# 7. ĐÓNG GÓI TOÀN BỘ FILE ZIP
# ==============================================================================
zip_path = Path("D:/NCKH/RP9_Ket_Qua_Trich_Xuat_Moi.zip")
print(f"\n📦 Đang nén toàn bộ kết quả thành file ZIP: {zip_path.name}...")
with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
    for root, dirs, files in os.walk(OUTPUT_DIR):
        for f in files:
            full_path = Path(root) / f
            rel_path = full_path.relative_to(OUTPUT_DIR)
            zipf.write(full_path, arcname=str(rel_path))

print(f"🎉 HOÀN TẤT 100%! Kích thước file ZIP: {zip_path.stat().st_size / (1024**2):.2f} MB")
