import os
import sys
import math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.stdout.reconfigure(encoding='utf-8')

# Ensure Arial/sans-serif font with unicode support
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Segoe UI', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

out_dir = Path(r"d:\NCKH\Parameter_Ground truth & Predict")
p_b1 = out_dir / "Bang_1_Ground_Truth_106_qua.xlsx"
p_b2 = out_dir / "Bang_2_Predict_Thị_Giac_May_Tinh_106_qua.xlsx"

df_gt = pd.read_excel(p_b1)
df_pred = pd.read_excel(p_b2)

# Bin names and color mapping
bin_names = ['0-10', '10-20', '20-30', '30-40', '40-50', '50-60', '60-70', '70-80', '80-90', '90-100']
bin_to_idx = {b: i for i, b in enumerate(bin_names)}
c_indices = np.array([bin_to_idx.get(str(g).strip(), 0) for g in df_gt['Ngưỡng_10_Lớp']])
cmap = plt.cm.viridis

params_config = [
    {
        "key": "CR",
        "name_vi": "Chiều Rộng Quả (CR)",
        "unit": "mm",
        "gt_col": "CR_GroundTruth (mm)",
        "pred_col": "CR_Predict (mm)",
        "ci_color": "#80cbc4",
        "filename": "tuong_quan_CR.png"
    },
    {
        "key": "Height",
        "name_vi": "Chiều Cao Quả (Height)",
        "unit": "mm",
        "gt_col": "Height_GroundTruth (mm)",
        "pred_col": "Height_Predict (mm)",
        "ci_color": "#cfd8dc",
        "filename": "tuong_quan_Height.png"
    },
    {
        "key": "Volume",
        "name_vi": "Thể Tích Quả (Volume)",
        "unit": "mL",
        "gt_col": "Volume_GroundTruth (mL)",
        "pred_col": "Volume_Predict (mL)",
        "ci_color": "#e1bee7",
        "filename": "tuong_quan_Volume.png"
    }
]

# Generate individual 2-panel charts (Regression + Residuals)
for cfg in params_config:
    x = df_pred[cfg["pred_col"]].values
    y = df_gt[cfg["gt_col"]].values
    n = len(x)
    
    slope, intercept, r_val, p_val, std_err = stats.linregress(x, y)
    r = r_val
    r2 = r**2
    y_pred_reg = slope * x + intercept
    residuals = y - y_pred_reg
    mae = np.mean(np.abs(y - x))
    rmse = np.sqrt(np.mean((y - x)**2))
    mape = np.mean(np.abs((y - x) / y)) * 100.0
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.2), dpi=300)
    fig.patch.set_facecolor('white')
    
    # ── Panel 1: Regression ──
    x_seq = np.linspace(x.min()*0.98, x.max()*1.02, 200)
    y_hat_seq = slope * x_seq + intercept
    s_err = np.sqrt(np.sum(residuals**2) / (n - 2))
    t_val = stats.t.ppf(0.975, df=n - 2)
    x_mean = np.mean(x)
    ss_x = np.sum((x - x_mean)**2)
    se_line = s_err * np.sqrt(1.0 / n + (x_seq - x_mean)**2 / ss_x)
    ci_upper = y_hat_seq + t_val * se_line
    ci_lower = y_hat_seq - t_val * se_line
    
    ax1.fill_between(x_seq, ci_lower, ci_upper, color=cfg["ci_color"], alpha=0.35, label='Khoảng tin cậy 95% (95% CI)')
    ax1.plot(x_seq, y_hat_seq, color='#d32f2f', lw=2.5, label=f'Đường hồi quy: y = {slope:.4f}x + {intercept:.2f}')
    
    # Perfect 1:1 reference line
    min_val = min(x.min(), y.min()) * 0.98
    max_val = max(x.max(), y.max()) * 1.02
    ax1.plot([min_val, max_val], [min_val, max_val], color='#455a64', linestyle=':', lw=1.8, label='Đường lý tưởng 1:1 (y = x)')
    
    scatter1 = ax1.scatter(x, y, c=c_indices, cmap=cmap, s=65, edgecolors='black', linewidth=0.8, alpha=0.85, zorder=5)
    
    ax1.set_title(f"Biểu Đồ Tương Quan Hồi Quy: {cfg['name_vi']}\nThị Giác Máy Tính vs Ground Truth Thực Nghiệm", fontsize=12, fontweight='bold', pad=12)
    ax1.set_xlabel(f"Dự đoán Thị giác máy tính ({cfg['unit']})", fontsize=11, fontweight='bold')
    ax1.set_ylabel(f"Ground Truth thực tế ({cfg['unit']})", fontsize=11, fontweight='bold')
    ax1.grid(True, linestyle='--', alpha=0.4)
    
    stats_text = (
        f"Số lượng mẫu : N = {n} quả\n"
        f"Hệ số Pearson: r = {r:.4f}\n"
        f"Hệ số xác định: R² = {r2:.4f}\n"
        f"p-value      : {p_val:.2e}\n"
        f"Sai số MAE   : {mae:.2f} {cfg['unit']}\n"
        f"Sai số RMSE  : {rmse:.2f} {cfg['unit']}\n"
        f"Sai số MAPE  : {mape:.2f}%"
    )
    ax1.text(0.04, 0.96, stats_text, transform=ax1.transAxes, verticalalignment='top',
             fontsize=9.5, family='monospace', bbox=dict(boxstyle='round,pad=0.7', facecolor='#f8f9fa', edgecolor='#cfd8dc', alpha=0.92))
    
    legend_elements = [
        Line2D([0], [0], color=cfg["ci_color"], lw=6, alpha=0.5, label='Khoảng tin cậy 95% (95% CI)'),
        Line2D([0], [0], color='#d32f2f', lw=2.5, label=f'Đường hồi quy: y = {slope:.4f}x + {intercept:.2f}'),
        Line2D([0], [0], color='#455a64', linestyle=':', lw=1.8, label='Đường lý tưởng 1:1 (y = x)')
    ]
    for i, b_name in enumerate(bin_names):
        c = cmap(i / (len(bin_names) - 1))
        legend_elements.append(
            Line2D([0], [0], marker='o', color='w', label=f'{b_name}%', markerfacecolor=c, markeredgecolor='black', markersize=7)
        )
    ax1.legend(handles=legend_elements, loc='lower right', fontsize=8, ncol=2, framealpha=0.9)
    
    # ── Panel 2: Residuals ──
    res_raw = y - x
    res_rmse = np.sqrt(np.mean(res_raw**2))
    ax2.axhspan(-2 * res_rmse, 2 * res_rmse, color='#f0f0f0', alpha=0.8, label='Dải dung sai ±2 RMSE')
    ax2.axhline(0, color='red', linestyle='--', linewidth=1.8, label='Sai số tuyệt đối = 0')
    ax2.scatter(x, res_raw, c=c_indices, cmap=cmap, s=65, edgecolors='black', linewidth=0.8, alpha=0.85, zorder=5)
    
    ax2.set_title(f"Phân Tích Sai Số Phần Dư (Residuals) - {cfg['name_vi']}", fontsize=12, fontweight='bold', pad=12)
    ax2.set_xlabel(f"Giá trị dự đoán ({cfg['unit']})", fontsize=11, fontweight='bold')
    ax2.set_ylabel(f"Sai số lệch (Ground Truth - Predict) ({cfg['unit']})", fontsize=11, fontweight='bold')
    ax2.grid(True, linestyle='--', alpha=0.4)
    ax2.legend(loc='upper right', fontsize=9, framealpha=0.9)
    
    plt.tight_layout()
    chart_path = out_dir / cfg["filename"]
    plt.savefig(chart_path, dpi=300)
    plt.close()
    print(f"✓ Saved chart: {chart_path}")

# Master unified 3-panel figure
fig, axes = plt.subplots(1, 3, figsize=(21, 6.5), dpi=300)
fig.patch.set_facecolor('white')

for idx, (ax, cfg) in enumerate(zip(axes, params_config)):
    x = df_pred[cfg["pred_col"]].values
    y = df_gt[cfg["gt_col"]].values
    n = len(x)
    
    slope, intercept, r_val, p_val, std_err = stats.linregress(x, y)
    r = r_val
    r2 = r**2
    y_pred_reg = slope * x + intercept
    residuals = y - y_pred_reg
    mae = np.mean(np.abs(y - x))
    rmse = np.sqrt(np.mean((y - x)**2))
    mape = np.mean(np.abs((y - x) / y)) * 100.0
    
    x_seq = np.linspace(x.min()*0.98, x.max()*1.02, 200)
    y_hat_seq = slope * x_seq + intercept
    s_err = np.sqrt(np.sum(residuals**2) / (n - 2))
    t_val = stats.t.ppf(0.975, df=n - 2)
    x_mean = np.mean(x)
    ss_x = np.sum((x - x_mean)**2)
    se_line = s_err * np.sqrt(1.0 / n + (x_seq - x_mean)**2 / ss_x)
    ci_upper = y_hat_seq + t_val * se_line
    ci_lower = y_hat_seq - t_val * se_line
    
    ax.fill_between(x_seq, ci_lower, ci_upper, color=cfg["ci_color"], alpha=0.35, label='95% CI')
    ax.plot(x_seq, y_hat_seq, color='#d32f2f', lw=2.5, label=f'Hồi quy: y = {slope:.4f}x + {intercept:.2f}')
    
    min_val = min(x.min(), y.min()) * 0.98
    max_val = max(x.max(), y.max()) * 1.02
    ax.plot([min_val, max_val], [min_val, max_val], color='#455a64', linestyle=':', lw=1.8, label='Lý tưởng 1:1')
    
    scatter = ax.scatter(x, y, c=c_indices, cmap=cmap, s=60, edgecolors='black', linewidth=0.8, alpha=0.85, zorder=5)
    
    panel_letter = chr(ord('A') + idx)
    ax.set_title(f"({panel_letter}) {cfg['name_vi']}", fontsize=13, fontweight='bold', pad=12)
    ax.set_xlabel(f"Dự đoán CV ({cfg['unit']})", fontsize=11, fontweight='bold')
    ax.set_ylabel(f"Ground Truth ({cfg['unit']})", fontsize=11, fontweight='bold')
    ax.grid(True, linestyle='--', alpha=0.4)
    
    stats_text = (
        f"r = {r:.4f} | R² = {r2:.4f}\n"
        f"MAE = {mae:.2f} {cfg['unit']}\n"
        f"RMSE = {rmse:.2f} {cfg['unit']}\n"
        f"MAPE = {mape:.2f}%"
    )
    ax.text(0.04, 0.96, stats_text, transform=ax.transAxes, verticalalignment='top',
            fontsize=10, family='monospace', bbox=dict(boxstyle='round,pad=0.6', facecolor='#f8f9fa', edgecolor='#cfd8dc', alpha=0.92))
    
    if idx == 0:
        cbar = fig.colorbar(scatter, ax=ax, orientation='horizontal', pad=0.18, aspect=25, shrink=0.85)
        cbar.set_label('Thang 10 ngưỡng độ chín (0-10% -> 90-100%)', fontsize=10, fontweight='bold')
        cbar.set_ticks(range(len(bin_names)))
        cbar.set_ticklabels(bin_names, fontsize=8)
    else:
        ax.legend(loc='lower right', fontsize=9, framealpha=0.9)

plt.suptitle("ĐỐI SÁNH TƯƠNG QUAN HỒI QUY CÁC THÔNG SỐ HÌNH THÁI HỌC (N=106 QUẢ)\nTHỊ GIÁC MÁY TÍNH (COMPUTER VISION) VS GROUND TRUTH THỰC NGHIỆM", 
             fontsize=15, fontweight='bold', y=1.03)
plt.tight_layout()

master_chart_path = out_dir / "tuong_quan_tong_hop_3_thong_so.png"
plt.savefig(master_chart_path, dpi=300, bbox_inches='tight')
master_chart_copy = out_dir / "regression_groundtruth_vs_predict.png"
plt.savefig(master_chart_copy, dpi=300, bbox_inches='tight')
plt.close()

print(f"✓ Saved master chart: {master_chart_path}")
print(f"✓ Saved master chart copy: {master_chart_copy}")
