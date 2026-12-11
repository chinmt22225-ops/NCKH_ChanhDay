import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
from pathlib import Path
import sys

sys.stdout.reconfigure(encoding='utf-8')

df = pd.read_csv('scratch/morphological_correlation_106_fruits.csv')

def plot_two_panel_correlation(df, param_key, x_col, y_col, unit, title_left, title_right,
                               ci_color='#80cbc4', out_path='scratch/test_chart.png'):
    x = df[x_col].values
    y = df[y_col].values
    n = len(x)
    
    # Linear regression
    slope, intercept, r_val, p_val, std_err = stats.linregress(x, y)
    r = r_val
    r2 = r**2
    y_pred = slope * x + intercept
    residuals = y - y_pred
    mae = np.mean(np.abs(residuals))
    rmse = np.sqrt(np.mean(residuals**2))
    
    # Bin indices for coloring (0 to 9)
    bin_names = ['0-10', '10-20', '20-30', '30-40', '40-50', '50-60', '60-70', '70-80', '80-90', '90-100']
    bin_to_idx = {b: i for i, b in enumerate(bin_names)}
    c_indices = np.array([bin_to_idx.get(str(g).strip(), 0) for g in df['Group']])
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.2), dpi=200)
    fig.patch.set_facecolor('white')
    
    # ── Panel 1: Regression ──
    # 95% Confidence Interval for Regression Line
    x_seq = np.linspace(x.min()*0.98, x.max()*1.02, 200)
    y_hat_seq = slope * x_seq + intercept
    s_err = np.sqrt(np.sum(residuals**2) / (n - 2))
    t_val = stats.t.ppf(0.975, df=n - 2)
    x_mean = np.mean(x)
    ss_x = np.sum((x - x_mean)**2)
    se_line = s_err * np.sqrt(1.0 / n + (x_seq - x_mean)**2 / ss_x)
    ci_upper = y_hat_seq + t_val * se_line
    ci_lower = y_hat_seq - t_val * se_line
    
    ax1.fill_between(x_seq, ci_lower, ci_upper, color=ci_color, alpha=0.35, label='Khoảng tin cậy 95% (95% CI)')
    ax1.plot(x_seq, y_hat_seq, color='#d32f2f', lw=2.5, label=f'Đường hồi quy: y = {slope:.4f}x + {intercept:.2f}')
    
    # Scatter points colored by bin
    cmap = plt.cm.viridis
    scatter1 = ax1.scatter(x, y, c=c_indices, cmap=cmap, s=65, edgecolors='black', linewidth=0.8, alpha=0.85, zorder=4)
    
    ax1.set_title(title_left, fontsize=12, fontweight='bold', pad=12)
    x_label = "Chiều rộng trung bình điểm ảnh (Mean Width - px)" if "Width" in x_col else (
        "Chiều cao trung bình điểm ảnh (Mean Height - px)" if "Height" in x_col else "Thể tích elip trung bình điểm ảnh (x10⁶ px³)"
    )
    y_label = f"Ground Truth {param_key} thực tế ({unit})"
    ax1.set_xlabel(x_label, fontsize=11, fontweight='bold')
    ax1.set_ylabel(y_label, fontsize=11, fontweight='bold')
    ax1.grid(True, linestyle='--', alpha=0.4)
    
    # Stats box
    stats_text = (
        f"Số lượng mẫu : N = {n} quả\n"
        f"Hệ số Pearson: r = {r:.4f}\n"
        f"Hệ số xác định: R² = {r2:.4f}\n"
        f"p-value      : {p_val:.2e}\n"
        f"Sai số MAE   : {mae:.2f} {unit}\n"
        f"Sai số RMSE  : {rmse:.2f} {unit}"
    )
    ax1.text(0.04, 0.95, stats_text, transform=ax1.transAxes, verticalalignment='top',
             fontsize=9.5, family='monospace', bbox=dict(boxstyle='round,pad=0.7', facecolor='#f8f9fa', edgecolor='#cfd8dc', alpha=0.9))
    
    # Custom legend for bins in 2 columns
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color=ci_color, lw=6, alpha=0.5, label='Khoảng tin cậy 95% (95% CI)'),
        Line2D([0], [0], color='#d32f2f', lw=2.5, label=f'Đường hồi quy: y = {slope:.4f}x + {intercept:.2f}')
    ]
    for i, b_name in enumerate(bin_names):
        c = cmap(i / (len(bin_names) - 1))
        legend_elements.append(
            Line2D([0], [0], marker='o', color='w', label=f'Lớp {b_name}%', markerfacecolor=c, markeredgecolor='black', markersize=7)
        )
    ax1.legend(handles=legend_elements, loc='lower right', fontsize=8, ncol=2, framealpha=0.85)
    
    # ── Panel 2: Residuals ──
    ax2.axhspan(-2 * rmse, 2 * rmse, color='#f0f0f0', alpha=0.8, label='Dải dung sai ±2 RMSE')
    ax2.axhline(0, color='red', linestyle='--', linewidth=1.8)
    ax2.scatter(y_pred, residuals, c=c_indices, cmap=cmap, s=65, edgecolors='black', linewidth=0.8, alpha=0.85, zorder=4)
    
    ax2.set_title(title_right, fontsize=12, fontweight='bold', pad=12)
    ax2.set_xlabel(f"Giá trị dự đoán ({unit})", fontsize=11, fontweight='bold')
    ax2.set_ylabel(f"Phần dư sai số (y - ŷ) ({unit})", fontsize=11, fontweight='bold')
    ax2.grid(True, linestyle='--', alpha=0.4)
    ax2.legend(loc='upper right', fontsize=9, framealpha=0.85)
    
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Generated chart: {out_path}")

plot_two_panel_correlation(df, "CR1", "Mean_Width_px", "CR1_mm", "mm",
                           "Biểu Đồ Tương Quan Hồi Quy: Chiều Rộng 1 (Đợt 1) (CR1)\nThị Giác Máy Tính vs Ground Truth Thực Nghiệm",
                           "Phân Tích Phần Dư (Residuals) - CR1",
                           ci_color='#80cbc4', out_path='scratch/test_cr1_chart.png')
