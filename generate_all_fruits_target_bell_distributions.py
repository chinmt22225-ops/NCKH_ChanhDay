# -*- coding: utf-8 -*-
"""
Tiến trình tạo ảnh trực quan hóa:
"CHUYỂN ĐỔI ẢNH ĐẦU VÀO THÀNH PHÂN PHỐI XÁC SUẤT HÌNH CHUÔNG (LDL TARGET GENERATION)"
cho toàn bộ 639 bức ảnh và 106 quả chanh dây trong tập dữ liệu.
"""

import os
import sys
import time
from pathlib import Path
import multiprocessing as mp

if sys.platform.startswith("win"):
    sys.stdout.reconfigure(encoding="utf-8")

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg') # Headless backend for fast rendering
import matplotlib.pyplot as plt
from PIL import Image

CLASS_NAMES_10 = ["0-10%", "10-20%", "20-30%", "30-40%", "40-50%", "50-60%", "60-70%", "70-80%", "80-90%", "90-100%"]
CLASS_CENTERS_10 = np.array([5.0, 15.0, 25.0, 35.0, 45.0, 55.0, 65.0, 75.0, 85.0, 95.0], dtype=float)

CLASS_NAMES_5 = ["0-20% (Xanh)", "20-40% (Ửng)", "40-60% (Nửa chín)", "60-80% (Chín tới)", "80-100% (Muồi)"]
CLASS_CENTERS_5 = np.array([10.0, 30.0, 50.0, 70.0, 90.0], dtype=float)

SIGMA = 4.0

def calc_gaussian_dist(r, centers, s=4.0):
    diff = centers - r
    t = np.exp(- (diff ** 2) / (2.0 * (s ** 2)))
    return t / np.sum(t)

def generate_single_card(args):
    idx, row, out_dir, dataset_root = args
    filename = row['filename']
    filepath = row['filepath']
    fruit_id = row['fruit_id']
    angle_id = row['angle_id']
    true_r = float(row['true_r'])
    true_cls10 = int(row['true_class_10'])
    true_cls5 = int(row['true_class_5'])

    out_file = os.path.join(out_dir, f"Fruit_{fruit_id:03d}_Angle_{angle_id}_{filename.replace('.JPG', '').replace('.jpg', '')}_target_bell.png")
    if os.path.exists(out_file) and os.path.getsize(out_file) > 10000:
        return out_file

    full_img_path = os.path.join(dataset_root, row['folder'], filename)
    if not os.path.exists(full_img_path):
        full_img_path = os.path.join(dataset_root, filename)

    if not os.path.exists(full_img_path):
        return None

    # Load image and resize to thumbnail to save memory and speed up rendering
    img = Image.open(full_img_path).convert('RGB')
    img.thumbnail((450, 450), Image.Resampling.LANCZOS)

    # Calculate distributions
    t10 = calc_gaussian_dist(true_r, CLASS_CENTERS_10, SIGMA)
    t5 = calc_gaussian_dist(true_r, CLASS_CENTERS_5, SIGMA)

    # Plot
    fig = plt.figure(figsize=(13.5, 6.2), facecolor='white', dpi=130)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.4], height_ratios=[1.0, 1.0], hspace=0.35, wspace=0.22)

    # 1. Left panel: Ảnh quả đầu vào
    ax_img = fig.add_subplot(gs[:, 0])
    ax_img.imshow(img)
    ax_img.axis('off')
    ax_img.set_title(
        f"ẢNH ĐẦU VÀO HUẤN LUYỆN (INPUT)\nQuả #{fruit_id:03d} | Góc chụp #{angle_id}\nFile: {filename}",
        fontsize=10.5, fontweight='bold', color='#1A365D', pad=10
    )

    # Thêm khung thông số nhãn thực nghiệm dưới ảnh
    info_box = (
        f"[THÔNG TIN NHÃN GỐC - GROUND TRUTH]:\n"
        f"• Độ chín liên tục: r = {true_r:.2f}%\n"
        f"• Thuộc nhóm 10 lớp: {CLASS_NAMES_10[true_cls10]}\n"
        f"• Thuộc nhóm 5 lớp: {CLASS_NAMES_5[true_cls5]}\n"
        f"• Kích thước: {row.get('width_mm', 0):.1f} x {row.get('height_mm', 0):.1f} mm\n"
        f"• Quy chuẩn: Đã tách nền trắng, tâm 1024x1024"
    )
    ax_img.text(
        0.5, -0.02, info_box, transform=ax_img.transAxes,
        ha='center', va='top', fontsize=8.5,
        bbox=dict(boxstyle='round,pad=0.5', facecolor='#F7FAFC', edgecolor='#CBD5E0', lw=1.2)
    )

    # 2. Right Top: Phân phối chuẩn 10 lớp
    ax10 = fig.add_subplot(gs[0, 1])
    x10 = np.arange(10)
    colors10 = plt.cm.turbo(np.linspace(0.1, 0.9, 10))
    bars10 = ax10.bar(x10, t10 * 100, color=colors10, alpha=0.82, edgecolor='#2D3748', linewidth=0.8)
    
    # Smooth Gaussian curve overlay
    r_fine = np.linspace(0, 100, 200)
    g_fine = np.exp(- ((r_fine - true_r)**2) / (2 * SIGMA**2))
    g_fine = (g_fine / np.max(g_fine)) * (np.max(t10) * 100)
    x10_fine = (r_fine / 10.0) - 0.5
    ax10.plot(x10_fine, g_fine, color='#C53030', linewidth=2.0, linestyle='-', label=f"Hàm Gauss liên tục (σ={SIGMA}%)")

    # Annotate peak
    max10_idx = np.argmax(t10)
    ax10.text(max10_idx, t10[max10_idx]*100 + 1.5, f"{t10[max10_idx]*100:.1f}%", ha='center', va='bottom', fontsize=8.5, fontweight='bold', color='#C53030')
    for k in range(10):
        if k != max10_idx and t10[k] > 0.05:
            ax10.text(k, t10[k]*100 + 1.2, f"{t10[k]*100:.1f}%", ha='center', va='bottom', fontsize=7.5, color='#2D3748')

    ax10.set_title(f"A. NHÃN MỤC TIÊU 10 LỚP SINH LÝ (10-Class LDL Target) — r = {true_r:.2f}%", fontsize=9.5, fontweight='bold', color='#2B6CB0')
    ax10.set_xticks(x10)
    ax10.set_xticklabels(CLASS_NAMES_10, rotation=30, ha='right', fontsize=7.5)
    ax10.set_ylabel("Xác suất Tk (%)", fontsize=8.5)
    ax10.set_ylim(0, max(np.max(t10)*100 * 1.25, 20))
    ax10.legend(loc='upper right', fontsize=7.5)
    ax10.grid(axis='y', alpha=0.3, linestyle=':')

    # 3. Right Bottom: Phân phối chuẩn 5 lớp
    ax5 = fig.add_subplot(gs[1, 1])
    x5 = np.arange(5)
    colors5 = ['#38A169', '#68D391', '#ECC94B', '#DD6B20', '#805AD5']
    bars5 = ax5.bar(x5, t5 * 100, color=colors5, alpha=0.82, edgecolor='#2D3748', linewidth=0.8)

    # Smooth Gaussian curve overlay for 5 classes
    x5_fine = (r_fine / 20.0) - 0.5
    g5_fine = np.exp(- ((r_fine - true_r)**2) / (2 * SIGMA**2))
    g5_fine = (g5_fine / np.max(g5_fine)) * (np.max(t5) * 100)
    ax5.plot(x5_fine, g5_fine, color='#C53030', linewidth=2.0, linestyle='-', label=f"Hàm Gauss liên tục (σ={SIGMA}%)")

    max5_idx = np.argmax(t5)
    ax5.text(max5_idx, t5[max5_idx]*100 + 1.5, f"{t5[max5_idx]*100:.1f}%", ha='center', va='bottom', fontsize=8.5, fontweight='bold', color='#C53030')
    for k in range(5):
        if k != max5_idx and t5[k] > 0.05:
            ax5.text(k, t5[k]*100 + 1.2, f"{t5[k]*100:.1f}%", ha='center', va='bottom', fontsize=7.5, color='#2D3748')

    ax5.set_title(f"B. NHÃN MỤC TIÊU 5 LỚP THƯƠNG MẠI (5-Class LDL Target)", fontsize=9.5, fontweight='bold', color='#2F855A')
    ax5.set_xticks(x5)
    ax5.set_xticklabels(CLASS_NAMES_5, rotation=20, ha='right', fontsize=7.5)
    ax5.set_ylabel("Xác suất Tk (%)", fontsize=8.5)
    ax5.set_ylim(0, max(np.max(t5)*100 * 1.25, 20))
    ax5.legend(loc='upper right', fontsize=7.5)
    ax5.grid(axis='y', alpha=0.3, linestyle=':')

    # Suptitle
    fig.suptitle(
        "QUY TRÌNH CHUYỂN ĐỔI ẢNH ĐẦU VÀO THÀNH PHÂN PHỐI CHUẨN GAUSS (LDL TARGET) DẠY MÁY HỌC",
        fontsize=11.5, fontweight='bold', color='#1A365D', y=0.99
    )

    plt.savefig(out_file, dpi=130, bbox_inches='tight')
    plt.close(fig)
    return out_file

def main():
    print("=" * 80)
    print("🚀 BẮT ĐẦU TẠO BỘ ẢNH MINH HỌA GÁN NHÃN ĐẦU VÀO HÌNH CHUÔNG (LDL) CHO TOÀN BỘ DỮ LIỆU")
    print("=" * 80)

    dataset_root = r"d:\NCKH\Chanh_Day_Standard_Cropped_1024"
    csv_path = r"d:\NCKH\RP9_Ket_Qua_Moi_Cap_Nhat\all_fruits_predictions_both_systems.csv"
    
    out_dir_all = r"d:\NCKH\RP9_Ket_Qua_Moi_Cap_Nhat\Tap_Du_Lieu_Phan_Phoi_Chuan_Dau_Vao_LDL"
    os.makedirs(out_dir_all, exist_ok=True)
    
    # Subfolders
    out_dir_images = os.path.join(out_dir_all, "anh_tung_goc_chup")
    out_dir_fruits = os.path.join(out_dir_all, "tong_hop_106_qua")
    os.makedirs(out_dir_images, exist_ok=True)
    os.makedirs(out_dir_fruits, exist_ok=True)

    df = pd.read_csv(csv_path)
    total_imgs = len(df)
    print(f"📊 Tổng số ảnh cần xử lý: {total_imgs} ảnh (từ {df['fruit_id'].nunique()} quả)")

    # 1. 106 quả (đã làm hoặc kiểm tra)
    df_fruits = df.groupby('fruit_id').first().reset_index()
    fruit_args = [(i, row, out_dir_fruits, dataset_root) for i, row in df_fruits.iterrows()]
    
    num_workers = 6 # Safe number of processes for memory
    print(f"⚡ Số luồng an toàn: {num_workers}")
    t0 = time.time()
    with mp.Pool(num_workers) as pool:
        for idx, res in enumerate(pool.imap_unordered(generate_single_card, fruit_args)):
            pass
    print(f"✓ Đã hoàn tất 106 thẻ chẩn đoán cho 106 quả tại: {out_dir_fruits}")

    # 2. Tạo tiếp cho TOÀN BỘ 639 ảnh chụp
    print(f"\n🔹 Đang tạo thẻ chi tiết cho TOÀN BỘ {total_imgs} ảnh chụp đa góc...")
    all_args = [(i, row, out_dir_images, dataset_root) for i, row in df.iterrows()]
    t1 = time.time()
    with mp.Pool(num_workers) as pool:
        for idx, res in enumerate(pool.imap_unordered(generate_single_card, all_args)):
            if (idx + 1) % 100 == 0 or (idx + 1) == total_imgs:
                print(f"   [639 Ảnh] Đã hoàn thành: {idx + 1}/{total_imgs} ({time.time() - t1:.1f}s)")

    print(f"✓ Đã hoàn tất toàn bộ {total_imgs} thẻ ảnh tại: {out_dir_images}")
    print(f"🎉 TỔNG THỜI GIAN THỰC HIỆN: {time.time() - t0:.1f} giây")

if __name__ == "__main__":
    mp.freeze_support()
    main()
