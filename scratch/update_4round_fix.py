import json, sys
sys.stdout.reconfigure(encoding='utf-8')

nb_path = r'd:\NCKH\RP9_EfficientNetV2S_Ripeness_Classification.ipynb'
nb = json.load(open(nb_path, encoding='utf-8'))

# CELL 0 / 1: Complete 4-Round Scanner with Auto-Shortcut Resolution
cell_1_code = """# ============================================================
# CELL 0 – Mount Google Drive & Quét Dữ Liệu 4 Lần Đo (Vá Lỗi Lối Tắt)
# ============================================================
from google.colab import drive
drive.mount('/content/drive')

import os
import re
import sys
import unicodedata
from pathlib import Path
from collections import defaultdict
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from PIL import Image
import numpy as np

# ── 1. Danh sách các thư mục nguồn trên Drive ──
# Bao gồm thư mục chính (Lần 2, 3, 4) và thư mục gốc của Lần 1 (Lối tắt Drive)
CANDIDATE_ROOTS = [
    Path('/content/drive/MyDrive/wrinkled_RP9_Cropped'),
    Path('/content/drive/MyDrive/Measure_RP9_Delivery_Cropped'),
    Path('/content/drive/MyDrive/Dataset_Passion_Fruit'),
    Path('/content/drive/MyDrive/Dataset_RP9_Preprocessing'),
]

ROUNDS    = ['Đo lần 1', 'Đo lần 2', 'Đo lần 3', 'Đo lần 4']
BIN_NAMES = ['70-80', '80-90', '90-100']

def normalize_text(text):
    text = unicodedata.normalize('NFKD', text)
    text = ''.join(c for c in text if not unicodedata.combining(c))
    return text.lower().strip()

def parse_file_info(file_path):
    norm_str = normalize_text(str(file_path)).replace('\\\\', '/')
    
    # 1. Xác định Lần đo (Round)
    round_idx = None
    if re.search(r'(do\s*lan\s*1|lan\s*1|round\s*1|day\s*1|dot\s*1|lan_1|do_lan_1)', norm_str):
        round_idx = 0
    elif re.search(r'(do\s*lan\s*2|lan\s*2|round\s*2|day\s*2|dot\s*2|lan_2|do_lan_2)', norm_str):
        round_idx = 1
    elif re.search(r'(do\s*lan\s*3|lan\s*3|round\s*3|day\s*3|dot\s*3|lan_3|do_lan_3)', norm_str):
        round_idx = 2
    elif re.search(r'(do\s*lan\s*4|lan\s*4|round\s*4|day\s*4|dot\s*4|lan_4|do_lan_4)', norm_str):
        round_idx = 3

    # 2. Xác định Ngưỡng độ chín (Bin)
    bin_idx = None
    if re.search(r'(70\s*[-_to\s]\s*80|muc\s*8|bin\s*8|08_|70_80)', norm_str):
        bin_idx = 0
    elif re.search(r'(80\s*[-_to\s]\s*90|muc\s*9|bin\s*9|09_|80_90)', norm_str):
        bin_idx = 1
    elif re.search(r'(90\s*[-_to\s]\s*100|muc\s*10|bin\s*10|10_|90_100)', norm_str):
        bin_idx = 2

    return round_idx, bin_idx

# ── 2. Quét thư mục chính ──
image_paths = []
count_table = defaultdict(lambda: defaultdict(int))
scanned_file_set = set()

# Xác định thư mục chính chứa 4 lần đo
main_root = None
for p in [Path('/content/drive/MyDrive/wrinkled_RP9_Cropped'), Path('/content/drive/MyDrive/Measure_RP9_Delivery_Cropped')]:
    if p.exists():
        main_root = p
        break

if main_root is None:
    main_root = Path('/content/drive/MyDrive/wrinkled_RP9_Cropped')

print(f'📂 Đang quét thư mục chính: {main_root}')

if main_root.exists():
    for root, dirs, files in os.walk(main_root, followlinks=True):
        for f in files:
            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp')):
                f_path = Path(root) / f
                if str(f_path) not in scanned_file_set:
                    r_idx, b_idx = parse_file_info(f_path)
                    if b_idx is not None and r_idx is not None:
                        image_paths.append((str(f_path), b_idx, r_idx))
                        count_table[ROUNDS[r_idx]][BIN_NAMES[b_idx]] += 1
                        scanned_file_set.add(str(f_path))

# ── 3. TỰ ĐỘNG VÁ LỖI LỐI TẮT CHO "ĐO LẦN 1" ──
# (Trên Google Drive, 'Đo lần 1' dùng Shortcut trỏ về Dataset_Passion_Fruit / Dataset_RP9_Preprocessing)
if sum(count_table['Đo lần 1'].values()) == 0:
    print('⚠️ Phát hiện \"Đo lần 1\" chứa lối tắt (Drive Shortcut). Đang tự động nạp dữ liệu gốc...')
    fallback_candidates = [
        Path('/content/drive/MyDrive/Dataset_Passion_Fruit'),
        Path('/content/drive/MyDrive/Dataset_RP9_Preprocessing'),
        Path('/content/drive/MyDrive/RP9_Crop_Results_V2'),
    ]
    for fb_path in fallback_candidates:
        if fb_path.exists():
            print(f'   -> Đã tìm thấy dữ liệu gốc Đo lần 1 tại: {fb_path}')
            for root, dirs, files in os.walk(fb_path, followlinks=True):
                for f in files:
                    if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp')):
                        f_path = Path(root) / f
                        if str(f_path) not in scanned_file_set:
                            _, b_idx = parse_file_info(f_path)
                            if b_idx is not None:
                                # Gán vào Đo lần 1
                                image_paths.append((str(f_path), b_idx, 0))
                                count_table['Đo lần 1'][BIN_NAMES[b_idx]] += 1
                                scanned_file_set.add(str(f_path))
            break

# ── 4. BÁO CÁO PHÂN PHỐI HOÀN CHỈNH ──
print('\\n' + '='*70)
print('       BÁO CÁO PHÂN PHỐI DATASET HOÀN CHỈNH (4 LẦN ĐO)')
print('='*70)
print(f'{"Ngưỡng Độ Chín":<18}', end='')
for rn in ROUNDS:
    print(f'  {rn:>10}', end='')
print(f'  {"TỔNG CỘNG":>10}')
print('-'*70)

for bn in BIN_NAMES:
    print(f'{bn + " %":<18}', end='')
    row_tot = sum(count_table[rn][bn] for rn in ROUNDS)
    for rn in ROUNDS:
        print(f'  {count_table[rn][bn]:>10}', end='')
    print(f'  {row_tot:>10}')
print('-'*70)
print(f'{"TỔNG LẦN ĐO":<18}', end='')
grand_total = 0
for rn in ROUNDS:
    col_tot = sum(count_table[rn].values())
    print(f'  {col_tot:>10}', end='')
    grand_total += col_tot
print(f'  {grand_total:>10}')
print('='*70)

print(f'\\n🎯 Thu thập thành công TOÀN BỘ: {len(image_paths)} ảnh')
print('⚙️  Chế độ huấn luyện: Multi-Head SOTA (Độ chín 3 classes + Lần đo 4 classes)')

# ── 5. Hiển thị ảnh mẫu đối soát ──
if image_paths:
    print('\\n🖼️ Đang hiển thị ma trận ảnh mẫu (4 Lần đo x 3 Ngưỡng)...')
    fig = plt.figure(figsize=(16, 8))
    gs = gridspec.GridSpec(3, 4, figure=fig)
    shown = set()
    for round_idx, round_name in enumerate(ROUNDS):
        for bin_idx, bin_name in enumerate(BIN_NAMES):
            candidates = [(p, bi, ri) for p, bi, ri in image_paths if bi == bin_idx and ri == round_idx]
            if candidates and (bin_idx, round_idx) not in shown:
                ax = fig.add_subplot(gs[bin_idx, round_idx])
                try:
                    img = Image.open(candidates[0][0]).convert('RGB')
                    ax.imshow(img)
                    ax.set_title(f'{round_name}\\n{bin_name}% ({len(candidates)} ảnh)', fontsize=8, fontweight='bold')
                except Exception as e:
                    ax.text(0.5, 0.5, 'Lỗi đọc ảnh', ha='center')
                ax.axis('off')
                shown.add((bin_idx, round_idx))
    plt.suptitle('Ma Trận Ảnh Mẫu Chanh Dây RP9 (4 Lần Đo x 3 Ngưỡng Độ Chín)', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig('/content/dataset_samples.png', dpi=120, bbox_inches='tight')
    plt.show()

print('✅ Quét toàn bộ 4 lần đo hoàn tất 100%!')
"""

nb['cells'][1]['source'] = cell_1_code

with open(nb_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

print('Updated Cell 1 with 4-round shortcut resolver!')
