import json, sys
sys.stdout.reconfigure(encoding='utf-8')

nb_path = r'd:\NCKH\RP9_EfficientNetV2S_Ripeness_Classification.ipynb'
nb = json.load(open(nb_path, encoding='utf-8'))

# The new robust Cell 1 code
new_cell_1_code = """# ============================================================
# CELL 0 – Mount Google Drive & Phân Tích Dataset (Tự Động & Thích Ứng)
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

# ── Cấu hình đường dẫn thư mục gốc ──
# Bạn có thể chỉnh đường dẫn này tới bất kỳ thư mục nào chứa ảnh trên Drive
DRIVE_ROOT = Path('/content/drive/MyDrive/Dataset_RP9_Preprocessing')

# Tự động tìm kiếm nếu thư mục nằm ở vị trí khác
if not DRIVE_ROOT.exists():
    candidates = [
        Path('/content/drive/MyDrive/Dataset_RP9_Preprocessing'),
        Path('/content/drive/MyDrive/Measure_RP9_Delivery_Cropped'),
        Path('/content/drive/MyDrive/RP9_Crop_Results_V2'),
        Path('/content/drive/MyDrive/NCKH/Measure_RP9_Delivery_Cropped'),
    ]
    for c in candidates:
        if c.exists():
            DRIVE_ROOT = c
            break

print(f'📂 Thư mục gốc đang quét: {DRIVE_ROOT}')

# ── Chuẩn hóa chuỗi (Bỏ dấu tiếng Việt, chữ thường) ──
def normalize_text(text):
    text = unicodedata.normalize('NFKD', text)
    text = ''.join(c for c in text if not unicodedata.combining(c))
    return text.lower().strip()

ROUNDS    = ['Đo lần 1', 'Đo lần 2', 'Đo lần 3', 'Đo lần 4']
BIN_NAMES = ['70-80', '80-90', '90-100']

def extract_round_and_bin(file_path):
    \"\"\"Trích xuất thông tin Lần đo và Ngưỡng độ chín từ đường dẫn file.\"\"\"
    norm_str = normalize_text(str(file_path)).replace('\\\\', '/')
    
    # 1. Xác định Lần đo (Round)
    round_idx = 0  # Mặc định là Lần 1 nếu thư mục không chia theo lần đo
    if re.search(r'(do\s*lan\s*1|lan\s*1|round\s*1|day\s*1|dot\s*1|lan_1|do_lan_1|_l1|_r1)', norm_str):
        round_idx = 0
    elif re.search(r'(do\s*lan\s*2|lan\s*2|round\s*2|day\s*2|dot\s*2|lan_2|do_lan_2|_l2|_r2)', norm_str):
        round_idx = 1
    elif re.search(r'(do\s*lan\s*3|lan\s*3|round\s*3|day\s*3|dot\s*3|lan_3|do_lan_3|_l3|_r3)', norm_str):
        round_idx = 2
    elif re.search(r'(do\s*lan\s*4|lan\s*4|round\s*4|day\s*4|dot\s*4|lan_4|do_lan_4|_l4|_r4)', norm_str):
        round_idx = 3

    # 2. Xác định Ngưỡng độ chín (Chỉ lấy 70-80, 80-90, 90-100)
    bin_idx = None
    if re.search(r'(70\s*[-_to\s]\s*80|muc\s*8|bin\s*8|08_|70_80)', norm_str):
        bin_idx = 0
    elif re.search(r'(80\s*[-_to\s]\s*90|muc\s*9|bin\s*9|09_|80_90)', norm_str):
        bin_idx = 1
    elif re.search(r'(90\s*[-_to\s]\s*100|muc\s*10|bin\s*10|10_|90_100)', norm_str):
        bin_idx = 2

    return round_idx, bin_idx

# ── QUÉT TOÀN BỘ CÂY THƯ MỤC ──
image_paths = []
count_table = defaultdict(lambda: defaultdict(int))
skipped_sample_paths = []
all_found_dirs = set()
total_scanned_files = 0

for root, dirs, files in os.walk(DRIVE_ROOT):
    for d in dirs:
        all_found_dirs.add(d)
    for f in files:
        f_lower = f.lower()
        if f_lower.endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp')):
            total_scanned_files += 1
            f_path = Path(root) / f
            r_idx, b_idx = extract_round_and_bin(f_path)
            
            if b_idx is not None:
                image_paths.append((str(f_path), b_idx, r_idx))
                count_table[ROUNDS[r_idx]][BIN_NAMES[b_idx]] += 1
            else:
                if len(skipped_sample_paths) < 5:
                    skipped_sample_paths.append(str(f_path))

# ── BÁO CÁO KẾT QUẢ QUÉT ──
print('\\n' + '='*68)
print('       BÁO CÁO PHÂN PHỐI DATASET (NGƯỠNG 70 - 100%)')
print('='*68)
print(f'{"Ngưỡng Độ Chín":<18}', end='')
for rn in ROUNDS:
    print(f'  {rn:>10}', end='')
print(f'  {"TỔNG CỘNG":>10}')
print('-'*68)

class_totals = defaultdict(int)
for b_idx, bn in enumerate(BIN_NAMES):
    print(f'{bn + " %":<18}', end='')
    row_total = 0
    for rn in ROUNDS:
        cnt = count_table[rn][bn]
        print(f'  {cnt:>10}', end='')
        row_total += cnt
        class_totals[bn] += cnt
    print(f'  {row_total:>10}')
print('-'*68)
print(f'{"TỔNG LẦN ĐO":<18}', end='')
grand_total = 0
for rn in ROUNDS:
    col_tot = sum(count_table[rn].values())
    print(f'  {col_tot:>10}', end='')
    grand_total += col_tot
print(f'  {grand_total:>10}')
print('='*68)

print(f'\\n🎯 Tổng số ảnh thu thập được cho ngưỡng 70-100%: {grand_total} / {total_scanned_files} ảnh')
print(f'   - 70-80%:  {class_totals[\"70-80\"]} ảnh')
print(f'   - 80-90%:  {class_totals[\"80-90\"]} ảnh')
print(f'   - 90-100%: {class_totals[\"90-100\"]} ảnh')

# Hiển thị các thư mục con tìm thấy để đối soát
sample_dirs = sorted(list(all_found_dirs))[:15]
print(f'\\n📁 Các thư mục con tìm thấy ({len(all_found_dirs)} thư mục): {sample_dirs}')

# ── Hiển thị sample ảnh trực quan ──
if image_paths:
    print('\\n🖼️ Đang hiển thị ảnh mẫu từ từng nhóm...')
    fig = plt.figure(figsize=(16, 6))
    gs = gridspec.GridSpec(len(BIN_NAMES), len(ROUNDS), figure=fig)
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
    plt.suptitle('Ảnh Mẫu Phân Loại Theo Độ Chín (70-100%) & Lần Đo', fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig('/content/dataset_samples.png', dpi=120, bbox_inches='tight')
    plt.show()

print('\\n✅ Chuẩn bị dữ liệu hoàn tất! Sẵn sàng cho các bước tiếp theo.')
"""

# Replace source in cell index 1
nb['cells'][1]['source'] = new_cell_1_code

with open(nb_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

print('Updated Cell 1 in RP9_EfficientNetV2S_Ripeness_Classification.ipynb successfully!')
