import json, sys
sys.stdout.reconfigure(encoding='utf-8')

nb_path = r'd:\NCKH\RP9_EfficientNetV2S_Ripeness_Classification.ipynb'
nb = json.load(open(nb_path, encoding='utf-8'))

# The new recursive crawling code for Cell 1 (index 1)
new_cell_1_code = """# ============================================================
# CELL 0 – Mount Google Drive & Phân Tích Dataset (Đệ Quy 100%)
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

# ── Đường dẫn gốc (thay đổi nếu thư mục lưu ở vị trí khác) ──
DRIVE_ROOT = Path('/content/drive/MyDrive/Measure_RP9_Delivery_Cropped')

# Fallback kiểm tra nếu thư mục nằm trực tiếp trong MyDrive hoặc Shortcut
if not DRIVE_ROOT.exists():
    possible_roots = [
        Path('/content/drive/MyDrive/Measure_RP9_Delivery_Cropped'),
        Path('/content/drive/MyDrive/NCKH/Measure_RP9_Delivery_Cropped'),
        Path('/content/drive/Shareddrives/Measure_RP9_Delivery_Cropped'),
    ]
    for pr in possible_roots:
        if pr.exists():
            DRIVE_ROOT = pr
            print(f'[INFO] Đã tìm thấy thư mục tại: {DRIVE_ROOT}')
            break

print(f'Thư mục gốc đang quét: {DRIVE_ROOT}')

# ── Hàm chuẩn hóa chuỗi để nhận diện tên thư mục con linh hoạt ──
def normalize_text(text):
    text = unicodedata.normalize('NFKD', text)
    text = ''.join(c for c in text if not unicodedata.combining(c))
    return text.lower().strip()

ROUNDS    = ['Đo lần 1', 'Đo lần 2', 'Đo lần 3', 'Đo lần 4']
BIN_NAMES = ['70-80', '80-90', '90-100']

# Mapping patterns
def extract_round_and_bin(file_path, root_path):
    try:
        rel_parts = file_path.relative_to(root_path).parts
    except Exception:
        rel_parts = file_path.parts
        
    norm_parts = [normalize_text(p) for p in rel_parts]
    full_norm_str = ' / '.join(norm_parts)
    
    # 1. Xác định Lần đo (Round)
    round_idx = None
    if re.search(r'(do\s*lan\s*1|lan\s*1|round\s*1)', full_norm_str):
        round_idx = 0
    elif re.search(r'(do\s*lan\s*2|lan\s*2|round\s*2)', full_norm_str):
        round_idx = 1
    elif re.search(r'(do\s*lan\s*3|lan\s*3|round\s*3)', full_norm_str):
        round_idx = 2
    elif re.search(r'(do\s*lan\s*4|lan\s*4|round\s*4)', full_norm_str):
        round_idx = 3

    # 2. Xác định Ngưỡng độ chín (Bin)
    bin_idx = None
    if re.search(r'70\s*[-_]\s*80', full_norm_str):
        bin_idx = 0
    elif re.search(r'80\s*[-_]\s*90', full_norm_str):
        bin_idx = 1
    elif re.search(r'90\s*[-_]\s*100', full_norm_str):
        bin_idx = 2

    return round_idx, bin_idx

# ── QUÉT TOÀN BỘ CÂY THƯ MỤC BẰNG OS.WALK (ĐỆ QUY 100%) ──
image_paths = []
count_table = defaultdict(lambda: defaultdict(int))
skipped_files = []

for root, dirs, files in os.walk(DRIVE_ROOT):
    for f in files:
        f_lower = f.lower()
        if f_lower.endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp')):
            f_path = Path(root) / f
            r_idx, b_idx = extract_round_and_bin(f_path, DRIVE_ROOT)
            
            if r_idx is not None and b_idx is not None:
                image_paths.append((str(f_path), b_idx, r_idx))
                count_table[ROUNDS[r_idx]][BIN_NAMES[b_idx]] += 1
            else:
                skipped_files.append((str(f_path), r_idx, b_idx))

# ── Báo Cáo Phân Phối ──
print('\\n' + '='*65)
print('       DATASET RECURSIVE SCAN REPORT (TỔNG HỢP TOÀN BỘ THƯ MỤC)')
print('='*65)
print(f'{"Ngưỡng / Lần đo":<18}', end='')
for rn in ROUNDS:
    print(f'  {rn:>10}', end='')
print(f'  {"TỔNG CỘNG":>10}')
print('-'*65)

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
print('-'*65)
print(f'{"TỔNG LẦN ĐO":<18}', end='')
grand_total = 0
for rn in ROUNDS:
    col_tot = sum(count_table[rn].values())
    print(f'  {col_tot:>10}', end='')
    grand_total += col_tot
print(f'  {grand_total:>10}')
print('='*65)
print(f'🎯 Tổng số ảnh thu thập được: {grand_total} ảnh')
if skipped_files:
    print(f'⚠️ Số file ảnh bỏ qua do không khớp nhãn 70-100%: {len(skipped_files)}')

# ── Hiển thị sample ảnh từ mỗi class/lần đo ──
if image_paths:
    print('\\n🖼️ Đang hiển thị ảnh mẫu từ từng nhóm...')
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
                    ax.set_title(f'{round_name}\\n{bin_name}% ({len(candidates)} ảnh)', fontsize=9, fontweight='bold')
                except Exception as e:
                    ax.text(0.5, 0.5, 'Lỗi đọc ảnh', ha='center')
                ax.axis('off')
                shown.add((bin_idx, round_idx))
    plt.suptitle('Ảnh Mẫu Phân Loại Theo Độ Chín & Lần Đo (Quét Đệ Quy)', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig('/content/dataset_samples.png', dpi=120, bbox_inches='tight')
    plt.show()

print('✅ Quét đệ quy và chuẩn bị dữ liệu hoàn tất 100%!')
"""

# Replace source in cell index 1
nb['cells'][1]['source'] = new_cell_1_code

with open(nb_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

print('Updated Cell 1 with recursive scan successfully!')
