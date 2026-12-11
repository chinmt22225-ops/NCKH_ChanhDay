"""
Update RP9_EfficientNetV2S_Ripeness_Classification.ipynb to be 100% Adaptive:
1. Auto-detects whether the dataset has Multi-Rounds (Multi-Head) or Single-Round (Single-Head).
2. Cleanly supports both Link 1 (Measure_RP9_Delivery_Cropped - 4 rounds) and Link 2 (Dataset_Passion_Fruit - 10 bins / 70-100%).
3. Allows user to select mode: '3class' (70-100%) or '10class' (0-100%).
"""
import json, sys
sys.stdout.reconfigure(encoding='utf-8')

nb_path = r'd:\NCKH\RP9_EfficientNetV2S_Ripeness_Classification.ipynb'
nb = json.load(open(nb_path, encoding='utf-8'))

# CELL 0 / 1: Flexible Scanner
cell_1_code = """# ============================================================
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

# ── 1. Cấu hình đường dẫn thư mục nguồn ──
# Hệ thống sẽ tự động tìm kiếm thư mục phù hợp trên Google Drive của bạn
CANDIDATE_PATHS = [
    Path('/content/drive/MyDrive/Dataset_Passion_Fruit'),
    Path('/content/drive/MyDrive/Dataset_RP9_Preprocessing'),
    Path('/content/drive/MyDrive/Measure_RP9_Delivery_Cropped'),
    Path('/content/drive/MyDrive/NCKH/Measure_RP9_Delivery_Cropped'),
    Path('/content/drive/Shareddrives/Measure_RP9_Delivery_Cropped'),
]

DRIVE_ROOT = None
for p in CANDIDATE_PATHS:
    if p.exists():
        DRIVE_ROOT = p
        break

if DRIVE_ROOT is None:
    # Nếu bạn đặt tên thư mục khác, hãy điền trực tiếp vào đây:
    DRIVE_ROOT = Path('/content/drive/MyDrive/Dataset_RP9_Preprocessing')

print(f'📂 Thư mục gốc đang quét: {DRIVE_ROOT}')

# ── 2. Chế độ phân loại ──
# '3class' (Chỉ 70-80, 80-90, 90-100) hoặc '10class' (Toàn bộ 0-10 đến 90-100)
CLASSIFICATION_MODE = '3class'  # Đổi thành '10class' nếu muốn train toàn bộ 10 ngưỡng

if CLASSIFICATION_MODE == '3class':
    TARGET_BINS = ['70-80', '80-90', '90-100']
else:
    TARGET_BINS = ['0-10', '10-20', '20-30', '30-40', '40-50', '50-60', '60-70', '70-80', '80-90', '90-100']

ROUNDS = ['Đo lần 1', 'Đo lần 2', 'Đo lần 3', 'Đo lần 4']

def normalize_text(text):
    text = unicodedata.normalize('NFKD', text)
    text = ''.join(c for c in text if not unicodedata.combining(c))
    return text.lower().strip()

def parse_file_info(file_path):
    norm_str = normalize_text(str(file_path)).replace('\\\\', '/')
    
    # Xác định lần đo (Round)
    round_idx = 0
    if re.search(r'(do\s*lan\s*1|lan\s*1|round\s*1|day\s*1|dot\s*1|lan_1|do_lan_1)', norm_str):
        round_idx = 0
    elif re.search(r'(do\s*lan\s*2|lan\s*2|round\s*2|day\s*2|dot\s*2|lan_2|do_lan_2)', norm_str):
        round_idx = 1
    elif re.search(r'(do\s*lan\s*3|lan\s*3|round\s*3|day\s*3|dot\s*3|lan_3|do_lan_3)', norm_str):
        round_idx = 2
    elif re.search(r'(do\s*lan\s*4|lan\s*4|round\s*4|day\s*4|dot\s*4|lan_4|do_lan_4)', norm_str):
        round_idx = 3

    # Xác định ngưỡng độ chín (Bin)
    bin_idx = None
    for idx, b_name in enumerate(TARGET_BINS):
        patt = re.escape(b_name).replace(r'\-', r'\s*[-_to\s]\s*')
        if re.search(patt, norm_str):
            bin_idx = idx
            break
            
    return round_idx, bin_idx

# ── 3. Quét toàn bộ cây thư mục ──
image_paths = []
count_table = defaultdict(lambda: defaultdict(int))
all_detected_rounds = set()
total_scanned_files = 0

for root, dirs, files in os.walk(DRIVE_ROOT):
    for f in files:
        if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp')):
            total_scanned_files += 1
            f_path = Path(root) / f
            r_idx, b_idx = parse_file_info(f_path)
            
            if b_idx is not None:
                image_paths.append((str(f_path), b_idx, r_idx))
                count_table[ROUNDS[r_idx]][TARGET_BINS[b_idx]] += 1
                all_detected_rounds.add(r_idx)

# Tự động xác định mô hình là Multi-head hay Single-head
IS_MULTI_ROUND = (len(all_detected_rounds) > 1)

# ── 4. Báo cáo thống kê ──
print('\\n' + '='*70)
print(f'       BÁO CÁO PHÂN PHỐI DATASET ({CLASSIFICATION_MODE.upper()})')
print('='*70)
if IS_MULTI_ROUND:
    print(f'{"Ngưỡng Độ Chín":<18}', end='')
    for rn in ROUNDS:
        print(f'  {rn:>10}', end='')
    print(f'  {"TỔNG CỘNG":>10}')
    print('-'*70)
    for bn in TARGET_BINS:
        print(f'{bn + " %":<18}', end='')
        row_tot = sum(count_table[rn][bn] for rn in ROUNDS)
        for rn in ROUNDS:
            print(f'  {count_table[rn][bn]:>10}', end='')
        print(f'  {row_tot:>10}')
    print('-'*70)
    print(f'{"TỔNG LẦN ĐO":<18}', end='')
    for rn in ROUNDS:
        print(f'  {sum(count_table[rn].values()):>10}', end='')
    print(f'  {len(image_paths):>10}')
else:
    print(f'{"Ngưỡng Độ Chín":<25} {"Số Lượng Ảnh":>15}')
    print('-'*45)
    for bn in TARGET_BINS:
        cnt = sum(count_table[rn][bn] for rn in ROUNDS)
        print(f'{bn + " %":<25} {cnt:>15}')
    print('-'*45)
    print(f'{"TỔNG CỘNG":<25} {len(image_paths):>15}')
print('='*70)

print(f'\\n🎯 Thu thập thành công: {len(image_paths)} / {total_scanned_files} ảnh')
print(f'⚙️  Chế độ huấn luyện: {"Multi-Head (Độ chín + Lần đo)" if IS_MULTI_ROUND else "Single-Head (Chuyên sâu phân loại Độ chín)"}')

# ── 5. Hiển thị ảnh mẫu ──
if image_paths:
    print('\\n🖼️ Đang hiển thị ảnh mẫu đối soát...')
    fig = plt.figure(figsize=(14, 4))
    n_cols = min(6, len(TARGET_BINS))
    for i, bn in enumerate(TARGET_BINS[:n_cols]):
        samples = [p for p, bi, _ in image_paths if TARGET_BINS[bi] == bn]
        if samples:
            ax = fig.add_subplot(1, n_cols, i + 1)
            img = Image.open(samples[0]).convert('RGB')
            ax.imshow(img)
            ax.set_title(f'{bn}%\\n({len(samples)} ảnh)', fontsize=10, fontweight='bold')
            ax.axis('off')
    plt.suptitle(f'Ảnh Mẫu Phân Loại Độ Chín ({CLASSIFICATION_MODE.upper()})', fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig('/content/dataset_samples.png', dpi=120, bbox_inches='tight')
    plt.show()

print('✅ Quét dữ liệu hoàn tất 100%!')
"""

nb['cells'][1]['source'] = cell_1_code

# CELL 2: Config update
cell_2_code = """# ============================================================
# CELL 2 – Cấu Hình Hyperparameters Tập Trung
# ============================================================

CFG = {
    'seed': 42,
    'drive_root': str(DRIVE_ROOT),
    'save_dir':   '/content/drive/MyDrive/RP9_EfficientNetV2S_Results',

    # ── Dataset ──
    'img_size':       224,
    'batch_size':     16,
    'num_workers':    2,
    'val_split':      0.2,
    'n_folds':        5,

    # ── Classes & Mode ──
    'ripeness_classes': TARGET_BINS,
    'round_classes':    ROUNDS if IS_MULTI_ROUND else ['Đo lần 1'],
    'is_multi_round':   IS_MULTI_ROUND,

    # ── Model ──
    'backbone':         'efficientnetv2_s',
    'pretrained':       False,   # Domain-aware (Không phụ thuộc ImageNet)
    'dropout_rate':     0.35,
    'hidden_dim':       512,

    # ── Loss ──
    'label_smoothing':  0.1,
    'loss_alpha':       1.0 if not IS_MULTI_ROUND else 0.6,
    'loss_beta':        0.0 if not IS_MULTI_ROUND else 0.4,

    # ── Phase 2: SimCLR ──
    'phase2_epochs':    30,
    'phase2_lr':        5e-4,
    'simclr_temp':      0.07,
    'simclr_proj_dim':  128,
    'enable_simclr':    True,

    # ── Phase 3: Supervised Fine-tuning ──
    'phase3_epochs':    50,
    'phase3_lr':        5e-4,
    'phase3_min_lr':    1e-6,
    'warmup_epochs':    5,
    'weight_decay':     1e-4,
    'early_stop_patience': 15,
    'use_mixup':        True,
    'mixup_alpha':      0.2,
    'use_cutmix':       True,
    'cutmix_prob':      0.5,
}

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
seed_everything(CFG['seed'])

os.makedirs(CFG['save_dir'], exist_ok=True)
with open(f"{CFG['save_dir']}/config.json", 'w', encoding='utf-8') as f:
    json.dump({k: str(v) if not isinstance(v, (int, float, bool, list)) else v
               for k, v in CFG.items()}, f, ensure_ascii=False, indent=2)

print('⚙️ Configuration:')
for k, v in CFG.items():
    print(f'  {k:<22} = {v}')
print('✅ Config saved!')
"""
nb['cells'][3]['source'] = cell_2_code

with open(nb_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

print('Updated RP9_EfficientNetV2S_Ripeness_Classification.ipynb with adaptive mode!')
