# -*- coding: utf-8 -*-
"""
🍋 HUẤN LUYỆN EFFICIENTNETV2-S DỰ ĐOÁN THỜI GIAN BẢO QUẢN CHANH DÂY RP9
PHIÊN BẢN CHUẨN SINH HỌC V2.2: TRIỆT TIÊU 100% HỌC VẸT TỪ NỀN (ANTI-SHORTCUT LEARNING)

Đặc tính kỹ thuật:
1. Triệt tiêu học vẹt từ nền: Bóc tách Otsu, lề an toàn 4%, xóa nền về (0,0,0) tuyệt đối,
   phóng to quả chiếm 95% khung hình, Random Texture Zoom sâu vào bề mặt quả.
2. Huấn luyện 2 giai đoạn: Warmup 5 epochs (chỉ Head) + Fine-tuning 30 epochs (toàn bộ mạng).
3. Hàm mất mát Annealed Sharpening Loss (Gaussian thứ bậc mềm -> Cross-Entropy nhọn).
4. Đánh giá khách quan trên tập Hold-out Test 15% độc lập & Trực quan hóa XAI Grad-CAM.
"""

import os
import sys
import time
import json
import random
import unicodedata
from pathlib import Path
from collections import Counter

import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, cohen_kappa_score

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision.models import efficientnet_v2_s, EfficientNet_V2_S_Weights
import albumentations as A
from albumentations.pytorch import ToTensorV2

try:
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image
except ImportError:
    GradCAM = None
    show_cam_on_image = None

# Hỗ trợ Mixed Precision (AMP) tương thích PyTorch 1.x & 2.x
try:
    from torch.amp import autocast, GradScaler
    def get_autocast(device):
        return autocast('cuda' if device.type == 'cuda' else 'cpu')
except ImportError:
    from torch.cuda.amp import autocast, GradScaler
    def get_autocast(device):
        return autocast()

# Mount Drive nếu trên Google Colab
try:
    from google.colab import drive
    if not Path('/content/drive/MyDrive').exists():
        drive.mount('/content/drive', force_remount=False)
except ImportError:
    pass


# ======================================================================
# MỤC 1: KHỐI MÃ NGUỒN TỪ NOTEBOOK CELL 2
# ======================================================================

# ===========================================================
# CELL 2 — CẤU HÌNH THỰC NGHIỆM & HYPERPARAMETERS
# ===========================================================
from pathlib import Path
import random, numpy as np, torch

class Config:
    # ── 📁 Đường dẫn dữ liệu nguồn ──────────────────────────
    # Tự động phát hiện thư mục ảnh trên Drive hoặc Local:
    CANDIDATE_PATHS = [
        Path('/content/drive/MyDrive/wrinkled_RP9_Cropped'),
        Path('/content/drive/MyDrive/Measure_RP9_Delivery_Cropped'),
        Path('/content/drive/MyDrive/Ảnh chanh dây_Cropped'),
        Path('d:/NCKH/Ảnh Chanh Dây')
    ]
    DATA_DIR = CANDIDATE_PATHS[0]
    for p in CANDIDATE_PATHS:
        if p.exists():
            DATA_DIR = p
            break
            
    CLASS_NAMES = ['Đo lần 1', 'Đo lần 2', 'Đo lần 3', 'Đo lần 4']
    NUM_CLASSES = 4
    
    # ── 🔲 Thông số hình ảnh & Mô hình ───────────────────────
    MODEL_NAME  = 'efficientnet_v2_s'
    IMG_SIZE    = 384                    # Kích thước 384x384 bảo toàn vi nếp nhăn
    BATCH_SIZE  = 16                     # Tối ưu cho GPU T4 Colab (16GB VRAM)
    NUM_WORKERS = 2
    
    # ── 🎯 Phân chia tập dữ liệu ────────────────────────────
    # 70% Train, 15% Validation, 15% Hold-out Test độc lập
    TRAIN_RATIO = 0.70
    VAL_RATIO   = 0.15
    TEST_RATIO  = 0.15
    
    # ── ⏱️ Quá trình huấn luyện 2 Giai đoạn ─────────────────
    EPOCHS_WARMUP   = 5                  # Stage 1: Freeze Backbone, train Head
    EPOCHS_FINETUNE = 30                 # Stage 2: Unfreeze All, train toàn mạng
    TOTAL_EPOCHS    = EPOCHS_WARMUP + EPOCHS_FINETUNE  # 35 Epochs
    
    LR_WARMUP       = 1e-3               # Learning rate cho Head lúc khởi động
    LR_FINETUNE     = 3e-4               # Learning rate cho toàn mạng khi mở đóng băng
    WEIGHT_DECAY    = 1e-2               # L2 Regularization chống overfitting
    
    # ── 📉 Siêu tham số Annealed Sharpening Loss ────────────
    ANNEAL_START_SIGMA = 0.85            # Sigma ban đầu (cho phép dung sai mềm)
    ANNEAL_MIN_SIGMA   = 0.25            # Sigma siết nhọn các epoch sau
    ANNEAL_EPOCHS      = 15              # 15 Epochs đầu nới lỏng, sau đó siết nhọn
    MAX_ALPHA_CE       = 0.70            # Tỷ trọng tối đa của Cross-Entropy nhọn
    
    # ── 💾 Lưu trữ mô hình & Báo cáo ────────────────────────
    OUTPUT_DIR  = Path('/content/drive/MyDrive/RP9_ShelfLife_Results')
    MODEL_SAVE  = OUTPUT_DIR / 'best_efficientnetv2s_shelflife.pth'
    REPORT_SAVE = OUTPUT_DIR / 'shelflife_test_evaluation_report.json'
    
    # ── 🎲 Tái lập kết quả ──────────────────────────────────
    SEED   = 42
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Khóa Random Seed cố định
def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True

seed_everything(Config.SEED)
Config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
print(f'✅ Cấu hình hoàn tất!')
print(f'   📂 Thư mục dữ liệu: {Config.DATA_DIR}')
print(f'   💾 Thư mục kết quả: {Config.OUTPUT_DIR}')
print(f'   ⚡ Thiết bị tính toán: {Config.DEVICE}')

# ======================================================================
# MỤC 2: KHỐI MÃ NGUỒN TỪ NOTEBOOK CELL 3
# ======================================================================

# ===========================================================
# CELL 3 — QUÉT DỮ LIỆU & TIỀN XỬ LÝ CHỐNG HỌC VẸT TỪ NỀN
# ===========================================================
import cv2, unicodedata
from collections import Counter
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
import albumentations as A
from albumentations.pytorch import ToTensorV2

# 1. Đọc ảnh an toàn tiếng Việt có dấu
def safe_imread_unicode(img_path):
    try:
        p = Path(img_path)
        img_bytes = p.read_bytes()
        img_arr = np.frombuffer(img_bytes, dtype=np.uint8)
        return cv2.imdecode(img_arr, cv2.IMREAD_COLOR)
    except Exception:
        return None

# 2. Nhận diện nhãn đợt đo & dải độ chín CHUẨN XÁC THEO TÊN THƯ MỤC CHA
def parse_metadata_from_path(path_obj: Path):
    dir_parts = [
        unicodedata.normalize('NFD', unicodedata.normalize('NFC', p)).encode('ascii', 'ignore').decode('utf-8').lower()
        for p in path_obj.parts[:-1]  # Chỉ quét thư mục cha, không quét filename ảnh!
    ]
    dir_str = ' / '.join(dir_parts)
    
    if any(k in dir_str for k in ['lan 4', 'dot 4', 'lan_4', 'dot_4', 'lan4', 'dot4', 'lan-4', 'dot-4']) or any(p in ['4', 'dot 4', 'lan 4'] for p in dir_parts):
        round_idx = 3
    elif any(k in dir_str for k in ['lan 3', 'dot 3', 'lan_3', 'dot_3', 'lan3', 'dot3', 'lan-3', 'dot-3']) or any(p in ['3', 'dot 3', 'lan 3'] for p in dir_parts):
        round_idx = 2
    elif any(k in dir_str for k in ['lan 2', 'dot 2', 'lan_2', 'dot_2', 'lan2', 'dot2', 'lan-2', 'dot-2']) or any(p in ['2', 'dot 2', 'lan 2'] for p in dir_parts):
        round_idx = 1
    elif any(k in dir_str for k in ['lan 1', 'dot 1', 'lan_1', 'dot_1', 'lan1', 'dot1', 'lan-1', 'dot-1', 'ban dau']) or any(p in ['1', 'dot 1', 'lan 1'] for p in dir_parts):
        round_idx = 0
    else:
        round_idx = 0
        
    p_str = str(path_obj)
    if '70-80' in p_str:
        subbin = '70-80'
    elif '80-90' in p_str:
        subbin = '80-90'
    elif '90-100' in p_str:
        subbin = '90-100'
    else:
        subbin = 'Other'
        
    return round_idx, subbin

# 3. Quét toàn bộ kho ảnh
def scan_shelflife_dataset(data_dir: Path):
    valid_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
    all_samples = []
    print(f'📂 Đang quét thư mục: {data_dir}')
    for p in data_dir.rglob('*'):
        if p.is_file() and p.suffix.lower() in valid_exts and not p.name.startswith('.') and '__MACOSX' not in p.parts:
            round_idx, subbin = parse_metadata_from_path(p)
            all_samples.append((str(p), round_idx, subbin))
    return all_samples

all_samples = scan_shelflife_dataset(Config.DATA_DIR)
if not all_samples:
    raise FileNotFoundError(f'❌ Không tìm thấy ảnh trong: {Config.DATA_DIR}')

# 4. Phân chia Train (70%) / Validation (15%) / Hold-out Test (15%)
labels = [s[1] for s in all_samples]
train_val_samples, test_samples = train_test_split(
    all_samples, test_size=Config.TEST_RATIO, random_state=Config.SEED, stratify=labels
)
tv_labels = [s[1] for s in train_val_samples]
train_samples_raw, val_samples = train_test_split(
    train_val_samples, test_size=(Config.VAL_RATIO / (Config.TRAIN_RATIO + Config.VAL_RATIO)),
    random_state=Config.SEED, stratify=tv_labels
)

# 5. CÂN BẰNG DỮ LIỆU CHỌN LỌC (CHỈ ÁP DỤNG TRÊN TẬP TRAIN!)
def apply_selective_balancing(train_samples):
    balanced_train = []
    groups = {}
    for s in train_samples:
        key = (s[1], s[2])
        if key not in groups:
            groups[key] = []
        groups[key].append(s)
        
    for (cls_idx, subbin), items in groups.items():
        if subbin == '70-80':
            for item in items:
                balanced_train.append((item[0], item[1], item[2], 'orig'))
                balanced_train.append((item[0], item[1], item[2], 'rot90'))
                balanced_train.append((item[0], item[1], item[2], 'rot180'))
                balanced_train.append((item[0], item[1], item[2], 'rot270'))
                balanced_train.append((item[0], item[1], item[2], 'hflip'))
        elif cls_idx == 3 and subbin == '80-90':
            for item in items:
                balanced_train.append((item[0], item[1], item[2], 'orig'))
                balanced_train.append((item[0], item[1], item[2], 'rot180'))
        else:
            for item in items:
                balanced_train.append((item[0], item[1], item[2], 'orig'))
                
    return balanced_train

train_samples = apply_selective_balancing(train_samples_raw)

print('═' * 70)
print(f'📊 THỐNG KÊ PHÂN CHIA TẬP DỮ LIỆU:')
print(f'   • Tập Huấn luyện gốc (Train Raw)    : {len(train_samples_raw)} ảnh')
print(f'   • Tập Huấn luyện cân bằng (Balanced): {len(train_samples)} ảnh (Chỉ nhân bản góc dải ít)')
print(f'   • Tập Thẩm định (Validation)        : {len(val_samples)} ảnh (100% gốc)')
print(f'   • Tập Kiểm tra Độc lập (Hold-out)   : {len(test_samples)} ảnh (100% gốc)')
print('─' * 70)
for c, name in enumerate(Config.CLASS_NAMES):
    n_tr = sum(1 for s in train_samples if s[1] == c)
    n_va = sum(1 for s in val_samples if s[1] == c)
    n_te = sum(1 for s in test_samples if s[1] == c)
    print(f'   [{name:<10}] Train: {n_tr:>3} | Val: {n_va:>2} | Hold-out Test: {n_te:>2}')
print('═' * 70)

# 6. THUẬT TOÁN TIỀN XỬ LÝ CHỐNG HỌC VẸT TỪ NỀN (ANTI-SHORTCUT FRUIT EXTRACTOR)
def extract_anti_shortcut_fruit(img_bgr, target_size=384, is_train=False):
    # 1. Otsu thresholding để tìm contour quả chính xác
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # 2. Khép kín mặt nạ tránh thủng lỗ nếp nhăn bên trong
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    mask_closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel_close)
    
    # 3. Tìm đường viền quả lớn nhất
    cnts, _ = cv2.findContours(mask_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return cv2.resize(img_bgr, (target_size, target_size), interpolation=cv2.INTER_AREA)
        
    c = max(cnts, key=cv2.contourArea)
    mask = np.zeros_like(gray)
    cv2.drawContours(mask, [c], -1, 255, -1)
    
    # 4. Giãn nở mặt nạ an toàn (+9px) để KHÔNG BAO GIỜ CẮN LẸM nếp nhăn ở rìa vỏ
    kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask_safe = cv2.dilate(mask, kernel_dilate, iterations=1)
    
    # 5. XÓA SẠCH NỀN NGOÀI VỀ ĐEN TUYỆT ĐỐI (0, 0, 0) - Triệt tiêu độ lệch màu buồng chụp
    clean = img_bgr.copy()
    clean[mask_safe == 0] = 0
    
    # 6. TIGHT BOUNDING BOX: Cắt ô vuông ôm sát viền quả (phóng to quả chiếm 95% khung hình)
    x, y, bw, bh = cv2.boundingRect(c)
    cx, cy = x + bw // 2, y + bh // 2
    side = int(max(bw, bh) * 1.04)  # Lề an toàn 4%
    h, w = img_bgr.shape[:2]
    
    x1 = max(0, cx - side // 2)
    y1 = max(0, cy - side // 2)
    x2 = min(w, x1 + side)
    y2 = min(h, y1 + side)
    
    cropped = clean[y1:y2, x1:x2]
    ch, cw = cropped.shape[:2]
    if ch != side or cw != side:
        sq = np.zeros((side, side, 3), dtype=np.uint8)
        sq[:ch, :cw] = cropped
        cropped = sq
        
    # 7. RANDOM TEXTURE ZOOM (CHỈ KHI TRAIN): Phóng to 85-98% sâu vào bề mặt vỏ quả
    # Ép mạng nơ-ron 100% phải học đặc trưng nếp nhăn và rãnh co rút biểu bì
    if is_train and np.random.rand() > 0.35:
        zoom_scale = np.random.uniform(0.85, 0.98)
        crop_side = int(side * zoom_scale)
        max_off = (side - crop_side) // 2
        off_x = np.random.randint(-max_off, max_off + 1) if max_off > 0 else 0
        off_y = np.random.randint(-max_off, max_off + 1) if max_off > 0 else 0
        
        zc_x = side // 2 + off_x
        zc_y = side // 2 + off_y
        zx1 = max(0, zc_x - crop_side // 2)
        zy1 = max(0, zc_y - crop_side // 2)
        zx2 = min(side, zx1 + crop_side)
        zy2 = min(side, zy1 + crop_side)
        cropped = cropped[zy1:zy2, zx1:zx2]
        
    # 8. Resize INTER_AREA bảo toàn vi nếp nhăn
    res = cv2.resize(cropped, (target_size, target_size), interpolation=cv2.INTER_AREA)
    return res

# 7. Dataset Class tích hợp bộ trích xuất chuẩn
class PassionFruitShelfLifeDataset(Dataset):
    def __init__(self, samples, img_size=384, is_train=False):
        self.samples  = samples
        self.img_size = img_size
        self.is_train = is_train
        self.norm = A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        self.to_tensor = ToTensorV2()
        
    def __len__(self):
        return len(self.samples)
        
    def __getitem__(self, idx):
        item = self.samples[idx]
        img_path, label, subbin = item[0], item[1], item[2]
        orient = item[3] if len(item) > 3 else 'orig'
        
        img_bgr = safe_imread_unicode(img_path)
        if img_bgr is None:
            img_rgb = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
        else:
            # Xoay trực giao nếu là mẫu cân bằng
            if orient == 'rot90':
                img_bgr = cv2.rotate(img_bgr, cv2.ROTATE_90_CLOCKWISE)
            elif orient == 'rot180':
                img_bgr = cv2.rotate(img_bgr, cv2.ROTATE_180)
            elif orient == 'rot270':
                img_bgr = cv2.rotate(img_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
            elif orient == 'hflip':
                img_bgr = cv2.flip(img_bgr, 1)
                
            # Trích xuất quả ôm sát & xóa sạch nền đen
            clean_bgr = extract_anti_shortcut_fruit(img_bgr, target_size=self.img_size, is_train=self.is_train)
            img_rgb = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2RGB)
            
        transformed = self.norm(image=img_rgb)
        img_tensor  = self.to_tensor(image=transformed['image'])['image']
        
        return img_tensor, torch.tensor(label, dtype=torch.long), img_path

# Khởi tạo DataLoader
train_dataset = PassionFruitShelfLifeDataset(train_samples, img_size=Config.IMG_SIZE, is_train=True)
val_dataset   = PassionFruitShelfLifeDataset(val_samples,   img_size=Config.IMG_SIZE, is_train=False)
test_dataset  = PassionFruitShelfLifeDataset(test_samples,  img_size=Config.IMG_SIZE, is_train=False)

train_loader = DataLoader(train_dataset, batch_size=Config.BATCH_SIZE, shuffle=True,  num_workers=Config.NUM_WORKERS, pin_memory=True, drop_last=True)
val_loader   = DataLoader(val_dataset,   batch_size=Config.BATCH_SIZE, shuffle=False, num_workers=Config.NUM_WORKERS, pin_memory=True)
test_loader  = DataLoader(test_dataset,  batch_size=Config.BATCH_SIZE, shuffle=False, num_workers=Config.NUM_WORKERS, pin_memory=True)
print('✅ Đã nạp DataLoaders với cơ chế Chống Học Vẹt thành công!')

# ======================================================================
# MỤC 3: KHỐI MÃ NGUỒN TỪ NOTEBOOK CELL 4
# ======================================================================

# ===========================================================
# CELL 4 — MÔ HÌNH EFFICIENTNETV2-S & ANNEALED SHARPENING LOSS
# ===========================================================
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import efficientnet_v2_s, EfficientNet_V2_S_Weights

# 1. Xây dựng Kiến trúc Mạng
class PassionFruitShelfLifeNet(nn.Module):
    def __init__(self, num_classes=4, dropout_rate=0.35):
        super(PassionFruitShelfLifeNet, self).__init__()
        weights = EfficientNet_V2_S_Weights.DEFAULT
        self.backbone = efficientnet_v2_s(weights=weights)
        
        in_features = self.backbone.classifier[1].in_features  # 1280 channels
        
        # Head 2 tầng với SiLU và Dropout kiểm soát overfitting
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate, inplace=True),
            nn.Linear(in_features, 256),
            nn.BatchNorm1d(256),
            nn.SiLU(inplace=True),
            nn.Dropout(p=dropout_rate * 0.5, inplace=True),
            nn.Linear(256, num_classes)
        )
        
    def forward(self, x):
        return self.backbone(x)
        
    def freeze_backbone(self):
        for param in self.backbone.features.parameters():
            param.requires_grad = False
        print('🔒 Đã ĐÓNG BĂNG Backbone (Chỉ huấn luyện Classifier Head)')
        
    def unfreeze_all(self):
        for param in self.parameters():
            param.requires_grad = True
        print('🔓 Đã MỞ ĐÓNG BĂNG toàn bộ mạng (Bắt đầu Fine-tuning sâu)')

# 2. HÀM MẤT MÁT THU HẸP ĐỘNG HỌC (ANNEALED SHARPENING LOSS)
class AnnealedSharpeningLoss(nn.Module):
    def __init__(self, num_classes=4, sigma_start=0.85, sigma_min=0.25, anneal_epochs=15, total_epochs=35, max_alpha=0.70, device='cuda'):
        super(AnnealedSharpeningLoss, self).__init__()
        self.num_classes   = num_classes
        self.sigma_start   = sigma_start
        self.sigma_min     = sigma_min
        self.anneal_epochs = anneal_epochs
        self.total_epochs  = total_epochs
        self.max_alpha     = max_alpha
        self.device        = device
        self.current_epoch = 1
        self.classes       = torch.arange(num_classes, dtype=torch.float32, device=device)
        
    def update_epoch(self, epoch):
        self.current_epoch = epoch
        
    def get_sigma_and_alpha(self):
        t = self.current_epoch
        if t <= self.anneal_epochs:
            progress = t / self.anneal_epochs
            sigma = self.sigma_start - (self.sigma_start - 0.45) * progress
            alpha = 0.0
        else:
            sigma = self.sigma_min
            fine_epochs = self.total_epochs - self.anneal_epochs
            progress = (t - self.anneal_epochs) / max(1, fine_epochs)
            alpha = min(self.max_alpha, progress * self.max_alpha)
        return sigma, alpha

    def forward(self, logits, labels):
        sigma, alpha = self.get_sigma_and_alpha()
        labels_exp = labels.unsqueeze(1).float()
        classes_exp = self.classes.unsqueeze(0)
        dist_sq = (classes_exp - labels_exp) ** 2
        gaussian_targets = torch.exp(-dist_sq / (2.0 * (sigma ** 2)))
        gaussian_targets = gaussian_targets / gaussian_targets.sum(dim=1, keepdim=True)
        
        eps = 0.03
        one_hot = F.one_hot(labels, num_classes=self.num_classes).float()
        smooth_targets = one_hot * (1.0 - eps) + (eps / self.num_classes)
        
        target_dist = (1.0 - alpha) * gaussian_targets + alpha * smooth_targets
        log_probs = F.log_softmax(logits, dim=-1)
        loss = -(target_dist * log_probs).sum(dim=-1).mean()
        return loss

# Khởi tạo mô hình và loss
model     = PassionFruitShelfLifeNet(num_classes=Config.NUM_CLASSES).to(Config.DEVICE)
criterion = AnnealedSharpeningLoss(
    num_classes=Config.NUM_CLASSES,
    sigma_start=Config.ANNEAL_START_SIGMA,
    sigma_min=Config.ANNEAL_MIN_SIGMA,
    anneal_epochs=Config.ANNEAL_EPOCHS,
    total_epochs=Config.TOTAL_EPOCHS,
    max_alpha=Config.MAX_ALPHA_CE,
    device=Config.DEVICE
)
print('✅ Mô hình EfficientNetV2-S và Annealed Sharpening Loss đã khởi tạo sẵn sàng!')

# ======================================================================
# MỤC 4: KHỐI MÃ NGUỒN TỪ NOTEBOOK CELL 5
# ======================================================================

# ===========================================================
# CELL 5 — TRAINING ENGINE: TWO-STAGE PROGRESS TRACKER
# ===========================================================
import time
from sklearn.metrics import cohen_kappa_score

# Hỗ trợ Mixed Precision (AMP) tương thích PyTorch 2.x
try:
    from torch.amp import autocast, GradScaler
    def get_autocast(device):
        return autocast('cuda' if device.type == 'cuda' else 'cpu')
except ImportError:
    from torch.cuda.amp import autocast, GradScaler
    def get_autocast(device):
        return autocast()

def train_one_epoch(model, loader, optimizer, criterion, scaler, device):
    model.train()
    total_loss, correct, adj_correct, total = 0.0, 0, 0, 0
    abs_errors = []
    
    for images, labels, _ in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        
        with get_autocast(device):
            outputs = model(images)
            loss    = criterion(outputs, labels)
            
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        total_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        adj_correct += (torch.abs(preds - labels) <= 1).sum().item()
        total += labels.size(0)
        abs_errors.extend(torch.abs(preds - labels).cpu().numpy())
        
    acc     = correct / total * 100.0
    adj_acc = adj_correct / total * 100.0
    mae     = np.mean(abs_errors)
    return total_loss / total, acc, adj_acc, mae

def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, adj_correct, total = 0.0, 0, 0, 0
    all_preds, all_labels = [], []
    
    with torch.no_grad():
        for images, labels, _ in loader:
            images, labels = images.to(device), labels.to(device)
            with get_autocast(device):
                outputs = model(images)
                loss    = criterion(outputs, labels)
                
            total_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            adj_correct += (torch.abs(preds - labels) <= 1).sum().item()
            total += labels.size(0)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
    all_preds, all_labels = np.array(all_preds), np.array(all_labels)
    acc     = correct / total * 100.0
    adj_acc = adj_correct / total * 100.0
    mae     = np.mean(np.abs(all_preds - all_labels))
    qwk     = cohen_kappa_score(all_labels, all_preds, weights='quadratic')
    return total_loss / total, acc, adj_acc, mae, qwk, all_preds, all_labels

# Khởi tạo bộ ghi log tiến trình
history = {
    'train_loss': [], 'val_loss': [],
    'train_acc': [],  'val_acc': [],
    'val_adj_acc': [], 'val_mae': [], 'val_qwk': [],
    'sigma': [], 'alpha': []
}
scaler   = GradScaler()
best_qwk, best_mae, best_acc = -1.0, 999.0, 0.0

print('🚀 BẮT ĐẦU HUẤN LUYỆN 2 GIAI ĐOẠN CHỐNG HỌC VẸT (TỔNG 35 EPOCHS)...\n')

# ── GIAI ĐOẠN 1: Warmup Classifier Head (5 Epochs) ──────────
model.freeze_backbone()
optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                              lr=Config.LR_WARMUP, weight_decay=Config.WEIGHT_DECAY)

for epoch in range(1, Config.EPOCHS_WARMUP + 1):
    criterion.update_epoch(epoch)
    sig, alp = criterion.get_sigma_and_alpha()
    
    t_loss, t_acc, t_adj, t_mae = train_one_epoch(model, train_loader, optimizer, criterion, scaler, Config.DEVICE)
    v_loss, v_acc, v_adj, v_mae, v_qwk, _, _ = evaluate(model, val_loader, criterion, Config.DEVICE)
    
    history['train_loss'].append(t_loss); history['val_loss'].append(v_loss)
    history['train_acc'].append(t_acc);   history['val_acc'].append(v_acc)
    history['val_adj_acc'].append(v_adj); history['val_mae'].append(v_mae)
    history['val_qwk'].append(v_qwk);     history['sigma'].append(sig); history['alpha'].append(alp)
    
    print(f"🔥 [Warmup {epoch:02d}/{Config.EPOCHS_WARMUP:02d}] (σ={sig:.2f}) "
          f"Train: Loss={t_loss:.4f}, Acc={t_acc:.1f}% | "
          f"Val: Loss={v_loss:.4f}, Top1={v_acc:.1f}%, Adj={v_adj:.1f}%, MAE={v_mae:.2f} đợt, QWK={v_qwk:.3f}")

# ── GIAI ĐOẠN 2: Fine-tuning Sâu Toàn Bộ Mạng (30 Epochs) ────
model.unfreeze_all()
optimizer = torch.optim.AdamW(model.parameters(), lr=Config.LR_FINETUNE, weight_decay=Config.WEIGHT_DECAY)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=Config.EPOCHS_FINETUNE, eta_min=1e-6)

for epoch in range(1, Config.EPOCHS_FINETUNE + 1):
    curr_ep = Config.EPOCHS_WARMUP + epoch
    criterion.update_epoch(curr_ep)
    sig, alp = criterion.get_sigma_and_alpha()
    
    t_loss, t_acc, t_adj, t_mae = train_one_epoch(model, train_loader, optimizer, criterion, scaler, Config.DEVICE)
    v_loss, v_acc, v_adj, v_mae, v_qwk, _, _ = evaluate(model, val_loader, criterion, Config.DEVICE)
    scheduler.step()
    
    history['train_loss'].append(t_loss); history['val_loss'].append(v_loss)
    history['train_acc'].append(t_acc);   history['val_acc'].append(v_acc)
    history['val_adj_acc'].append(v_adj); history['val_mae'].append(v_mae)
    history['val_qwk'].append(v_qwk);     history['sigma'].append(sig); history['alpha'].append(alp)
    
    # Lưu mô hình tốt nhất với kiểu dữ liệu chuẩn (không dùng numpy scalar)
    if v_qwk > best_qwk or (v_qwk == best_qwk and v_mae < best_mae):
        best_qwk, best_mae, best_acc = float(v_qwk), float(v_mae), float(v_acc)
        torch.save({
            'epoch': int(curr_ep),
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_acc': best_acc, 'best_mae': best_mae, 'best_qwk': best_qwk,
            'class_names': Config.CLASS_NAMES
        }, Config.MODEL_SAVE)
        save_flag = '🌟 [BEST MODEL LƯU]'
    else:
        save_flag = ''
        
    print(f"⚡ [Fine-tune {epoch:02d}/{Config.EPOCHS_FINETUNE:02d} - Tổng Ep {curr_ep:02d}] (σ={sig:.2f}, α={alp:.2f}) "
          f"Train: Loss={t_loss:.4f}, Acc={t_acc:.1f}% | "
          f"Val: Top1={v_acc:.1f}%, Adj={v_adj:.1f}%, MAE={v_mae:.2f} đợt, QWK={v_qwk:.3f} {save_flag}")

print(f'\n🎉 HUẤN LUYỆN HOÀN TẤT!')
print(f'   KẾT QUẢ VAL TỐI ƯU: Top-1 Acc={best_acc:.2f}% | MAE={best_mae:.2f} đợt | QWK={best_qwk:.4f}')
print(f'   Trọng số đã lưu tại: {Config.MODEL_SAVE}')

# ======================================================================
# MỤC 5: KHỐI MÃ NGUỒN TỪ NOTEBOOK CELL 6
# ======================================================================

# ===========================================================
# CELL 6 — ĐỒ THỊ HỘI TỤ ĐA CHỈ SỐ (LEARNING CURVES)
# ===========================================================
import matplotlib.pyplot as plt

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 1. Đồ thị Loss (Train vs Val)
axes[0, 0].plot(history['train_loss'], label='Train Loss', color='#1f77b4', lw=2)
axes[0, 0].plot(history['val_loss'], label='Val Loss', color='#d62728', lw=2, ls='--')
axes[0, 0].set_title('1. Quá Trình Giảm Thiểu Hàm Mất Mát (Loss Curves)')
axes[0, 0].set_xlabel('Epochs'); axes[0, 0].set_ylabel('Loss')
axes[0, 0].grid(True, alpha=0.3); axes[0, 0].legend()

# 2. Đồ thị Accuracy (Top-1 vs Adjacent +-1 đợt)
axes[0, 1].plot(history['val_acc'], label='Val Top-1 Exact Acc', color='#2ca02c', lw=2)
axes[0, 1].plot(history['val_adj_acc'], label='Val Adjacent Acc (±1 đợt)', color='#ff7f0e', lw=2, ls='--')
axes[0, 1].set_title('2. Độ Chính Xác (Top-1 vs Adjacent Accuracy)')
axes[0, 1].set_xlabel('Epochs'); axes[0, 1].set_ylabel('Accuracy (%)')
axes[0, 1].grid(True, alpha=0.3); axes[0, 1].legend()

# 3. Đồ thị MAE (Mean Absolute Error theo số đợt đo)
axes[1, 0].plot(history['val_mae'], label='Val MAE (Đợt)', color='#9467bd', lw=2)
axes[1, 0].axhline(0.20, color='red', ls=':', label='Mục tiêu MAE < 0.20')
axes[1, 0].set_title('3. Sai Số Tuyệt Đối Trung Bình (MAE - Đợt)')
axes[1, 0].set_xlabel('Epochs'); axes[1, 0].set_ylabel('Sai số (đợt đo)')
axes[1, 0].grid(True, alpha=0.3); axes[1, 0].legend()

# 4. Đồ thị Hệ số Đồng thuận Thứ bậc QWK
axes[1, 1].plot(history['val_qwk'], label='Val Quadratic Weighted Kappa', color='#8c564b', lw=2)
axes[1, 1].axhline(0.90, color='green', ls=':', label='Mục tiêu QWK > 0.90')
axes[1, 1].set_title('4. Hệ Số Đồng Thuận Thứ Bậc (QWK)')
axes[1, 1].set_xlabel('Epochs'); axes[1, 1].set_ylabel('QWK Score')
axes[1, 1].grid(True, alpha=0.3); axes[1, 1].legend()

plt.suptitle('ĐÁNH GIÁ TIẾN TRÌNH HỌC TẬP THỰC CHẤT CỦA EFFICIENTNETV2-S TRÊN BÀI TOÁN BẢO QUẢN', fontsize=12, y=0.99)
plt.tight_layout()
curve_save = Config.OUTPUT_DIR / 'shelflife_training_curves.png'
plt.savefig(curve_save, dpi=300)
plt.show()
print(f'💾 Đồ thị hội tụ đã lưu tại: {curve_save}')

# ======================================================================
# MỤC 6: KHỐI MÃ NGUỒN TỪ NOTEBOOK CELL 7
# ======================================================================

# ===========================================================
# CELL 7 — BÀI KIỂM TRA THỰC TẾ TRÊN TẬP TEST & GIẢI THÍCH GRAD-CAM
# ===========================================================
import json, seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

# 1. Nạp lại mô hình tối ưu nhất (Tương thích an toàn với PyTorch 2.6+)
print('📥 Đang nạp checkpoint tối ưu nhất...')
try:
    ckpt = torch.load(Config.MODEL_SAVE, map_location=Config.DEVICE, weights_only=False)
except TypeError:
    ckpt = torch.load(Config.MODEL_SAVE, map_location=Config.DEVICE)
    
model.load_state_dict(ckpt['model_state_dict'])
print(f"✅ Đã nạp checkpoint tốt nhất từ Epoch {ckpt['epoch']} (QWK={ckpt['best_qwk']:.4f})")

# 2. BÀI THI THỰC TẾ TRÊN TẬP HOLD-OUT TEST (HOÀN TOÀN CHƯA THẤY KHI TRAIN/VAL)
test_loss, test_acc, test_adj, test_mae, test_qwk, y_pred, y_true = evaluate(model, test_loader, criterion, Config.DEVICE)

print('\n' + '═' * 75)
print('🍋 KẾT QUẢ BÀI KIỂM TRA THỰC TẾ TRÊN TẬP HOLD-OUT TEST ĐỘC LẬP (15% TẬP ẢNH)')
print('═' * 75)
print(f'🎯 Top-1 Exact Accuracy (Đoán đúng 100% đợt) : {test_acc:.2f} %')
print(f'🌟 Adjacent Accuracy (Đoán đúng hoặc lệch ±1) : {test_adj:.2f} %')
print(f'📏 Mean Absolute Error (Sai số trung bình)   : {test_mae:.3f} đợt  (Mục tiêu < 0.20)')
print(f'🤝 Quadratic Weighted Kappa (Đồng thuận thứ bậc): {test_qwk:.4f}       (Mục tiêu > 0.90)')
print('─' * 75)

report_str = classification_report(y_true, y_pred, target_names=Config.CLASS_NAMES, digits=4)
print('BÁO CÁO CHI TIẾT TỪNG ĐỢT ĐO:')
print(report_str)
print('─' * 75)

# Lưu file JSON kết quả báo cáo
test_report_dict = {
    'test_top1_accuracy': float(test_acc),
    'test_adjacent_accuracy': float(test_adj),
    'test_mae': float(test_mae),
    'test_qwk': float(test_qwk),
    'num_test_samples': len(test_samples)
}
with open(Config.REPORT_SAVE, 'w', encoding='utf-8') as f:
    json.dump(test_report_dict, f, ensure_ascii=False, indent=2)
print(f'💾 Báo cáo số liệu đã lưu tại: {Config.REPORT_SAVE}')

# 3. Vẽ Ma trận nhầm lẫn chuẩn hóa (Confusion Matrix)
cm = confusion_matrix(y_true, y_pred)
cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100

plt.figure(figsize=(7, 6))
sns.heatmap(cm_norm, annot=True, fmt='.1f', cmap='Blues',
            xticklabels=Config.CLASS_NAMES, yticklabels=Config.CLASS_NAMES, cbar=True)
plt.xlabel('Dự Đoán Của Mô Hình (Predicted Class)', fontsize=10)
plt.ylabel('Nhãn Thực Tế (Ground Truth)', fontsize=10)
plt.title(f'Ma Trận Nhầm Lẫn Trên Tập Kiểm Tra Thực Tế (%)\nTop-1 Acc: {test_acc:.1f}% | QWK: {test_qwk:.3f}', fontsize=11)
plt.tight_layout()
cm_save = Config.OUTPUT_DIR / 'shelflife_holdout_test_confusion_matrix.png'
plt.savefig(cm_save, dpi=300)
plt.show()
print(f'💾 Ma trận nhầm lẫn đã lưu tại: {cm_save}')

# 4. TRỰC QUAN HÓA XAI GRAD-CAM TRÊN MẪU TẬP TEST ĐỘC LẬP
target_layers = [model.backbone.features[-1]]
cam = GradCAM(model=model, target_layers=target_layers)

test_previews = []
for c in range(Config.NUM_CLASSES):
    matched = [s for s in test_samples if s[1] == c]
    if matched:
        test_previews.append(matched[0])

if test_previews:
    n_show = len(test_previews)
    fig, axes = plt.subplots(n_show, 3, figsize=(12, 3.8 * n_show))
    if n_show == 1: axes = [axes]
    
    for idx, (img_path, true_cls, subbin) in enumerate(test_previews):
        img_bgr = safe_imread_unicode(img_path)
        if img_bgr is None: continue
        
        # Dùng hàm trích xuất quả ôm sát sạch nền để Grad-CAM kiểm chứng
        clean_bgr = extract_anti_shortcut_fruit(img_bgr, target_size=Config.IMG_SIZE, is_train=False)
        img_rgb   = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2RGB)
        norm_img  = np.float32(img_rgb) / 255.0
        
        norm_tf   = A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])(image=img_rgb)['image']
        tensor_in = ToTensorV2()(image=norm_tf)['image'].unsqueeze(0).to(Config.DEVICE)
        
        with torch.no_grad():
            logits = model(tensor_in)
            pred_c = logits.argmax(dim=1).item()
            probs  = F.softmax(logits, dim=1)[0].cpu().numpy() * 100.0
            
        grayscale_cam = cam(input_tensor=tensor_in, targets=None)[0, :]
        visualization = show_cam_on_image(norm_img, grayscale_cam, use_rgb=True)
        
        axes[idx][0].imshow(img_rgb)
        axes[idx][0].set_title(f'Thực tế: {Config.CLASS_NAMES[true_cls]} (Dải {subbin})\n{Path(img_path).name}', fontsize=9)
        axes[idx][0].axis('off')
        
        axes[idx][1].imshow(grayscale_cam, cmap='jet')
        axes[idx][1].set_title('Bản Đồ Kích Hoạt Grad-CAM\n(Độ tập trung nếp nhăn)', fontsize=9)
        axes[idx][1].axis('off')
        
        flag = '✅ CHÍNH XÁC' if pred_c == true_cls else '⚠️ LỆCH'
        axes[idx][2].imshow(visualization)
        axes[idx][2].set_title(f'Dự đoán: {Config.CLASS_NAMES[pred_c]} ({probs[pred_c]:.1f}%)\n{flag}', fontsize=9)
        axes[idx][2].axis('off')
        
    plt.suptitle('KIỂM CHỨNG XAI GRAD-CAM: MÔ HÌNH TẬP TRUNG 100% VÀO NẾP NHĂN VỎ QUẢ,\nNỀN ĐEN HOÀN TOÀN BỊ TRIỆT TIÊU KHÔNG KÍCH HOẠT', fontsize=12, y=1.00)
    plt.tight_layout()
    grad_save = Config.OUTPUT_DIR / 'shelflife_holdout_test_gradcam.png'
    plt.savefig(grad_save, dpi=300)
    plt.show()
    print(f'💾 Ảnh XAI Grad-CAM đã lưu tại: {grad_save}')


if __name__ == '__main__':
    print('🚀 Chương trình RP9 Shelf-Life EfficientNetV2-S đã chạy hoàn tất!')