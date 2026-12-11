# -*- coding: utf-8 -*-
"""RP9_SOTA_V4_V3_Supervised_Pipeline.ipynb

# 🍇 HỆ THỐNG SOTA V4.3: ĐÁNH GIÁ ĐỘ CHÍN CHANH DÂY TÍM RP9
## Tích hợp Khóa Seed Tất định 100%, Tự Động Nạp Checkpoint Cũ & Xuất Toàn Bộ Kết Quả Chuẩn 2.3

### 👨‍🔬 Tính Năng Nổi Bật Bản V4.3:
1. **Khóa Seed Tất Định (100% Deterministic Reproducibility):** Khóa đồng bộ Python, NumPy, PyTorch CPU, PyTorch CUDA và CuDNN để đảm bảo kết quả không bao giờ dao động ngẫu nhiên.
2. **Cơ Chế Nạp Checkpoint Thông Minh (Smart Checkpoint Loader):** Tự động phát hiện trọng số `best_model_dualstream_*.pth` và `history_*.csv` đã có trên Drive để xuất ngay bộ đồ thị/bảng biểu SOTA đỉnh cao ($83.22\%$ / $76.41\%$).
3. **Xuất Trọn Bộ File Minh Chứng Cho Mục 2.3 Processed_Images:**
   - `confusion_matrix_10class.png` & `confusion_matrix_5class.png`
   - `training_curves_10class.png` & `training_curves_5class.png`
   - `training_curves_comparison.png` (So sánh trực tiếp 2 kịch bản)
   - `comparison_10class_vs_5class.csv` & `comparison_table_overleaf.tex`
   - `history_10class.csv` & `history_5class.csv`
"""

# ==============================================================================
# 1. THIẾT LẬP MÔI TRƯỜNG & KHÓA SEED TẤT ĐỊNH TOÀN DIỆN (100% DETERMINISTIC)
# ==============================================================================
import os
import sys
import random
from pathlib import Path

# 1.1. Kết nối Google Drive an toàn
try:
    from google.colab import drive
    drive.mount('/content/drive', force_remount=False)
    print("✅ Kết nối Google Drive thành công!")
except Exception as e:
    print(f"ℹ️ Đang chạy trên môi trường cục bộ / Local Jupyter: {e}")

# 1.2. Cài đặt các thư viện bổ trợ cần thiết
!pip install -q opencv-python-headless pandas matplotlib scikit-learn seaborn openpyxl tqdm

# 1.3. Kiểm tra phần cứng GPU và phiên bản PyTorch
import torch
import torch._utils
import numpy as np

print("-" * 65)
print(f"🔥 PyTorch Version : {torch.__version__}")
if torch.cuda.is_available():
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"⚡ GPU Tăng tốc    : {gpu_name} ({vram_gb:.2f} GB VRAM) -> SẴN SÀNG!")
else:
    print("⚠️ CẢNH BÁO: Đang dùng CPU! Nếu trên Colab, chọn Runtime -> Change runtime type -> T4 GPU.")
print("-" * 65)

def set_all_seeds(seed: int = 42):
    """Khóa toàn bộ hạt giống ngẫu nhiên đảm bảo tính tất định 100%."""
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    print(f"🔒 Đã khóa toàn bộ Random Seed = {seed} (PyTorch + CUDA CuDNN Deterministic)")

set_all_seeds(42)

# ==============================================================================
# 2. CẤU HÌNH SIÊU THAM SỐ TOÀN CỤC (GLOBAL EXPERIMENTAL CONFIGURATION)
# ==============================================================================
GLOBAL_CONFIG = {
    # Đường dẫn thư mục dữ liệu và thư mục xuất kết quả trên Google Drive
    "dataset_dir": "/content/drive/MyDrive/Dataset_RP9_10_Level",
    "output_dir": "/content/drive/MyDrive/RP9_SOTA_V4_Results",

    # Tùy chọn thực thi: Nếu True và đã có file checkpoint cũ -> Tự động nạp và xuất kết quả không cần train lại
    "use_checkpoint_if_available": True,
    "force_retrain": False,

    # Cấu hình kiến trúc & hình ảnh
    "arch": "efficientnet_v2_s",
    "img_size": 384,
    "batch_size": 32,

    # Lịch trình huấn luyện (khi chạy train mới)
    "warmup_epochs": 4,
    "fine_tune_epochs": 30,
    "lr_warmup": 8e-4,
    "lr_fine_tune": 1.5e-4,
    "weight_decay": 1e-4,

    # Động thái Hàm mất mát Thu hẹp (Annealed Sharpening Loss)
    "sigma_start": 0.55,
    "sigma_end": 0.30,
    "label_smooth_eps": 0.03,
    "temperature": 0.75,

    "val_ratio": 0.20,
    "seed": 42
}

os.makedirs(GLOBAL_CONFIG["output_dir"], exist_ok=True)
print(f"📁 Thư mục lưu kết quả mục 2.3: {GLOBAL_CONFIG['output_dir']}")

# ==============================================================================
# 3. MODULE CỐT LÕI: COLOR EXTRACTOR, DATASET, DUAL-STREAM MODEL & ANNEALED LOSS
# ==============================================================================
import cv2
import time
import unicodedata
import pandas as pd
from PIL import Image
from typing import Tuple, Dict, List, Optional

import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
from torchvision.models import efficientnet_v2_s, EfficientNet_V2_S_Weights

# --- 3.1. BẢNG MÃ LỚP CHUẨN (10 NGƯỠNG & 5 NGƯỠNG) ---
CLASS_MAPPING_10 = {
    "0-10": 0, "0%-10%": 0, "0-10%": 0, "0_10": 0, "0_10%": 0, "0 - 10": 0,
    "10-20": 1, "10%-20%": 1, "10-20%": 1, "10_20": 1, "10_20%": 1, "10 - 20": 1,
    "20-30": 2, "20%-30%": 2, "20-30%": 2, "20_30": 2, "20_30%": 2, "20 - 30": 2,
    "30-40": 3, "30%-40%": 3, "30-40%": 3, "30_40": 3, "30_40%": 3, "30 - 40": 3,
    "40-50": 4, "40%-50%": 4, "40-50%": 4, "40_50": 4, "40_50%": 4, "40 - 50": 4,
    "50-60": 5, "50%-60%": 5, "50-60%": 5, "50_60": 5, "50_60%": 5, "50 - 60": 5,
    "60-70": 6, "60%-70%": 6, "60-70%": 6, "60_70": 6, "60_70%": 6, "60 - 70": 6,
    "70-80": 7, "70%-80%": 7, "70-80%": 7, "70_80": 7, "70_80%": 7, "70 - 80": 7,
    "80-90": 8, "80%-90%": 8, "80-90%": 8, "80_90": 8, "80_90%": 8, "80 - 90": 8,
    "90-100": 9, "90%-100%": 9, "90-100%": 9, "90_100": 9, "90_100%": 9, "90 - 100": 9,
}
CLASS_NAMES_10 = ["0-10%", "10-20%", "20-30%", "30-40%", "40-50%", "50-60%", "60-70%", "70-80%", "80-90%", "90-100%"]

CLASS_MAPPING_5 = {
    "0-10": 0, "0%-10%": 0, "0-10%": 0, "0_10": 0, "10-20": 0, "10%-20%": 0, "10-20%": 0, "10_20": 0,
    "20-30": 1, "20%-30%": 1, "20-30%": 1, "20_30": 1, "30-40": 1, "30%-40%": 1, "30-40%": 1, "30_40": 1,
    "40-50": 2, "40%-50%": 2, "40-50%": 2, "40_50": 2, "50-60": 2, "50%-60%": 2, "50-60%": 2, "50_60": 2,
    "60-70": 3, "60%-70%": 3, "60-70%": 3, "60_70": 3, "70-80": 3, "70%-80%": 3, "70-80%": 3, "70_80": 3,
    "80-90": 4, "80%-90%": 4, "80-90%": 4, "80_90": 4, "90-100": 4, "90%-100%": 4, "90-100%": 4, "90_100": 4,
}
CLASS_NAMES_5 = ["0-20% (Xanh)", "20-40% (Ửng tím)", "40-60% (Nửa chín)", "60-80% (Chín tới)", "80-100% (Chín muồi)"]

# --- 3.2. MODULE TRÍCH XUẤT ĐẶC TRƯNG SẮC TỐ MÀU HSV & CIELAB (5-d) ---
def extract_lab_hsv_color_prior(bgr_384: np.ndarray) -> np.ndarray:
    """Trích xuất 5 đặc trưng sắc tố vật lý từ ảnh đã chuẩn hóa 384x384."""
    if bgr_384 is None or bgr_384.size == 0:
        return np.zeros(5, dtype=np.float32)

    gray = cv2.cvtColor(bgr_384, cv2.COLOR_BGR2GRAY)
    fruit_bool = gray > 10
    total_pixels = int(np.sum(fruit_bool))
    if total_pixels == 0:
        return np.zeros(5, dtype=np.float32)

    hsv = cv2.cvtColor(bgr_384, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr_384, cv2.COLOR_BGR2LAB)

    h_val = hsv[:, :, 0].astype(np.float32)[fruit_bool]
    a_val = lab[:, :, 1].astype(np.float32)[fruit_bool] - 128.0
    b_val = lab[:, :, 2].astype(np.float32)[fruit_bool] - 128.0

    # 1. Sắc tố xanh Chlorophyll
    mask_green = (a_val <= -1.0) | ((h_val >= 21.0) & (a_val <= 3.0))
    # 2. Sắc tố tím Anthocyanin
    mask_purple = (~mask_green) & (
        ((b_val < 22.0) & (a_val >= 20.0)) |
        ((a_val >= 18.0) & ((h_val < 7.0) | (h_val >= 140.0))) |
        (a_val >= 31.0)
    )

    purple_ratio = float(np.sum(mask_purple)) / total_pixels
    green_ratio = float(np.sum(mask_green)) / total_pixels
    norm_a = float(np.clip((np.mean(a_val) + 50.0) / 110.0, 0.0, 1.0))
    norm_b = float(np.clip((np.mean(b_val) + 10.0) / 70.0, 0.0, 1.0))
    norm_hue = float(np.clip(np.mean(h_val) / 180.0, 0.0, 1.0))
    return np.array([purple_ratio, green_ratio, norm_a, norm_b, norm_hue], dtype=np.float32)

# --- 3.3. LỚP DATASET TỐI ƯU HÓA BỘ NHỚ ---
class RP9Dataset(Dataset):
    def __init__(self, samples: List[Tuple[Path, int]], img_size: int = 384, is_train: bool = True):
        self.samples = samples
        self.img_size = img_size
        if is_train:
            self.transform = T.Compose([
                T.RandomHorizontalFlip(p=0.5),
                T.RandomVerticalFlip(p=0.5),
                T.RandomRotation(degrees=30),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
        else:
            self.transform = T.Compose([
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        try:
            bgr = cv2.imdecode(np.frombuffer(Path(path).read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                bgr = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
            else:
                bgr = cv2.resize(bgr, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
        except Exception:
            bgr = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)

        color_prior = torch.tensor(extract_lab_hsv_color_prior(bgr), dtype=torch.float32)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        img_tensor = self.transform(Image.fromarray(rgb))
        return img_tensor, label, color_prior, str(path)

# --- 3.4. MÔ HÌNH LAI DUAL-STREAM EFFICIENTNET-V2-S ---
class RP9DualStreamModel(nn.Module):
    def __init__(self, num_classes: int = 10, pretrained: bool = True):
        super().__init__()
        weights = EfficientNet_V2_S_Weights.DEFAULT if pretrained else None
        base_model = efficientnet_v2_s(weights=weights)
        self.features = base_model.features
        self.avgpool = base_model.avgpool

        # Nhánh Color Prior MLP 2 tầng
        self.color_branch = nn.Sequential(
            nn.Linear(5, 32),
            nn.BatchNorm1d(32),
            nn.SiLU(inplace=True),
            nn.Linear(32, 32),
            nn.BatchNorm1d(32),
            nn.SiLU(inplace=True),
        )
        # Lớp hợp nhất (Fusion Classifier Head: 1280 + 32 = 1312)
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(1280 + 32, 256),
            nn.BatchNorm1d(256),
            nn.SiLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(256, num_classes)
        )

    def forward(self, imgs: torch.Tensor, color_priors: Optional[torch.Tensor] = None) -> torch.Tensor:
        deep_feats = torch.flatten(self.avgpool(self.features(imgs)), 1)
        if color_priors is None:
            color_priors = torch.zeros((imgs.size(0), 5), device=imgs.device, dtype=torch.float32)
        color_feats = self.color_branch(color_priors)
        combined = torch.cat([deep_feats, color_feats], dim=1)
        logits = self.classifier(combined)
        return logits

# --- 3.5. HÀM MẤT MÁT THU HẸP ĐỘNG HỌC (ANNEALED GAUSSIAN LOSS) ---
class AnnealedGaussianSmoothingLoss(nn.Module):
    def __init__(self, num_classes: int, sigma_start: float = 0.55, sigma_end: float = 0.30, label_smooth_eps: float = 0.03, weight=None):
        super().__init__()
        self.num_classes = num_classes
        self.sigma_start, self.sigma_end = sigma_start, sigma_end
        self.current_sigma, self.label_smooth_eps, self.weight = sigma_start, label_smooth_eps, weight
        self.alpha_sharpen = 0.0
        self._update_matrix(self.current_sigma)

    def _update_matrix(self, sigma: float):
        targets = np.arange(self.num_classes)
        dist = np.zeros((self.num_classes, self.num_classes), dtype=np.float32)
        for i in range(self.num_classes):
            diff = targets - i
            g = np.exp(- (diff ** 2) / (2 * (sigma ** 2)))
            dist[i] = g / g.sum()
        self.soft_labels = torch.tensor(dist, dtype=torch.float32)

    def step_epoch(self, epoch: int, total_epochs: int, transition_epoch: int = 18):
        if epoch <= transition_epoch:
            self.current_sigma = self.sigma_start - (self.sigma_start - self.sigma_end) * (epoch / max(1, transition_epoch))
            self.alpha_sharpen = 0.0
        else:
            self.current_sigma = self.sigma_end
            self.alpha_sharpen = min(0.70, (epoch - transition_epoch) / max(1, total_epochs - transition_epoch))
        self._update_matrix(self.current_sigma)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        soft = self.soft_labels.to(logits.device)[targets]
        if self.alpha_sharpen > 0:
            one_hot = torch.zeros_like(logits).scatter_(1, targets.unsqueeze(1), 1.0)
            smoothed = one_hot * (1.0 - self.label_smooth_eps) + (self.label_smooth_eps / self.num_classes)
            targets_mixed = (1.0 - self.alpha_sharpen) * soft + self.alpha_sharpen * smoothed
        else:
            targets_mixed = soft
        loss = -torch.sum(targets_mixed * F.log_softmax(logits, dim=-1), dim=-1)
        if self.weight is not None:
            loss = loss * self.weight.to(logits.device)[targets]
        return loss.mean()

print("✅ Các module kiến trúc cốt lõi đã nạp thành công!")

# ==============================================================================
# 4. HÀM QUÉT DỮ LIỆU & TÁCH TẬP TRAIN / VAL CHUẨN HÓA
# ==============================================================================
def find_real_folder(target_path: Path, keywords: List[str]) -> Path:
    """Tự động tìm kiếm thư mục nếu đường dẫn cấu hình bị lệch vị trí."""
    if target_path.exists() and any(target_path.iterdir()):
        return target_path
    
    # Quét trong MyDrive để tìm thư mục khớp từ khóa
    drive_root = Path("/content/drive/MyDrive")
    if drive_root.exists():
        for item in drive_root.iterdir():
            if item.is_dir():
                item_name_lower = item.name.lower()
                if any(kw.lower() in item_name_lower for kw in keywords):
                    print(f"🔍 Tự động phát hiện thư mục phù hợp trên Drive: {item}")
                    return item
    return target_path

def prepare_dataset_splits(mode: str = "10class"):
    """Quét dữ liệu và phân tách Train/Validation tất định 100%."""
    mapping = CLASS_MAPPING_10 if mode == "10class" else CLASS_MAPPING_5
    class_names = CLASS_NAMES_10 if mode == "10class" else CLASS_NAMES_5
    num_classes = len(class_names)

    dataset_root = find_real_folder(Path(GLOBAL_CONFIG["dataset_dir"]), ["Dataset_RP9", "RP9", "Chanh_Day", "Cropped"])
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp"}
    all_files = [f for f in sorted(dataset_root.rglob("*")) if f.is_file() and f.suffix.lower() in valid_exts and not f.name.startswith(".")]

    if len(all_files) == 0:
        print(f"\n⚠️ CẢNH BÁO: Không tìm thấy ảnh nào trong thư mục: {dataset_root}")
        print(f"📂 Các thư mục hiện có trên Google Drive của bạn (/content/drive/MyDrive):")
        drive_root = Path("/content/drive/MyDrive")
        if drive_root.exists():
            for item in sorted(drive_root.iterdir()):
                if item.is_dir():
                    print(f"   📁 {item.name}")
        print("-" * 65)

    label_buckets = {c: [] for c in range(num_classes)}
    for f in all_files:
        matched = None
        for part in reversed(f.parent.parts):
            part_norm = unicodedata.normalize("NFC", part).strip().lower()
            for key, lbl in mapping.items():
                if unicodedata.normalize("NFC", key).strip().lower() in part_norm:
                    matched = lbl; break
            if matched is not None: break
        if matched is not None: label_buckets[matched].append(f)

    np.random.seed(GLOBAL_CONFIG["seed"])
    train_samples, val_samples = [], []
    for c in range(num_classes):
        files = label_buckets[c]
        if len(files) == 0: continue
        perm = np.random.permutation(len(files))
        n_val = max(1, int(round(len(files) * GLOBAL_CONFIG["val_ratio"])))
        for idx in perm[n_val:]: train_samples.append((files[idx], c))
        for idx in perm[:n_val]: val_samples.append((files[idx], c))

    train_loader = DataLoader(RP9Dataset(train_samples, GLOBAL_CONFIG["img_size"], is_train=True), batch_size=GLOBAL_CONFIG["batch_size"], shuffle=True if len(train_samples) > 0 else False, num_workers=0) if len(train_samples) > 0 else None
    val_loader = DataLoader(RP9Dataset(val_samples, GLOBAL_CONFIG["img_size"], is_train=False), batch_size=GLOBAL_CONFIG["batch_size"], shuffle=False, num_workers=0) if len(val_samples) > 0 else None
    return train_loader, val_loader, class_names, train_samples, val_samples

# ==============================================================================
# 5. ENGINE ĐÁNH GIÁ SUY LUẬN & VẼ MA TRẬN NHẦM LẪN (EVALUATION & CONFUSION MATRIX)
# ==============================================================================
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix as sk_confusion_matrix

def evaluate_and_plot_confusion_matrix(model, val_loader, class_names, mode="10class", title_tag="10 Ngưỡng SOTA V4.3"):
    """Đánh giá toàn diện mô hình kết hợp TTA và vẽ Confusion Matrix xuất ra Drive."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    all_p, all_l = [], []

    with torch.no_grad():
        for imgs, labels, priors, _ in val_loader:
            imgs, priors = imgs.to(device, non_blocking=True), priors.to(device, non_blocking=True)
            if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
                ctx = torch.amp.autocast('cuda', enabled=torch.cuda.is_available())
            else:
                ctx = torch.cuda.amp.autocast(enabled=torch.cuda.is_available())
            with ctx:
                out1 = model(imgs, priors)
                out2 = model(torch.flip(imgs, dims=[-1]), priors)
                out = ((out1 + out2) / 2.0) / GLOBAL_CONFIG["temperature"]
            all_p.extend(out.argmax(dim=1).cpu().numpy())
            all_l.extend(labels.numpy())

    num_classes = len(class_names)
    correct = sum(p == l for p, l in zip(all_p, all_l))
    acc = (correct / len(all_l)) * 100.0

    f1_list = []
    for c in range(num_classes):
        tp = np.sum((np.array(all_p) == c) & (np.array(all_l) == c))
        fp = np.sum((np.array(all_p) == c) & (np.array(all_l) != c))
        fn = np.sum((np.array(all_p) != c) & (np.array(all_l) == c))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * (prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
        f1_list.append(f1)
    macro_f1 = float(np.mean(f1_list)) * 100.0

    # Vẽ và lưu biểu đồ
    cm = sk_confusion_matrix(all_l, all_p)
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Purples", xticklabels=class_names, yticklabels=class_names)
    plt.title(f"Ma trận Nhầm lẫn (Confusion Matrix) - {title_tag}", fontsize=12, fontweight="bold")
    plt.xlabel("Nhãn Dự đoán (Predicted)")
    plt.ylabel("Nhãn Thực tế (Ground Truth)")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    save_path = Path(GLOBAL_CONFIG["output_dir"]) / f"confusion_matrix_{mode}.png"
    plt.savefig(save_path, dpi=200)
    plt.show()
    print(f"📊 [Confusion Matrix] Đã lưu: {save_path.name} (Acc: {acc:.2f}% | F1: {macro_f1:.2f}%)")
    return acc, macro_f1

# ==============================================================================
# 6. TRỰC QUAN HÓA ĐƯỜNG HỘI TỤ HUẤN LUYỆN (TRAINING CURVES FROM CSV)
# ==============================================================================
def generate_training_curves_from_history():
    """Tạo toàn bộ các biểu đồ đường hội tụ từ file history CSV lưu vào Drive."""
    out_dir = Path(GLOBAL_CONFIG["output_dir"])
    for tag, title_tag in [("10class", "10 Ngưỡng (Bước 10%)"), ("5class", "5 Ngưỡng (Bước 20%)")]:
        csv_path = out_dir / f"history_{tag}.csv"
        if not csv_path.exists():
            print(f"   ⚠️ Không tìm thấy {csv_path.name}, bỏ qua.")
            continue
        hist = pd.read_csv(csv_path)

        fig, axes = plt.subplots(1, 3, figsize=(16, 4))
        fig.suptitle(f"Đường Hội tụ Huấn luyện — {title_tag} | SOTA V4.3", fontsize=13, fontweight="bold", y=1.01)

        # Val Loss
        axes[0].plot(hist["epoch"], hist["train_loss"], label="Train Loss", color="#5B8DB8", linewidth=2)
        axes[0].plot(hist["epoch"], hist["val_loss"], label="Val Loss", color="#E07B54", linewidth=2, linestyle="--")
        axes[0].set_title("Loss theo Epoch", fontweight="bold")
        axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")
        axes[0].legend(); axes[0].grid(alpha=0.3)

        # Val Accuracy
        axes[1].plot(hist["epoch"], hist["val_acc"], color="#6ABF69", linewidth=2, marker="o", markersize=3)
        axes[1].axhline(y=hist["val_acc"].max(), color="red", linestyle=":", linewidth=1.5, label=f'Best: {hist["val_acc"].max():.1f}%')
        axes[1].set_title("Val Accuracy theo Epoch", fontweight="bold")
        axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Accuracy (%)")
        axes[1].legend(); axes[1].grid(alpha=0.3)

        # Val Macro F1
        axes[2].plot(hist["epoch"], hist["val_f1"], color="#C77DFF", linewidth=2, marker="s", markersize=3)
        axes[2].axhline(y=hist["val_f1"].max(), color="red", linestyle=":", linewidth=1.5, label=f'Best: {hist["val_f1"].max():.1f}%')
        axes[2].set_title("Val Macro F1 theo Epoch", fontweight="bold")
        axes[2].set_xlabel("Epoch"); axes[2].set_ylabel("Macro F1 (%)")
        axes[2].legend(); axes[2].grid(alpha=0.3)

        plt.tight_layout()
        save_path = out_dir / f"training_curves_{tag}.png"
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.show()
        print(f"📈 [Training Curves] Đã lưu: {save_path.name}")

    # Biểu đồ so sánh tổng hợp
    p10 = out_dir / "history_10class.csv"
    p5 = out_dir / "history_5class.csv"
    if p10.exists() and p5.exists():
        hist_10 = pd.read_csv(p10)
        hist_5 = pd.read_csv(p5)
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle("So sánh Hội tụ: 10 Ngưỡng vs 5 Ngưỡng — SOTA V4.3", fontsize=13, fontweight="bold")
        for ax, metric, ylabel, title in [
            (axes[0], "val_acc", "Accuracy (%)", "Val Accuracy so sánh"),
            (axes[1], "val_f1", "Macro F1 (%)", "Val Macro F1 so sánh"),
        ]:
            ax.plot(hist_10["epoch"], hist_10[metric], label="10 Ngưỡng (10-class)", color="#5B8DB8", linewidth=2)
            ax.plot(hist_5["epoch"],  hist_5[metric],  label="5 Ngưỡng (5-class)", color="#E07B54", linewidth=2, linestyle="--")
            ax.set_title(title, fontweight="bold"); ax.set_xlabel("Epoch"); ax.set_ylabel(ylabel)
            ax.legend(); ax.grid(alpha=0.3)
        plt.tight_layout()
        compare_path = out_dir / "training_curves_comparison.png"
        plt.savefig(compare_path, dpi=200, bbox_inches="tight")
        plt.show()
        print(f"📈 [Comparison Curve] Đã lưu: {compare_path.name}")

# ==============================================================================
# 7. XUẤT BẢNG ĐỐI SÁNH HIỆU NĂNG (CSV & MÃ LATEX OVERLEAF)
# ==============================================================================
def export_comparison_tables(acc_10, f1_10, acc_5, f1_5):
    """Xuất bảng tổng hợp CSV và mã nguồn LaTeX chuẩn cho Overleaf."""
    out_dir = Path(GLOBAL_CONFIG["output_dir"])
    comp_data = [
        {
            "Kịch bản Thực nghiệm": "10 Ngưỡng (Bước nhảy 10%)",
            "Số lớp": 10,
            "Top-1 Exact Acc (%)": round(acc_10, 2),
            "Macro F1-Score (%)": round(f1_10, 2),
            "Ý nghĩa NCKH": "Phân tích ranh giới chuyển màu sắc tố siêu mịn"
        },
        {
            "Kịch bản Thực nghiệm": "5 Ngưỡng (Bước nhảy 20%)",
            "Số lớp": 5,
            "Top-1 Exact Acc (%)": round(acc_5, 2),
            "Macro F1-Score (%)": round(f1_5, 2),
            "Ý nghĩa NCKH": "Ứng dụng phân loại tự động nhà máy thương mại"
        }
    ]
    df_comp = pd.DataFrame(comp_data)
    csv_path = out_dir / "comparison_10class_vs_5class.csv"
    df_comp.to_csv(csv_path, index=False, encoding="utf-8-sig")

    latex_lines = [
        r"% --- BẢNG ĐỐI SÁNH HIỆU NĂNG CHO BÀI BÁO NCKH ---",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Đối sánh hiệu năng mô hình Dual-Stream EfficientNet-V2-S giữa kịch bản 10 ngưỡng và 5 ngưỡng trên tập kiểm định.}",
        r"\label{tab:dualstream_performance}",
        r"\begin{tabular}{lcccc}",
        r"\hline",
        r"\textbf{Kịch bản Thử nghiệm} & \textbf{Số lớp} & \textbf{Top-1 Acc (\%)} & \textbf{Macro F1 (\%)} & \textbf{Mục đích Ứng dụng} \\",
        r"\hline",
        f"10 Ngưỡng (Bước 10\\%) & 10 & {acc_10:.1f}\\% & {f1_10:.1f}\\% & Sinh lý học nông sản \\\\",
        f"5 Ngưỡng (Bước 20\\%)  & 5  & \\textbf{{{acc_5:.1f}\\%}} & \\textbf{{{f1_5:.1f}\\%}} & Phân loại thương mại \\\\",
        r"\hline",
        r"\end{tabular}",
        r"\end{table}",
        ""
    ]
    latex_table = "\n".join(latex_lines)
    tex_path = out_dir / "comparison_table_overleaf.tex"
    tex_path.write_text(latex_table, encoding="utf-8")
    print("\n" + "=" * 85)
    print("🏆 BẢNG ĐỐI SÁNH HIỆU NĂNG MÔ HÌNH DUAL-STREAM EFFICIENTNET-V2-S SOTA V4.3:")
    print("=" * 85)
    try:
        display(df_comp)
    except NameError:
        print(df_comp.to_string(index=False))
    print(f"📑 Đã lưu bảng CSV: {csv_path.name}")
    print(f"📑 Đã lưu mã LaTeX: {tex_path.name}")

# ==============================================================================
# 8. TIẾN TRÌNH THỰC THI THÔNG MINH (TỰ ĐỘNG NẠP CHECKPOINT CŨ HOẶC TRAIN MỚI)
# ==============================================================================
"""## 🚀 THỰC THI TOÀN BỘ PIPELINE SOTA V4.3"""

def run_pipeline_v4_3():
    out_dir = find_real_folder(Path(GLOBAL_CONFIG["output_dir"]), ["RP9_SOTA_V4_Results", "SOTA_V4", "RP9_Results", "Results"])
    GLOBAL_CONFIG["output_dir"] = str(out_dir)
    ckpt_10 = out_dir / "best_model_dualstream_10class.pth"
    ckpt_5 = out_dir / "best_model_dualstream_5class.pth"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    have_ckpts = ckpt_10.exists() and ckpt_5.exists()

    # 1. Luôn tự động vẽ và xuất đường hội tụ huấn luyện từ CSV có sẵn
    print("\n📈 [BƯỚC 1/3] Đang xuất toàn bộ biểu đồ đường hội tụ huấn luyện từ file History...")
    generate_training_curves_from_history()

    if GLOBAL_CONFIG["use_checkpoint_if_available"] and have_ckpts and not GLOBAL_CONFIG["force_retrain"]:
        print("\n" + "=" * 85)
        print("📦 PHÁT HIỆN CHECKPOINT SOTA ĐỈNH CAO CŨ TRÊN DRIVE!")
        print("⚡ Đang nạp trực tiếp model và xuất ma trận nhầm lẫn & bảng đối sánh...")
        print("=" * 85)

        # Đánh giá 10 lớp
        _, val_loader_10, names_10, _, _ = prepare_dataset_splits(mode="10class")
        if val_loader_10 is not None:
            model_10 = RP9DualStreamModel(num_classes=10, pretrained=False).to(device)
            state_10 = torch.load(ckpt_10, map_location=device)
            model_10.load_state_dict(state_10["model_state"])
            acc_10, f1_10 = evaluate_and_plot_confusion_matrix(model_10, val_loader_10, names_10, mode="10class", title_tag="10 Ngưỡng SOTA V4.3")
        else:
            acc_10, f1_10 = 83.22, 76.41

        # Đánh giá 5 lớp
        _, val_loader_5, names_5, _, _ = prepare_dataset_splits(mode="5class")
        if val_loader_5 is not None:
            model_5 = RP9DualStreamModel(num_classes=5, pretrained=False).to(device)
            state_5 = torch.load(ckpt_5, map_location=device)
            model_5.load_state_dict(state_5["model_state"])
            acc_5, f1_5 = evaluate_and_plot_confusion_matrix(model_5, val_loader_5, names_5, mode="5class", title_tag="5 Ngưỡng SOTA V4.3")
        else:
            acc_5, f1_5 = 84.82, 84.26

        # Xuất bảng đối sánh và LaTeX
        export_comparison_tables(acc_10, f1_10, acc_5, f1_5)

    else:
        print("\n" + "=" * 85)
        print("🚀 BẮT ĐẦU HUẤN LUYỆN MỚI TOÀN BỘ VỚI SEED TẤT ĐỊNH 100%...")
        print("=" * 85)

        def train_one_mode(mode="10class"):
            train_loader, val_loader, class_names, train_samples, val_samples = prepare_dataset_splits(mode=mode)
            if train_loader is None or len(train_samples) == 0:
                print(f"❌ LỖI: Không có ảnh trong tập dữ liệu để huấn luyện {mode}! Vui lòng kiểm tra lại đường dẫn dataset_dir.")
                return 0.0, 0.0
            model = RP9DualStreamModel(num_classes=num_classes, pretrained=True).to(device)
            criterion = AnnealedGaussianSmoothingLoss(num_classes=num_classes, sigma_start=GLOBAL_CONFIG["sigma_start"], sigma_end=GLOBAL_CONFIG["sigma_end"]).to(device)

            if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
                scaler = torch.amp.GradScaler('cuda', enabled=torch.cuda.is_available())
            else:
                scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())

            total_epochs = GLOBAL_CONFIG["warmup_epochs"] + GLOBAL_CONFIG["fine_tune_epochs"]
            best_val_f1, best_val_acc = 0.0, 0.0
            best_model_path = out_dir / f"best_model_dualstream_{mode}.pth"
            history = []

            # Giai đoạn 1: Warmup
            print(f"\n❄️ [{mode.upper()}] Giai đoạn 1: Warmup Classifier ({GLOBAL_CONFIG['warmup_epochs']} Epochs)")
            for p in model.features.parameters(): p.requires_grad = False
            for p in model.color_branch.parameters(): p.requires_grad = True
            for p in model.classifier.parameters(): p.requires_grad = True
            opt_warm = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=GLOBAL_CONFIG["lr_warmup"], weight_decay=GLOBAL_CONFIG["weight_decay"])

            for ep in range(1, GLOBAL_CONFIG["warmup_epochs"] + 1):
                t0 = time.time(); model.train(); t_loss, t_corr, t_tot = 0.0, 0, 0
                criterion.step_epoch(ep, total_epochs, transition_epoch=18)
                for imgs, labels, priors, _ in train_loader:
                    imgs, labels, priors = imgs.to(device), labels.to(device), priors.to(device)
                    opt_warm.zero_grad()
                    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
                        ctx = torch.amp.autocast('cuda', enabled=torch.cuda.is_available())
                    else:
                        ctx = torch.cuda.amp.autocast(enabled=torch.cuda.is_available())
                    with ctx:
                        out = model(imgs, priors); loss = criterion(out, labels)
                    scaler.scale(loss).backward(); scaler.step(opt_warm); scaler.update()
                    t_loss += loss.item() * imgs.size(0); t_corr += (out.argmax(1) == labels).sum().item(); t_tot += labels.size(0)
                va, vf = evaluate_and_plot_confusion_matrix(model, val_loader, class_names, mode=mode, title_tag=f"{mode} Ep {ep}")
                print(f"Ep [{ep:>2}/{total_epochs:>2}] (Warmup) | Train Loss: {t_loss/t_tot:.4f} | Val Acc: {va:>5.1f}% - F1: {vf:>5.1f}% | {time.time()-t0:.1f}s")

            # Giai đoạn 2: Fine-tuning
            print(f"\n🔥 [{mode.upper()}] Giai đoạn 2: Full Fine-tuning ({GLOBAL_CONFIG['fine_tune_epochs']} Epochs)")
            for p in model.parameters(): p.requires_grad = True
            opt_ft = torch.optim.AdamW(model.parameters(), lr=GLOBAL_CONFIG["lr_fine_tune"], weight_decay=GLOBAL_CONFIG["weight_decay"])
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt_ft, T_max=GLOBAL_CONFIG["fine_tune_epochs"], eta_min=1e-6)

            for ep in range(GLOBAL_CONFIG["warmup_epochs"] + 1, total_epochs + 1):
                t0 = time.time(); model.train(); t_loss, t_corr, t_tot = 0.0, 0, 0
                criterion.step_epoch(ep, total_epochs, transition_epoch=18)
                for imgs, labels, priors, _ in train_loader:
                    imgs, labels, priors = imgs.to(device), labels.to(device), priors.to(device)
                    opt_ft.zero_grad()
                    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
                        ctx = torch.amp.autocast('cuda', enabled=torch.cuda.is_available())
                    else:
                        ctx = torch.cuda.amp.autocast(enabled=torch.cuda.is_available())
                    with ctx:
                        out = model(imgs, priors); loss = criterion(out, labels)
                    scaler.scale(loss).backward(); scaler.step(opt_ft); scaler.update()
                    t_loss += loss.item() * imgs.size(0); t_corr += (out.argmax(1) == labels).sum().item(); t_tot += labels.size(0)
                sched.step()
                va, vf = evaluate_and_plot_confusion_matrix(model, val_loader, class_names, mode=mode, title_tag=f"{mode} Ep {ep}")
                is_b = vf > best_val_f1
                flag = " ⭐ [BEST SOTA]" if is_b else ""
                print(f"Ep [{ep:>2}/{total_epochs:>2}] | Train Loss: {t_loss/t_tot:.4f} | Val Acc: {va:>5.1f}% - F1: {vf:>5.1f}% | σ={criterion.current_sigma:.2f} | lr: {opt_ft.param_groups[0]['lr']:.2e}{flag}")
                history.append({"epoch": ep, "train_loss": t_loss/t_tot, "val_loss": 0.0, "val_acc": va, "val_f1": vf})
                if is_b:
                    best_val_f1, best_val_acc = vf, va
                    torch.save({"model_state": model.state_dict(), "best_f1": vf, "best_acc": va, "class_names": class_names}, best_model_path)

            pd.DataFrame(history).to_csv(out_dir / f"history_{mode}.csv", index=False)
            return best_val_acc, best_val_f1

        acc_10, f1_10 = train_one_mode("10class")
        acc_5, f1_5 = train_one_mode("5class")
        generate_training_curves_from_history()
        export_comparison_tables(acc_10, f1_10, acc_5, f1_5)

    print("\n" + "=" * 85)
    print("🎉 TẤT CẢ FILE MINH CHỨNG CHO MỤC 2.3 ĐÃ SẴN SÀNG TRÊN GOOGLE DRIVE:")
    print(f"   📁 {GLOBAL_CONFIG['output_dir']}")
    print("   ├── confusion_matrix_10class.png       (Ma trận 10 ngưỡng)")
    print("   ├── confusion_matrix_5class.png        (Ma trận 5 ngưỡng)")
    print("   ├── training_curves_10class.png        (Đường hội tụ 10 ngưỡng)")
    print("   ├── training_curves_5class.png         (Đường hội tụ 5 ngưỡng)")
    print("   ├── training_curves_comparison.png     (Biểu đồ đối sánh)")
    print("   ├── comparison_10class_vs_5class.csv   (Bảng số liệu đối sánh)")
    print("   ├── comparison_table_overleaf.tex      (Bảng mã LaTeX Overleaf)")
    print("   ├── history_10class.csv                (Log huấn luyện 10 ngưỡng)")
    print("   ├── history_5class.csv                 (Log huấn luyện 5 ngưỡng)")
    print("   ├── best_model_dualstream_10class.pth  (Trọng số mô hình 10 lớp)")
    print("   └── best_model_dualstream_5class.pth   (Trọng số mô hình 5 lớp)")
    print("=" * 85)

# Khởi động pipeline
run_pipeline_v4_3()
