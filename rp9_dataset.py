"""
RP9 Passion Fruit - Multi-Modal PyTorch Dataset & Preprocessing Module (V5.0)
==============================================================================
Module nạp dữ liệu PyTorch thông minh hỗ trợ:
- Trích xuất đồng bộ 12 Đặc trưng Sắc tố Sinh hóa (12-d Biochemical Pigment Profile)
- TĂNG CƯỜNG CHỌN LỌC (Selective Rotation): Chỉ xoay ngẫu nhiên lớp thiểu số (70-80%),
  các lớp đa số giữ nguyên tư thế vật lý tự nhiên của cuống quả.
- Tự động chuẩn hóa kích thước 384x384 / 448x448 ngay trong RAM.

Tác giả: AI Research & Plant Physiology Engineering Pipeline
Phiên bản: 5.0 (Target > 90% Exact Accuracy)
"""

import os
import re
import cv2
import math
import json
import unicodedata
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union, Set
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchvision.transforms as T

from rp9_color_extractor import extract_lab_hsv_color_prior_12d


CLASS_MAPPING_10 = {
    "0-10": 0, "0%-10%": 0, "0-10%": 0, "0_10": 0, "0_10%": 0, "0 - 10": 0, "0 - 10%": 0,
    "10-20": 1, "10%-20%": 1, "10-20%": 1, "10_20": 1, "10_20%": 1, "10 - 20": 1, "10 - 20%": 1,
    "20-30": 2, "20%-30%": 2, "20-30%": 2, "20_30": 2, "20_30%": 2, "20 - 30": 2, "20 - 30%": 2,
    "30-40": 3, "30%-40%": 3, "30-40%": 3, "30_40": 3, "30_40%": 3, "30 - 40": 3, "30 - 40%": 3,
    "40-50": 4, "40%-50%": 4, "40-50%": 4, "40_50": 4, "40_50%": 4, "40 - 50": 4, "40 - 50%": 4,
    "50-60": 5, "50%-60%": 5, "50-60%": 5, "50_60": 5, "50_60%": 5, "50 - 60": 5, "50 - 60%": 5,
    "60-70": 6, "60%-70%": 6, "60-70%": 6, "60_70": 6, "60_70%": 6, "60 - 70": 6, "60 - 70%": 6,
    "70-80": 7, "70%-80%": 7, "70-80%": 7, "70_80": 7, "70_80%": 7, "70 - 80": 7, "70 - 80%": 7,
    "80-90": 8, "80%-90%": 8, "80-90%": 8, "80_90": 8, "80_90%": 8, "80 - 90": 8, "80 - 90%": 8,
    "90-100": 9, "90%-100%": 9, "90-100%": 9, "90_100": 9, "90_100%": 9, "90 - 100": 9, "90 - 100%": 9,
}

CLASS_NAMES_10 = [
    "0-10%", "10-20%", "20-30%", "30-40%", "40-50%",
    "50-60%", "60-70%", "70-80%", "80-90%", "90-100%"
]

CLASS_MAPPING_5 = {
    "0-10": 0, "0%-10%": 0, "0-10%": 0, "0_10": 0, "10-20": 0, "10%-20%": 0, "10-20%": 0, "10_20": 0,
    "20-30": 1, "20%-30%": 1, "20-30%": 1, "20_30": 1, "30-40": 1, "30%-40%": 1, "30-40%": 1, "30_40": 1,
    "40-50": 2, "40%-50%": 2, "40-50%": 2, "40_50": 2, "50-60": 2, "50%-60%": 2, "50-60%": 2, "50_60": 2,
    "60-70": 3, "60%-70%": 3, "60-70%": 3, "60_70": 3, "70-80": 3, "70%-80%": 3, "70-80%": 3, "70_80": 3,
    "80-90": 4, "80%-90%": 4, "80-90%": 4, "80_90": 4, "90-100": 4, "90%-100%": 4, "90-100%": 4, "90_100": 4,
}

CLASS_NAMES_5 = [
    "0-20% (Xanh)", "20-40% (Ửng tím)", "40-60% (Nửa chín)",
    "60-80% (Chín tới)", "80-100% (Chín muồi)"
]

PATTERNS_10 = [
    (re.compile(r'(?<!\d)90\s*[-_]\s*100(?!\d)'), 9),
    (re.compile(r'(?<!\d)80\s*[-_]\s*90(?!\d)'), 8),
    (re.compile(r'(?<!\d)70\s*[-_]\s*80(?!\d)'), 7),
    (re.compile(r'(?<!\d)60\s*[-_]\s*70(?!\d)'), 6),
    (re.compile(r'(?<!\d)50\s*[-_]\s*60(?!\d)'), 5),
    (re.compile(r'(?<!\d)40\s*[-_]\s*50(?!\d)'), 4),
    (re.compile(r'(?<!\d)30\s*[-_]\s*40(?!\d)'), 3),
    (re.compile(r'(?<!\d)20\s*[-_]\s*30(?!\d)'), 2),
    (re.compile(r'(?<!\d)10\s*[-_]\s*20(?!\d)'), 1),
    (re.compile(r'(?<!\d)0\s*[-_]\s*10(?!\d)'), 0),
]

PATTERNS_5 = [
    (re.compile(r'(?<!\d)(?:80\s*[-_]\s*90|90\s*[-_]\s*100|80\s*[-_]\s*100)(?!\d)'), 4),
    (re.compile(r'(?<!\d)(?:60\s*[-_]\s*70|70\s*[-_]\s*80|60\s*[-_]\s*80)(?!\d)'), 3),
    (re.compile(r'(?<!\d)(?:40\s*[-_]\s*50|50\s*[-_]\s*60|40\s*[-_]\s*60)(?!\d)'), 2),
    (re.compile(r'(?<!\d)(?:20\s*[-_]\s*30|30\s*[-_]\s*40|20\s*[-_]\s*40)(?!\d)'), 1),
    (re.compile(r'(?<!\d)(?:0\s*[-_]\s*10|10\s*[-_]\s*20|0\s*[-_]\s*20)(?!\d)'), 0),
]

def match_folder_to_class(folder_parts, mode: str = "10class"):
    """
    Ánh xạ thư mục vào nhãn lớp chuẩn xác 100%, triệt tiêu hoàn toàn lỗi va chạm chuỗi con.
    Sử dụng regex negative lookaround (?<!\\d) và (?!\\d) để '0-10' không bao giờ match nhầm '90-100'.
    """
    patterns = PATTERNS_10 if mode == "10class" else PATTERNS_5
    for part in reversed(folder_parts):
        p = unicodedata.normalize("NFC", part).strip().lower()
        for pat, lbl in patterns:
            if pat.search(p):
                return lbl
    return None


class RP9Dataset(Dataset):
    def __init__(
        self,
        samples: List[Tuple[Path, int]],
        class_names: List[str],
        img_size: int = 384,
        is_train: bool = True,
        rotate_minority_only: bool = True,
        minority_class_keywords: Tuple[str, ...] = ("70-80", "70%-80%", "70-80%"),
    ):
        self.samples = samples
        self.class_names = class_names
        self.img_size = img_size
        self.is_train = is_train
        self.rotate_minority_only = rotate_minority_only

        # Xác định chỉ số của các lớp thiểu số cần xoay
        self.minority_class_indices: Set[int] = set()
        for idx, cname in enumerate(class_names):
            clean_cname = unicodedata.normalize("NFC", cname).strip().lower()
            if any(kw in clean_cname for kw in minority_class_keywords):
                self.minority_class_indices.add(idx)

        # 1. Transform riêng cho Lớp thiểu số (Xoay tròn 0-180 độ để nhân mẫu)
        self.transform_minority_train = T.Compose([
            T.RandomRotation(degrees=180),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomVerticalFlip(p=0.5),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        # 2. Transform cho Lớp đa số (GIỮ NGUYÊN HƯỚNG QUẢ, chỉ lật nhẹ)
        self.transform_standard_train = T.Compose([
            T.RandomHorizontalFlip(p=0.5),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        # 3. Transform tập Validation
        self.transform_val = T.Compose([
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, torch.Tensor, str]:
        path, label = self.samples[idx]
        try:
            p = Path(path)
            bgr = cv2.imdecode(np.frombuffer(p.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                bgr = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
            else:
                bgr = cv2.resize(bgr, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
        except Exception:
            bgr = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)

        # Trích xuất 12 đặc trưng sắc tố sinh hóa
        color_vec_12d, _ = extract_lab_hsv_color_prior_12d(bgr)
        color_tensor = torch.tensor(color_vec_12d, dtype=torch.float32)

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)

        if self.is_train:
            if self.rotate_minority_only:
                if label in self.minority_class_indices:
                    img_tensor = self.transform_minority_train(pil_img)
                else:
                    img_tensor = self.transform_standard_train(pil_img)
            else:
                img_tensor = self.transform_standard_train(pil_img)
        else:
            img_tensor = self.transform_val(pil_img)

        return img_tensor, label, color_tensor, str(path)


def scan_and_split_dataset(
    dataset_dir: Union[str, Path],
    mode: str = "10class",
    val_ratio: float = 0.2,
    seed: int = 42,
) -> Tuple[List[Tuple[Path, int]], List[Tuple[Path, int]], List[str], np.ndarray]:
    root = Path(dataset_dir)
    mapping = CLASS_MAPPING_10 if mode == "10class" else CLASS_MAPPING_5
    class_names = CLASS_NAMES_10 if mode == "10class" else CLASS_NAMES_5
    num_classes = len(class_names)

    all_files = sorted(list(root.rglob("*")))
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp"}
    img_files = [
        f for f in all_files 
        if f.is_file() and f.suffix.lower() in valid_exts 
        and not f.name.startswith(".") and "__MACOSX" not in f.parts
    ]

    label_buckets: Dict[int, List[Path]] = {c: [] for c in range(num_classes)}
    unmapped_count = 0

    for f in img_files:
        matched_label = match_folder_to_class(f.parent.parts, mode=mode)
        if matched_label is not None:
            label_buckets[matched_label].append(f)
        else:
            unmapped_count += 1


    print("\n" + "=" * 65)
    print(f"📊 BÁO CÁO PHÂN BỐ DỮ LIỆU ({mode.upper()} - {root})")
    print("=" * 65)
    total_found = 0
    for c in range(num_classes):
        cnt = len(label_buckets[c])
        total_found += cnt
        print(f" • Lớp {c} [{class_names[c]:<20}]: {cnt:>5} ảnh")
    print("-" * 65)
    print(f"👉 TỔNG CỘNG: {total_found} ảnh hợp lệ.")
    print("=" * 65 + "\n")

    np.random.seed(seed)
    train_samples, val_samples = [], []

    for c in range(num_classes):
        files = label_buckets[c]
        if len(files) == 0:
            continue
        perm = np.random.permutation(len(files))
        n_val = max(1, int(round(len(files) * val_ratio))) if len(files) > 1 else 0
        for idx in perm[n_val:]:
            train_samples.append((files[idx], c))
        for idx in perm[:n_val]:
            val_samples.append((files[idx], c))

    total_train = len(train_samples)
    train_class_counts = np.zeros(num_classes, dtype=np.float32)
    for _, lbl in train_samples:
        train_class_counts[lbl] += 1

    class_weights = np.zeros(num_classes, dtype=np.float32)
    for c in range(num_classes):
        if train_class_counts[c] > 0:
            class_weights[c] = total_train / (num_classes * train_class_counts[c])
        else:
            class_weights[c] = 1.0

    return train_samples, val_samples, class_names, class_weights


def get_weighted_sampler(train_samples: List[Tuple[Path, int]], num_classes: int) -> WeightedRandomSampler:
    class_counts = np.zeros(num_classes, dtype=np.float32)
    for _, lbl in train_samples:
        class_counts[lbl] += 1

    sample_weights = []
    for _, lbl in train_samples:
        sample_weights.append(1.0 / max(1.0, class_counts[lbl]))

    sample_weights = torch.DoubleTensor(sample_weights)
    sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)
    return sampler
