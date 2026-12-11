import sys
import os
import math
import re
import unicodedata
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import efficientnet_v2_s
from torchvision import transforms as T
import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, classification_report, f1_score

# 1. Define Model Architecture
class RP9_LDL_DualStreamModel(nn.Module):
    def __init__(self, num_classes: int = 10, hist_dim: int = 70):
        super().__init__()
        self.num_classes = num_classes
        base_model = efficientnet_v2_s(weights=None)
        self.features = base_model.features
        self.avgpool = base_model.avgpool

        self.color_branch = nn.Sequential(
            nn.Linear(hist_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.SiLU(inplace=True),
        )

        self.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(1280 + 64, 256),
            nn.LayerNorm(256),
            nn.SiLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(256, num_classes)
        )

        step = 100.0 / num_classes
        self.register_buffer("centers", torch.linspace(step / 2.0, 100.0 - step / 2.0, num_classes))

    def forward(self, imgs: torch.Tensor, color_hists: torch.Tensor = None) -> torch.Tensor:
        deep_feats = torch.flatten(self.avgpool(self.features(imgs)), 1)
        if color_hists is None:
            color_hists = torch.zeros((imgs.size(0), 70), device=imgs.device, dtype=torch.float32)
        color_feats = self.color_branch(color_hists)
        combined = torch.cat([deep_feats, color_feats], dim=1)
        return self.classifier(combined)

# 2. Extract Color Histogram
def extract_continuous_color_histogram(bgr_384: np.ndarray, num_bins_a: int = 32, num_bins_b: int = 16, num_bins_h: int = 16) -> np.ndarray:
    total_dim = num_bins_a + num_bins_b + num_bins_h + 6
    if bgr_384 is None or bgr_384.size == 0:
        return np.zeros(total_dim, dtype=np.float32)

    gray = cv2.cvtColor(bgr_384, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(bgr_384, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr_384, cv2.COLOR_BGR2LAB)

    _, thresh_otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fruit_mask = cv2.morphologyEx(thresh_otsu, cv2.MORPH_CLOSE, kernel)
    fruit_bool = fruit_mask > 0

    total_pixels = int(np.sum(fruit_bool))
    if total_pixels < 50:
        fruit_bool = gray > 10
        total_pixels = int(np.sum(fruit_bool))
        if total_pixels == 0:
            return np.zeros(total_dim, dtype=np.float32)

    a_vals = lab[:, :, 1].astype(np.float32)[fruit_bool] - 128.0
    b_vals = lab[:, :, 2].astype(np.float32)[fruit_bool] - 128.0
    h_vals = hsv[:, :, 0].astype(np.float32)[fruit_bool]

    hist_a, _ = np.histogram(a_vals, bins=num_bins_a, range=(-50.0, 50.0), density=True)
    hist_b, _ = np.histogram(b_vals, bins=num_bins_b, range=(-30.0, 50.0), density=True)
    hist_h, _ = np.histogram(h_vals, bins=num_bins_h, range=(0.0, 180.0), density=True)

    moments = np.array([
        np.mean(a_vals), np.std(a_vals),
        np.mean(b_vals), np.std(b_vals),
        np.mean(h_vals), np.std(h_vals)
    ], dtype=np.float32)

    hist_a = hist_a / (np.sum(hist_a) + 1e-7)
    hist_b = hist_b / (np.sum(hist_b) + 1e-7)
    hist_h = hist_h / (np.sum(hist_h) + 1e-7)

    return np.concatenate([hist_a, hist_b, hist_h, moments]).astype(np.float32)

# 3. Label Resolver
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

def match_folder_to_class(folder_parts, mode="10class"):
    patterns = PATTERNS_10 if mode == "10class" else PATTERNS_5
    for part in reversed(folder_parts):
        p = unicodedata.normalize("NFC", part).strip().lower()
        for pat, lbl in patterns:
            if pat.search(p):
                return lbl
    return None

def resolve_continuous_ripeness(label_idx: int, color_hist: np.ndarray, num_classes: int = 10) -> float:
    step = 100.0 / num_classes
    mean_a = float(color_hist[-6]) if color_hist is not None and len(color_hist) >= 6 else 0.0
    a_norm = np.clip((mean_a + 25.0) / 50.0, 0.0, 1.0)
    bin_min = label_idx * step
    bin_max = (label_idx + 1) * step
    margin = step * 0.15
    return float(np.clip(bin_min + margin + a_norm * (step - 2.0 * margin), bin_min, bin_max))

print("Script components loaded successfully.")
