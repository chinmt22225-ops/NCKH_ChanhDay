"""
RP9 Passion Fruit - SOTA V6.0 Clean Dual-Stream Training Engine
================================================================
Kiến trúc tinh hoa Late Fusion Concat (1280 + 32 = 1312-d):
1. Backbone SOTA: EfficientNet-V2-S (Fused-MBConv)
2. Nhánh Color Prior 5-d có SNR cao nhất
3. Hàm mất mát Refined Annealed Gaussian Sharpening Loss
4. Suy luận 4-View TTA kết hợp Temperature Scaling (T=0.75)

Tác giả: AI Research & Plant Physiology Engineering Pipeline
Phiên bản: 6.0 (Clean Dual-Stream Architecture)
"""

import os
import sys
import time
import json
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch._utils
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.models import efficientnet_v2_s, EfficientNet_V2_S_Weights

from rp9_dataset import RP9Dataset, scan_and_split_dataset, get_weighted_sampler
from rp9_color_extractor import extract_clean_color_prior_5d


class RefinedAnnealedGaussianLossV6(nn.Module):
    def __init__(
        self,
        num_classes: int,
        sigma_start: float = 0.55,
        sigma_end: float = 0.28,
        label_smooth_eps: float = 0.025,
        weight: Optional[torch.Tensor] = None
    ):
        super().__init__()
        self.num_classes = num_classes
        self.sigma_start = sigma_start
        self.sigma_end = sigma_end
        self.current_sigma = sigma_start
        self.label_smooth_eps = label_smooth_eps
        self.weight = weight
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
        soft_targets = self.soft_labels.to(logits.device)[targets]
        if self.alpha_sharpen > 0:
            one_hot = torch.zeros_like(logits).scatter_(1, targets.unsqueeze(1), 1.0)
            smoothed = one_hot * (1.0 - self.label_smooth_eps) + (self.label_smooth_eps / self.num_classes)
            targets_mixed = (1.0 - self.alpha_sharpen) * soft_targets + self.alpha_sharpen * smoothed
        else:
            targets_mixed = soft_targets

        loss = -torch.sum(targets_mixed * F.log_softmax(logits, dim=-1), dim=-1)
        if self.weight is not None:
            loss = loss * self.weight.to(logits.device)[targets]
        return loss.mean()


class RP9DualStreamModelV6(nn.Module):
    def __init__(self, num_classes: int = 10, pretrained: bool = True):
        super().__init__()
        weights = EfficientNet_V2_S_Weights.DEFAULT if pretrained else None
        base_model = efficientnet_v2_s(weights=weights)
        self.features = base_model.features
        self.avgpool = base_model.avgpool
        
        self.color_branch = nn.Sequential(
            nn.Linear(5, 32),
            nn.BatchNorm1d(32),
            nn.SiLU(inplace=True),
            nn.Linear(32, 32),
            nn.BatchNorm1d(32),
            nn.SiLU(inplace=True),
        )
        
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
