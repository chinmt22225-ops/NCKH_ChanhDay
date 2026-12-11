"""
RP9 Passion Fruit - EfficientNet-B0 Two-Stage Training Engine
==============================================================
Module huấn luyện mô hình EfficientNet-B0 với quy trình 2 giai đoạn:
1. Warmup (Đóng băng backbone, luyện classifier head)
2. Full Fine-tuning (Mở toàn bộ mạng, Cosine Annealing, Class-Weighted Loss)
Hỗ trợ lưu Checkpoint kép, học tiếp tục (--resume), và tự động ngắt Early Stopping.

Tác giả: AI Research & Engineering Pipeline
Phiên bản: 2.0 (Hỗ trợ 10-Class & 5-Class / Mixed Precision / Google Colab)
"""

import os
import sys
import time
import json
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
import torchvision.models as models
from torchvision.models import EfficientNet_B0_Weights

from rp9_dataset import RP9Dataset, scan_and_split_dataset, get_weighted_sampler


def build_efficientnet_b0(num_classes: int, pretrained: bool = True) -> nn.Module:
    """Khởi tạo EfficientNet-B0 với classifier head tùy biến."""
    if pretrained:
        weights = EfficientNet_B0_Weights.DEFAULT
        model = models.efficientnet_b0(weights=weights)
    else:
        model = models.efficientnet_b0(weights=None)

    in_features = model.classifier[1].in_features  # 1280
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.4, inplace=True),
        nn.Linear(in_features, num_classes)
    )
    return model


def set_backbone_trainable(model: nn.Module, trainable: bool = True):
    """Đóng băng hoặc mở khóa các tầng backbone."""
    for param in model.features.parameters():
        param.requires_grad = trainable


class RP9Trainer:
    """
    Engine Huấn luyện EfficientNet-B0 Chuyên nghiệp.
    """

    def __init__(
        self,
        dataset_dir: Union[str, Path],
        output_dir: Union[str, Path],
        mode: str = "10class",
        img_size: int = 384,
        batch_size: int = 32,
        warmup_epochs: int = 5,
        fine_tune_epochs: int = 30,
        lr_warmup: float = 1e-3,
        lr_fine_tune: float = 1e-4,
        weight_decay: float = 1e-4,
        label_smoothing: float = 0.1,
        patience: int = 10,
        num_workers: int = 4,
        device: Optional[str] = None,
    ):
        self.dataset_dir = Path(dataset_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.mode = mode.lower()
        self.img_size = img_size
        self.batch_size = batch_size
        self.warmup_epochs = warmup_epochs
        self.fine_tune_epochs = fine_tune_epochs
        self.total_epochs = warmup_epochs + fine_tune_epochs
        self.lr_warmup = lr_warmup
        self.lr_fine_tune = lr_fine_tune
        self.weight_decay = weight_decay
        self.label_smoothing = label_smoothing
        self.patience = patience
        self.num_workers = num_workers

        if device:
            self.device = torch.device(device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        print("=" * 75)
        print(f"🚀 RP9 EFFICIENTNET-B0 TRAINING ENGINE ({self.mode.upper()})")
        print("=" * 75)
        print(f"📂 Dữ liệu nguồn    : {self.dataset_dir}")
        print(f"💾 Thư mục đầu ra   : {self.output_dir}")
        print(f"🖥️  Thiết bị chạy    : {self.device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
        print(f"🖼️  Kích thước ảnh   : {self.img_size}x{self.img_size} px")
        print(f"📦 Batch Size       : {self.batch_size}")
        print(f"⏱️  Tổng số Epochs   : {self.total_epochs} ({self.warmup_epochs} Warmup + {self.fine_tune_epochs} Fine-tuning)")

        # 1. Quét và chia dữ liệu
        train_samples, val_samples, class_names, class_weights = scan_and_split_dataset(
            dataset_dir=self.dataset_dir,
            mode=self.mode,
            val_ratio=0.2,
            seed=42
        )
        self.class_names = class_names
        self.num_classes = len(class_names)
        self.class_weights = torch.tensor(class_weights, dtype=torch.float32).to(self.device)

        print(f"📊 Tập Train: {len(train_samples)} ảnh | Tập Val: {len(val_samples)} ảnh | {self.num_classes} Lớp")

        # 2. Tạo Datasets & DataLoaders (Chỉ xoay lớp 70-80)
        train_dataset = RP9Dataset(train_samples, class_names=self.class_names, img_size=self.img_size, is_train=True, rotate_minority_only=True)
        val_dataset = RP9Dataset(val_samples, class_names=self.class_names, img_size=self.img_size, is_train=False)

        sampler = get_weighted_sampler(train_samples, self.num_classes)
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            sampler=sampler,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available(),
            drop_last=False
        )
        self.val_loader = DataLoader(
            val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available(),
            drop_last=False
        )

        # 3. Khởi tạo Mô hình & Hàm Loss
        self.model = build_efficientnet_b0(num_classes=self.num_classes, pretrained=True).to(self.device)
        self.criterion = nn.CrossEntropyLoss(
            weight=self.class_weights,
            label_smoothing=self.label_smoothing
        )
        self.scaler = GradScaler(enabled=torch.cuda.is_available())

    def train_one_epoch(self, optimizer: torch.optim.Optimizer) -> Tuple[float, float]:
        """Huấn luyện 1 epoch."""
        self.model.train()
        total_loss, correct, total = 0.0, 0, 0

        for imgs, labels, _, _ in self.train_loader:
            imgs = imgs.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            optimizer.zero_grad()
            with autocast(enabled=torch.cuda.is_available()):
                outputs = self.model(imgs)
                loss = self.criterion(outputs, labels)

            self.scaler.scale(loss).backward()
            self.scaler.step(optimizer)
            self.scaler.update()

            total_loss += loss.item() * imgs.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        epoch_loss = total_loss / max(1, total)
        epoch_acc = (correct / max(1, total)) * 100.0
        return epoch_loss, epoch_acc

    @torch.no_grad()
    def evaluate(self) -> Tuple[float, float, float]:
        """Đánh giá trên tập Validation (Loss, Accuracy, Macro F1)."""
        self.model.eval()
        total_loss, correct, total = 0.0, 0, 0
        all_preds, all_labels = [], []

        for imgs, labels, _, _ in self.val_loader:
            imgs = imgs.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            with autocast(enabled=torch.cuda.is_available()):
                outputs = self.model(imgs)
                loss = self.criterion(outputs, labels)

            total_loss += loss.item() * imgs.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

        val_loss = total_loss / max(1, total)
        val_acc = (correct / max(1, total)) * 100.0

        # Tính Macro F1
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        f1_list = []
        for c in range(self.num_classes):
            tp = np.sum((all_preds == c) & (all_labels == c))
            fp = np.sum((all_preds == c) & (all_labels != c))
            fn = np.sum((all_preds != c) & (all_labels == c))
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * (prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
            f1_list.append(f1)
        val_f1_macro = float(np.mean(f1_list)) * 100.0

        return val_loss, val_acc, val_f1_macro

    def run(self, resume_path: Optional[Union[str, Path]] = None):
        """Chạy toàn bộ quy trình 2 giai đoạn (Warmup -> Fine-tuning)."""
        start_epoch = 1
        best_val_f1 = 0.0
        best_epoch = 0
        patience_counter = 0
        history = []

        best_model_path = self.output_dir / f"best_model_{self.mode}.pth"
        latest_ckpt_path = self.output_dir / f"latest_checkpoint_{self.mode}.pth"

        # Resume nếu có
        if resume_path and Path(resume_path).exists():
            print(f"🔄 Đang nạp lại checkpoint: {resume_path}")
            ckpt = torch.load(resume_path, map_location=self.device)
            self.model.load_state_dict(ckpt["model_state_dict"])
            start_epoch = ckpt.get("epoch", 0) + 1
            best_val_f1 = ckpt.get("best_val_f1", 0.0)
            print(f"✅ Nạp thành công! Tiếp tục từ Epoch {start_epoch}")

        # ────────────────────────────────────────────────────────
        # GIAI ĐOẠN 1: WARMUP CLASSIFIER HEAD
        # ────────────────────────────────────────────────────────
        if start_epoch <= self.warmup_epochs:
            print(f"\n❄️  [GIAI ĐOẠN 1: WARMUP] Đóng băng Backbone ({self.warmup_epochs} Epochs, lr={self.lr_warmup})")
            set_backbone_trainable(self.model, trainable=False)
            optimizer_warmup = torch.optim.AdamW(
                self.model.classifier.parameters(),
                lr=self.lr_warmup,
                weight_decay=self.weight_decay
            )

            for epoch in range(start_epoch, self.warmup_epochs + 1):
                t0 = time.time()
                train_loss, train_acc = self.train_one_epoch(optimizer_warmup)
                val_loss, val_acc, val_f1 = self.evaluate()
                elapsed = time.time() - t0

                print(f"Epoch [{epoch:>2}/{self.total_epochs:>2}] (Warmup) | "
                      f"Train Loss: {train_loss:.4f} - Acc: {train_acc:>5.1f}% | "
                      f"Val Loss: {val_loss:.4f} - Acc: {val_acc:>5.1f}% - Macro F1: {val_f1:>5.1f}% | {elapsed:.1f}s")

                history.append({
                    "epoch": epoch, "stage": "warmup",
                    "train_loss": round(train_loss, 4), "train_acc": round(train_acc, 2),
                    "val_loss": round(val_loss, 4), "val_acc": round(val_acc, 2),
                    "val_f1_macro": round(val_f1, 2), "lr": self.lr_warmup
                })

                if val_f1 > best_val_f1:
                    best_val_f1 = val_f1
                    best_epoch = epoch
                    torch.save({
                        "epoch": epoch, "mode": self.mode, "model_state_dict": self.model.state_dict(),
                        "class_names": self.class_names, "best_val_f1": best_val_f1, "img_size": self.img_size
                    }, best_model_path)

            start_epoch = self.warmup_epochs + 1

        # ────────────────────────────────────────────────────────
        # GIAI ĐOẠN 2: FULL FINE-TUNING (UNFREEZE BACKBONE)
        # ────────────────────────────────────────────────────────
        print(f"\n🔥 [GIAI ĐOẠN 2: FINE-TUNING] Mở toàn bộ mạng ({self.fine_tune_epochs} Epochs, lr={self.lr_fine_tune})")
        set_backbone_trainable(self.model, trainable=True)
        optimizer_ft = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.lr_fine_tune,
            weight_decay=self.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer_ft,
            T_max=self.fine_tune_epochs,
            eta_min=1e-6
        )

        for epoch in range(start_epoch, self.total_epochs + 1):
            t0 = time.time()
            current_lr = optimizer_ft.param_groups[0]["lr"]
            train_loss, train_acc = self.train_one_epoch(optimizer_ft)
            val_loss, val_acc, val_f1 = self.evaluate()
            scheduler.step()
            elapsed = time.time() - t0

            is_best = val_f1 > best_val_f1
            flag = " ⭐ [BEST]" if is_best else ""
            print(f"Epoch [{epoch:>2}/{self.total_epochs:>2}] | "
                  f"Train Loss: {train_loss:.4f} - Acc: {train_acc:>5.1f}% | "
                  f"Val Loss: {val_loss:.4f} - Acc: {val_acc:>5.1f}% - Macro F1: {val_f1:>5.1f}% | "
                  f"lr: {current_lr:.2e} | {elapsed:.1f}s{flag}")

            history.append({
                "epoch": epoch, "stage": "fine-tuning",
                "train_loss": round(train_loss, 4), "train_acc": round(train_acc, 2),
                "val_loss": round(val_loss, 4), "val_acc": round(val_acc, 2),
                "val_f1_macro": round(val_f1, 2), "lr": current_lr
            })

            # Lưu checkpoint tốt nhất
            if is_best:
                best_val_f1 = val_f1
                best_epoch = epoch
                patience_counter = 0
                torch.save({
                    "epoch": epoch, "mode": self.mode, "model_state_dict": self.model.state_dict(),
                    "class_names": self.class_names, "best_val_f1": best_val_f1, "img_size": self.img_size
                }, best_model_path)
            else:
                patience_counter += 1

            # Lưu latest checkpoint để resume
            torch.save({
                "epoch": epoch, "mode": self.mode, "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": optimizer_ft.state_dict(), "scheduler_state_dict": scheduler.state_dict(),
                "class_names": self.class_names, "best_val_f1": best_val_f1, "img_size": self.img_size
            }, latest_ckpt_path)

            # Early Stopping
            if patience_counter >= self.patience:
                print(f"\n🛑 Kích hoạt Early Stopping: val_f1 không cải thiện sau {self.patience} epochs liên tiếp.")
                break

        # Lưu Lịch Sử Huấn Luyện
        df_history = pd.DataFrame(history)
        csv_history_path = self.output_dir / f"training_history_{self.mode}.csv"
        df_history.to_csv(csv_history_path, index=False, encoding="utf-8-sig")

        print("\n" + "=" * 75)
        print(f"🎉 HOÀN THÀNH HUẤN LUYỆN ({self.mode.upper()})!")
        print(f" 🏆 Best Val Macro F1: {best_val_f1:.2f}% tại Epoch {best_epoch}")
        print(f" 💾 Model tốt nhất đã lưu: {best_model_path}")
        print(f" 📊 File lịch sử học CSV : {csv_history_path}")
        print("=" * 75 + "\n")

        return best_model_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RP9 EfficientNet-B0 Two-Stage Training CLI")
    parser.add_argument("--dir", type=str, required=True, help="Thư mục dataset (chứa ảnh đã crop)")
    parser.add_argument("--output", type=str, default="./training_outputs", help="Thư mục lưu mô hình và kết quả")
    parser.add_argument("--mode", type=str, default="10class", choices=["10class", "5class"], help="Chế độ phân loại (10class hoặc 5class)")
    parser.add_argument("--size", type=int, default=384, help="Kích thước ảnh đầu vào (mặc định 384 px)")
    parser.add_argument("--batch", type=int, default=32, help="Kích thước batch size (mặc định 32)")
    parser.add_argument("--warmup", type=int, default=5, help="Số epochs warmup (mặc định 5)")
    parser.add_argument("--epochs", type=int, default=30, help="Số epochs fine-tuning (mặc định 30)")
    parser.add_argument("--resume", type=str, default=None, help="Đường dẫn file checkpoint để học tiếp")

    args = parser.parse_args()

    trainer = RP9Trainer(
        dataset_dir=args.dir,
        output_dir=args.output,
        mode=args.mode,
        img_size=args.size,
        batch_size=args.batch,
        warmup_epochs=args.warmup,
        fine_tune_epochs=args.epochs,
    )
    trainer.run(resume_path=args.resume)
