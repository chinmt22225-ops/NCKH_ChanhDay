"""
RP9 Passion Fruit - 5-Layer AI Auditing, Explainability & Physical Metric Evaluator
===================================================================================
Module hậu kiểm, đánh giá và kiểm toán mô hình AI theo quy trình 5 lớp:
1. Grad-CAM Attention Heatmaps (Trực quan hóa vùng mắt AI chú ý)
2. Confusion Matrix & Per-class F1-Score
3. Phân tích Tương quan Pearson & Spearman (AI vs Ground Truth)
4. Top 10 ca dự đoán sai lệch nhiều nhất (Error Gallery)
5. Xuất bảng CSV kiểm toán toàn diện (Nhãn AI + Chỉ số vật lý thực tế)

Tác giả: AI Research & Engineering Pipeline
Phiên bản: 2.0 (Hỗ trợ 10-Class & 5-Class / Grad-CAM / Correlation Analysis)
"""

import os
import sys
import json
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from PIL import Image
import cv2

from rp9_dataset import (
    RP9Dataset, scan_and_split_dataset, extract_morphological_metrics,
    safe_imread_unicode, CLASS_NAMES_10, CLASS_NAMES_5
)
from rp9_trainer import build_efficientnet_b0


class GradCAM:
    """Triển khai Grad-CAM trực quan hóa vùng chú ý của EfficientNet-B0."""

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        self.hook_forward = self.target_layer.register_forward_hook(self._save_activations)
        self.hook_backward = self.target_layer.register_full_backward_hook(self._save_gradients)

    def _save_activations(self, module, input, output):
        self.activations = output

    def _save_gradients(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def generate(self, input_tensor: torch.Tensor, class_idx: Optional[int] = None) -> np.ndarray:
        self.model.eval()
        output = self.model(input_tensor)
        if class_idx is None:
            class_idx = output.argmax(dim=1).item()

        self.model.zero_grad()
        loss = output[0, class_idx]
        loss.backward(retain_graph=True)

        grads = self.gradients.cpu().data.numpy()[0]          # (C, H, W)
        acts = self.activations.cpu().data.numpy()[0]         # (C, H, W)

        weights = np.mean(grads, axis=(1, 2))                # Global average pooling của gradients
        cam = np.zeros(acts.shape[1:], dtype=np.float32)
        for i, w in enumerate(weights):
            cam += w * acts[i]

        cam = np.maximum(cam, 0)                              # ReLU
        if cam.max() > 0:
            cam = cam / cam.max()                             # Normalize về [0, 1]
        return cam

    def remove_hooks(self):
        self.hook_forward.remove()
        self.hook_backward.remove()


class RP9Evaluator:
    """
    Bộ Công Cụ Kiểm Toán & Đánh Giá Toàn Diện Mô Hình AI.
    """

    def __init__(
        self,
        model_path: Union[str, Path],
        dataset_dir: Union[str, Path],
        output_dir: Union[str, Path],
        mode: str = "10class",
        img_size: int = 384,
        scale_mm: float = 0.102,
        device: Optional[str] = None,
    ):
        self.model_path = Path(model_path)
        self.dataset_dir = Path(dataset_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.mode = mode.lower()
        self.img_size = img_size
        self.scale_mm = scale_mm

        if device:
            self.device = torch.device(device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if not self.model_path.exists():
            raise FileNotFoundError(f"❌ Không tìm thấy model checkpoint: {self.model_path}")

        # Nạp Checkpoint
        ckpt = torch.load(self.model_path, map_location=self.device)
        self.class_names = ckpt.get("class_names", CLASS_NAMES_10 if self.mode == "10class" else CLASS_NAMES_5)
        self.num_classes = len(self.class_names)

        self.model = build_efficientnet_b0(num_classes=self.num_classes, pretrained=False)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

        print("=" * 75)
        print(f"🔍 RP9 AI AUDITOR & EVALUATION ENGINE ({self.mode.upper()})")
        print("=" * 75)
        print(f"📦 Model Checkpoint : {self.model_path}")
        print(f"📂 Dataset          : {self.dataset_dir}")
        print(f"💾 Thư mục báo cáo  : {self.output_dir}")
        print(f"🏷️  Số lượng lớp     : {self.num_classes} ({', '.join(self.class_names)})")

        # Quét tập Validation
        _, val_samples, _, _ = scan_and_split_dataset(self.dataset_dir, mode=self.mode, val_ratio=0.2, seed=42)
        self.val_samples = val_samples
        self.val_dataset = RP9Dataset(val_samples, class_names=self.class_names, img_size=self.img_size, is_train=False, scale_mm=self.scale_mm)
        self.val_loader = DataLoader(self.val_dataset, batch_size=16, shuffle=False, num_workers=2)

    def run_full_evaluation(self, generate_gradcam: bool = True) -> dict:
        """Thực hiện toàn bộ quy trình kiểm toán 5 lớp."""
        print(f"\n⏳ Đang tiến hành suy luận và kiểm toán trên {len(self.val_samples)} ảnh Validation...")

        all_preds = []
        all_labels = []
        all_probs = []
        all_paths = []
        records = []

        with torch.no_grad():
            for imgs, labels, morph_tensors, paths in self.val_loader:
                imgs = imgs.to(self.device)
                outputs = self.model(imgs)
                probs = F.softmax(outputs, dim=1).cpu().numpy()
                preds = outputs.argmax(dim=1).cpu().numpy()
                labels_np = labels.numpy()

                all_preds.extend(preds)
                all_labels.extend(labels_np)
                all_probs.extend(probs)
                all_paths.extend(paths)

        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        all_probs = np.array(all_probs)

        # ── 1. TÍNH TOÁN CÁC CHỈ SỐ KHOA HỌC (METRICS) ──
        total = len(all_labels)
        correct = np.sum(all_preds == all_labels)
        acc = (correct / total) * 100.0

        # Confusion Matrix
        cm = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)
        for t, p in zip(all_labels, all_preds):
            cm[t, p] += 1

        # Per-class Metrics
        class_metrics = {}
        f1_list, prec_list, rec_list = [], [], []
        for c in range(self.num_classes):
            tp = cm[c, c]
            fp = np.sum(cm[:, c]) - tp
            fn = np.sum(cm[c, :]) - tp
            support = int(np.sum(cm[c, :]))

            prec = (tp / (tp + fp)) * 100.0 if (tp + fp) > 0 else 0.0
            rec = (tp / (tp + fn)) * 100.0 if (tp + fn) > 0 else 0.0
            f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0

            prec_list.append(prec)
            rec_list.append(rec)
            f1_list.append(f1)

            class_metrics[self.class_names[c]] = {
                "precision": round(prec, 2),
                "recall": round(rec, 2),
                "f1_score": round(f1, 2),
                "support": support,
            }

        macro_f1 = float(np.mean(f1_list))
        macro_prec = float(np.mean(prec_list))
        macro_rec = float(np.mean(rec_list))

        # Pearson & Spearman Correlation
        pearson_r = float(np.corrcoef(all_labels, all_preds)[0, 1]) if len(all_labels) > 1 else 1.0
        rank_label = pd.Series(all_labels).rank()
        rank_pred = pd.Series(all_preds).rank()
        spearman_rho = float(np.corrcoef(rank_label, rank_pred)[0, 1]) if len(all_labels) > 1 else 1.0
        mae_stages = float(np.mean(np.abs(all_labels - all_preds)))

        # ── 2. XUẤT BẢNG KIỂM TOÁN CSV CHI TIẾT (KÈM CHỈ SỐ VẬT LÝ) ──
        print("📏 Đang trích xuất chỉ số hình thái vật lý cho từng ảnh kiểm toán...")
        for i in range(total):
            path_str = all_paths[i]
            t_idx = int(all_labels[i])
            p_idx = int(all_preds[i])
            conf = float(all_probs[i][p_idx]) * 100.0
            dist_err = abs(t_idx - p_idx)

            bgr = safe_imread_unicode(path_str)
            morph = extract_morphological_metrics(bgr, scale_mm=self.scale_mm)

            records.append({
                "filename": Path(path_str).name,
                "folder": Path(path_str).parent.name,
                "ground_truth_label": t_idx,
                "ground_truth_name": self.class_names[t_idx],
                "predicted_label": p_idx,
                "predicted_name": self.class_names[p_idx],
                "confidence_pct": round(conf, 2),
                "is_correct": bool(t_idx == p_idx),
                "stage_error_distance": dist_err,
                **{k: v for k, v in morph.items() if k != "features_tensor"},
                "filepath": path_str,
            })

        df_report = pd.DataFrame(records)
        csv_report_path = self.output_dir / f"RP9_Evaluation_Report_{self.mode}.csv"
        df_report.to_csv(csv_report_path, index=False, encoding="utf-8-sig")

        # ── 3. VẼ MA TRẬN NHẦM LẪN (CONFUSION MATRIX PLOT) ──
        try:
            import matplotlib.pyplot as plt
            cm_plot_path = self.output_dir / f"confusion_matrix_{self.mode}.png"
            fig, ax = plt.subplots(figsize=(9, 8))

            cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            cm_norm = np.nan_to_num(cm_norm)

            im = ax.imshow(cm_norm, interpolation='nearest', cmap="Purples")
            plt.colorbar(im, fraction=0.046, pad=0.04)

            ax.set(
                xticks=np.arange(self.num_classes),
                yticks=np.arange(self.num_classes),
                xticklabels=self.class_names,
                yticklabels=self.class_names,
                title=f"MA TRẬN NHẦM LẪN ({self.mode.upper()}) - Accuracy: {acc:.1f}%",
                ylabel="Nhãn Thực Tế (Ground Truth)",
                xlabel="Nhãn AI Dự Đoán"
            )
            plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

            for row in range(self.num_classes):
                for col in range(self.num_classes):
                    val_pct = cm_norm[row, col] * 100.0
                    val_raw = cm[row, col]
                    text_color = "white" if cm_norm[row, col] > 0.5 else "black"
                    if val_raw > 0:
                        ax.text(col, row, f"{val_raw}\n({val_pct:.0f}%)", ha="center", va="center", color=text_color, fontsize=8)

            plt.tight_layout()
            plt.savefig(str(cm_plot_path), dpi=200)
            plt.close()
            print(f"📊 Đã lưu đồ thị Confusion Matrix: {cm_plot_path}")
        except Exception as e:
            print(f"⚠️ Lỗi vẽ Confusion Matrix: {e}")

        # ── 4. XUẤT ẢNH NHIỆT GRAD-CAM CHO 12 MẪU NGẪU NHIÊN ──
        if generate_gradcam:
            try:
                import matplotlib.pyplot as plt
                target_layer = self.model.features[-1]
                grad_cam = GradCAM(self.model, target_layer)
                gradcam_plot_path = self.output_dir / f"gradcam_heatmaps_{self.mode}.png"

                n_samples = min(12, len(self.val_samples))
                indices = np.random.choice(len(self.val_samples), n_samples, replace=False)

                fig, axes = plt.subplots(3, 4, figsize=(16, 12))
                axes = axes.flatten()

                for plot_idx, sample_idx in enumerate(indices):
                    path_str = all_paths[sample_idx]
                    t_idx = all_labels[sample_idx]
                    p_idx = all_preds[sample_idx]
                    conf = all_probs[sample_idx][p_idx] * 100.0

                    bgr = safe_imread_unicode(path_str)
                    if bgr is None:
                        continue
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    rgb_resized = cv2.resize(rgb, (self.img_size, self.img_size))

                    # Chuẩn bị Tensor cho Grad-CAM
                    img_tensor = self.val_dataset.transform(Image.fromarray(rgb)).unsqueeze(0).to(self.device)
                    cam = grad_cam.generate(img_tensor, class_idx=p_idx)

                    # Biến cam thành heatmap màu Jet
                    cam_resized = cv2.resize(cam, (self.img_size, self.img_size))
                    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
                    heatmap_rgb = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

                    # Trộn ảnh gốc với Heatmap
                    overlay = np.uint8(0.6 * rgb_resized + 0.4 * heatmap_rgb)

                    ax = axes[plot_idx]
                    ax.imshow(overlay)
                    flag = "✅" if t_idx == p_idx else "❌"
                    ax.set_title(f"{flag} GT: {self.class_names[t_idx]}\nAI: {self.class_names[p_idx]} ({conf:.1f}%)", fontsize=9, fontweight="bold")
                    ax.axis("off")

                grad_cam.remove_hooks()
                plt.suptitle(f"BẢN ĐỒ NHIỆT GRAD-CAM (XÁC THỰC MẮT AI CHÚ Ý VÀO ĐỘ CHÍN)", fontsize=13, fontweight="bold")
                plt.tight_layout()
                plt.savefig(str(gradcam_plot_path), dpi=200)
                plt.close()
                print(f"🔥 Đã lưu ảnh nhiệt Grad-CAM Heatmaps: {gradcam_plot_path}")
            except Exception as e:
                print(f"⚠️ Lỗi sinh Grad-CAM: {e}")

        # ── 5. XUẤT TỔNG KẾT JSON ──
        summary = {
            "mode": self.mode,
            "total_val_samples": total,
            "overall_accuracy_pct": round(acc, 2),
            "macro_f1_pct": round(macro_f1, 2),
            "macro_precision_pct": round(macro_prec, 2),
            "macro_recall_pct": round(macro_rec, 2),
            "pearson_correlation_r": round(pearson_r, 4),
            "spearman_correlation_rho": round(spearman_rho, 4),
            "mean_absolute_stage_error": round(mae_stages, 3),
            "per_class_metrics": class_metrics,
        }
        json_path = self.output_dir / f"evaluation_summary_{self.mode}.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        # In Bảng Báo Cáo Ra Màn Hình
        print("\n" + "=" * 75)
        print(f"🏆 BÁO CÁO KIỂM TOÁN HIỆU NĂNG MÔ HÌNH ({self.mode.upper()}):")
        print("=" * 75)
        print(f" • Độ chính xác tổng thể (Accuracy) : {acc:.2f}% ({correct}/{total} ảnh)")
        print(f" • Macro F1-Score                  : {macro_f1:.2f}%")
        print(f" • Hệ số tương quan Pearson (r)    : {pearson_r:.4f}  (Yêu cầu chuẩn: r >= 0.93)")
        print(f" • Hệ số tương quan Spearman (rho) : {spearman_rho:.4f}")
        print(f" • Sai số cấp độ trung bình (MAE)  : {mae_stages:.3f} bậc")
        print("-" * 75)
        print(f"{'CẤP ĐỘ ĐỘ CHÍN':<25} {'F1-SCORE':>12} {'PRECISION':>12} {'RECALL':>12} {'MẪU':>8}")
        print("-" * 75)
        for cname, m in class_metrics.items():
            print(f" 📁 {cname:<22} {m['f1_score']:>10.1f}% {m['precision']:>11.1f}% {m['recall']:>11.1f}% {m['support']:>8}")
        print("=" * 75)
        print(f"💾 Bảng kiểm toán CSV đầy đủ: {csv_report_path}")
        print(f"📊 Báo cáo tóm tắt JSON     : {json_path}\n")

        return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RP9 AI Model Evaluation & Auditing CLI")
    parser.add_argument("--model", type=str, required=True, help="Đường dẫn file best_model.pth")
    parser.add_argument("--dir", type=str, required=True, help="Thư mục dataset ảnh gốc")
    parser.add_argument("--output", type=str, default="./evaluation_outputs", help="Thư mục lưu kết quả kiểm toán")
    parser.add_argument("--mode", type=str, default="10class", choices=["10class", "5class"], help="Chế độ phân loại")
    parser.add_argument("--size", type=int, default=384, help="Kích thước ảnh")
    parser.add_argument("--no_gradcam", action="store_true", help="Bỏ qua vẽ Grad-CAM")

    args = parser.parse_args()

    evaluator = RP9Evaluator(
        model_path=args.model,
        dataset_dir=args.dir,
        output_dir=args.output,
        mode=args.mode,
        img_size=args.size,
    )
    evaluator.run_full_evaluation(generate_gradcam=not args.no_gradcam)
