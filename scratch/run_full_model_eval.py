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
from sklearn.metrics import confusion_matrix, classification_report, f1_score, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Import architecture and components from test_eval_setup
from test_eval_setup import (
    RP9_LDL_DualStreamModel, 
    extract_continuous_color_histogram, 
    match_folder_to_class, 
    resolve_continuous_ripeness
)

CLASS_NAMES_10 = ["0-10%", "10-20%", "20-30%", "30-40%", "40-50%", "50-60%", "60-70%", "70-80%", "80-90%", "90-100%"]
CLASS_NAMES_5 = ["0-20% (Xanh)", "20-40% (Ửng tím)", "40-60% (Nửa chín)", "60-80% (Chín tới)", "80-100% (Chín muồi)"]

# Dataset loader
dataset_dir = Path("Chanh_Day_Standard_Cropped_1024")
all_image_paths = sorted(list(dataset_dir.rglob("*.JPG")) + list(dataset_dir.rglob("*.jpg")) + list(dataset_dir.rglob("*.png")))
print(f"Total dataset images found: {len(all_image_paths)}")

# Prepare transforms
img_transform = T.Compose([
    T.ToPILImage(),
    T.Resize((384, 384)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def evaluate_model(ckpt_path, mode="10class"):
    num_classes = 10 if mode == "10class" else 5
    class_names = CLASS_NAMES_10 if mode == "10class" else CLASS_NAMES_5
    step = 100.0 / num_classes
    centers = torch.linspace(step / 2.0, 100.0 - step / 2.0, num_classes).to(device)

    model = RP9_LDL_DualStreamModel(num_classes=num_classes, hist_dim=70).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    state_dict = ckpt['model_state'] if 'model_state' in ckpt else ckpt
    model.load_state_dict(state_dict)
    model.eval()

    all_true_class = []
    all_pred_class = []
    all_true_r = []
    all_pred_r = []
    all_probs = []
    all_losses = []
    all_kl = []
    all_emd = []
    all_reg = []
    
    # Gaussian ground truth sigma = 4.0%
    sigma = 4.0

    print(f"\n{'='*70}\nEvaluating [{mode.upper()}] model: {ckpt_path}\n{'='*70}")

    for img_path in all_image_paths:
        parts = img_path.parts
        label_idx = match_folder_to_class(parts, mode=mode)
        if label_idx is None:
            continue

        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        bgr_384 = cv2.resize(bgr, (384, 384), interpolation=cv2.INTER_AREA)
        color_hist = extract_continuous_color_histogram(bgr_384)
        true_r = resolve_continuous_ripeness(label_idx, color_hist, num_classes=num_classes)

        rgb_384 = cv2.cvtColor(bgr_384, cv2.COLOR_BGR2RGB)
        tensor_img = img_transform(rgb_384).unsqueeze(0).to(device)
        tensor_hist = torch.tensor(color_hist, dtype=torch.float32).unsqueeze(0).to(device)

        with torch.no_grad():
            # Test-time augmentation (TTA: original + hflip)
            out1 = model(tensor_img, tensor_hist)
            out2 = model(torch.flip(tensor_img, dims=[-1]), tensor_hist)
            logits = ((out1 + out2) / 2.0) / 0.75 # temp 0.75
            probs = F.softmax(logits, dim=-1)
            pred_r = torch.sum(probs * centers, dim=-1).item()
            pred_class = torch.argmax(probs, dim=-1).item()

            # Target Gaussian distribution
            diff = centers.unsqueeze(0) - torch.tensor([true_r], device=device).unsqueeze(1)
            t_dist = torch.exp(- (diff ** 2) / (2.0 * (sigma ** 2)))
            t_dist = t_dist / (torch.sum(t_dist, dim=-1, keepdim=True) + 1e-9)

            # Compute losses
            kl = -torch.sum(t_dist * F.log_softmax(logits, dim=-1), dim=-1).item()
            cdf_t = torch.cumsum(t_dist, dim=-1)
            cdf_p = torch.cumsum(probs, dim=-1)
            emd = torch.sum((cdf_t - cdf_p) ** 2, dim=-1).item()
            reg = abs(pred_r - true_r)
            total_loss = kl + 0.50 * emd + 0.05 * reg

        all_true_class.append(label_idx)
        all_pred_class.append(pred_class)
        all_true_r.append(true_r)
        all_pred_r.append(pred_r)
        all_probs.append(probs.cpu().numpy()[0])
        all_losses.append(total_loss)
        all_kl.append(kl)
        all_emd.append(emd)
        all_reg.append(reg)

    y_true = np.array(all_true_class)
    y_pred = np.array(all_pred_class)
    r_true = np.array(all_true_r)
    r_pred = np.array(all_pred_r)

    # Metrics
    exact_acc = accuracy_score(y_true, y_pred) * 100.0
    off_by_1_acc = np.mean(np.abs(y_true - y_pred) <= 1) * 100.0
    mae = np.mean(np.abs(r_true - r_pred))
    rmse = np.sqrt(np.mean((r_true - r_pred) ** 2))
    macro_f1 = f1_score(y_true, y_pred, average='macro') * 100.0
    weighted_f1 = f1_score(y_true, y_pred, average='weighted') * 100.0

    mean_loss = np.mean(all_losses)
    mean_kl = np.mean(all_kl)
    mean_emd = np.mean(all_emd)

    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))

    print(f"--- RESULTS FOR {mode.upper()} ---")
    print(f"Total Samples Evaluated: {len(y_true)}")
    print(f"Top-1 Exact Accuracy   : {exact_acc:.2f}% ({np.sum(y_true == y_pred)}/{len(y_true)})")
    print(f"Adjacent Off-by-1 Acc  : {off_by_1_acc:.2f}% ({np.sum(np.abs(y_true - y_pred) <= 1)}/{len(y_true)})")
    print(f"Macro F1-Score         : {macro_f1:.2f}%")
    print(f"Weighted F1-Score      : {weighted_f1:.2f}%")
    print(f"Continuous MAE         : {mae:.2f}%")
    print(f"Continuous RMSE        : {rmse:.2f}%")
    print(f"Compound LDL Loss      : {mean_loss:.4f} (KL: {mean_kl:.4f}, EMD: {mean_emd:.4f})")
    
    print("\nConfusion Matrix:")
    print(cm)

    # Specific check for 0-10 vs 90-100 confusion
    if mode == "10class":
        conf_0_9 = cm[0, 9] # True 0-10, pred 90-100
        conf_9_0 = cm[9, 0] # True 90-100, pred 0-10
        print(f"\n[CHECK 10-CLASS] Misclassified 0-10 -> 90-100: {conf_0_9} ({conf_0_9/cm[0].sum()*100:.2f}%)")
        print(f"[CHECK 10-CLASS] Misclassified 90-100 -> 0-10: {conf_9_0} ({conf_9_0/cm[9].sum()*100:.2f}%)")
        if conf_0_9 == 0 and conf_9_0 == 0:
            print(">> KET LUAN 10 LOP: HOAN TOAN KHONG BI NHAM LAN GIUA 0-10 VA 90-100! (0% error)")
        else:
            print(f">> CANH BAO: BI NHAM LAN GIUA 0-10 VA 90-100!")
    elif mode == "5class":
        conf_0_4 = cm[0, 4] # True 0-20, pred 80-100
        conf_4_0 = cm[4, 0] # True 80-100, pred 0-20
        print(f"\n[CHECK 5-CLASS] Misclassified 0-20 (Chua chin) -> 80-100 (Chin muoi): {conf_0_4}")
        print(f"[CHECK 5-CLASS] Misclassified 80-100 (Chin muoi) -> 0-20 (Chua chin): {conf_4_0}")
        if conf_0_4 == 0 and conf_4_0 == 0:
            print(">> KET LUAN 5 LOP: HOAN TOAN KHONG BI NHAM LAN GIUA 0-20 VA 80-100! (0% error)")
        else:
            print(f">> CANH BAO: BI NHAM LAN GIUA 0-20 VA 80-100!")

    return {
        "mode": mode,
        "exact_acc": exact_acc,
        "off_by_1_acc": off_by_1_acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "mae": mae,
        "rmse": rmse,
        "loss": mean_loss,
        "kl": mean_kl,
        "emd": mean_emd,
        "cm": cm,
        "y_true": y_true,
        "y_pred": y_pred,
        "r_true": r_true,
        "r_pred": r_pred,
        "probs": np.array(all_probs),
        "class_names": class_names
    }

print("Running 10-class model evaluation...")
res_10 = evaluate_model("scratch/best_model_dualstream_ldl_10class.pth", mode="10class")

print("\nRunning 5-class model evaluation...")
res_5 = evaluate_model("scratch/best_model_dualstream_ldl_5class.pth", mode="5class")
