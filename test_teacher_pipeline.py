"""
RP9 Passion Fruit - Test Teacher's Wrinkle Evaluation Pipeline
=============================================================
Thực thi chính xác từng bước trong pipeline của Thầy để đánh giá khách quan:
1. Đọc ảnh RGB
2. Bước 2: Chuyển màu HSV/Lab (kênh V/L), tách nền bằng ngưỡng L/V, trích xuất Bản đồ bóng sáng (Highlight Map)
3. Bước 3: Trích xuất song song: Gabor đa hướng, 2D DWT Level 1 Energy, Frangi Ridge Filter
4. Bước 4: Chuẩn hóa [0, 1] và gộp kênh thành Tensor 6 kênh (Input Cube)
5. Bước 5: Đưa qua CNN 6 kênh (ResNet-18 modified conv1) để chấm điểm
6. Đánh giá định lượng & Trực quan hóa so sánh đa giai đoạn (Đo 1 -> Đo 4)
"""

import os
import sys
import time
import numpy as np
import cv2
import pywt
from skimage.filters import frangi, gabor
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

# Cấu hình UTF-8 cho console
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

def imread_unicode(path):
    """Đọc ảnh hỗ trợ đường dẫn tiếng Việt Unicode."""
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    return img

def run_step2_preprocessing(img_bgr, use_lab=True, l_thresh=None):
    """
    Bước 2: Tiền xử lý & Tách vùng quả (ROI) & Bản đồ bóng sáng
    - Chuyển hệ màu RGB sang Lab (hoặc HSV)
    - Tách kênh L (hoặc V)
    - Tách nền bằng ngưỡng hóa kênh L/V
    - Trích xuất bản đồ bóng sáng (Highlight map)
    """
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    
    if use_lab:
        img_lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2Lab)
        intensity_channel = img_lab[:, :, 0] # L channel (0-255)
    else:
        img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        intensity_channel = img_hsv[:, :, 2] # V channel (0-255)
        
    # Tách nền bằng ngưỡng hóa kênh L/V (theo đề xuất ban đầu)
    if l_thresh is None:
        # Tự động tìm ngưỡng Otsu trên kênh L/V
        _, mask = cv2.threshold(intensity_channel, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        _, mask = cv2.threshold(intensity_channel, l_thresh, 255, cv2.THRESH_BINARY)
        
    # Giữ lại component lớn nhất để loại bỏ nhiễu nền
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if num_labels > 1:
        largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        fruit_mask = (labels == largest_label).astype(np.uint8) * 255
    else:
        fruit_mask = mask
        
    # Áp dụng mask lên kênh L/V
    segmented_intensity = cv2.bitwise_and(intensity_channel, intensity_channel, mask=fruit_mask)
    
    # Bản đồ bóng sáng (Highlight Map): Các điểm ảnh siêu sáng trên vỏ quả
    fruit_pixels = intensity_channel[fruit_mask > 0]
    if len(fruit_pixels) > 0:
        high_thresh = np.percentile(fruit_pixels, 95) # 5% điểm sáng nhất
        highlight_thresh = max(200, high_thresh)
    else:
        highlight_thresh = 220
        
    highlight_map = np.zeros_like(intensity_channel, dtype=np.float32)
    highlight_binary = ((intensity_channel >= highlight_thresh) & (fruit_mask > 0)).astype(np.uint8)
    highlight_map = highlight_binary.astype(np.float32)
    
    # Phân tích thống kê đốm sáng (Connected components)
    num_spots, spot_labels, spot_stats, _ = cv2.connectedComponentsWithStats(highlight_binary)
    num_highlight_fragments = max(0, num_spots - 1)
    spot_areas = spot_stats[1:, cv2.CC_STAT_AREA] if num_spots > 1 else [0]
    max_spot_area = np.max(spot_areas) if len(spot_areas) > 0 else 0
    mean_spot_area = np.mean(spot_areas) if len(spot_areas) > 0 else 0
    
    stats_dict = {
        "num_fragments": int(num_highlight_fragments),
        "max_spot_area": float(max_spot_area),
        "mean_spot_area": float(mean_spot_area),
        "total_highlight_pixels": int(np.sum(highlight_binary))
    }
    
    return img_rgb, intensity_channel, fruit_mask, segmented_intensity, highlight_map, stats_dict

def run_step3_texture_extraction(segmented_intensity, fruit_mask):
    """
    Bước 3: Trích xuất đặc trưng cấu trúc (Song song)
    - Bộ lọc Gabor đa hướng
    - Biến đổi Wavelet 2D (DWT mức 1) năng lượng tần số cao
    - Bộ lọc Ridge (Frangi)
    """
    img_norm = segmented_intensity.astype(np.float32) / 255.0
    h, w = img_norm.shape
    mask_bool = fruit_mask > 0
    
    # 1. Bộ lọc Gabor đa hướng
    gabor_responses = []
    frequencies = [0.1, 0.2]
    angles = [0, np.pi/4, np.pi/2, 3*np.pi/4]
    
    for theta in angles:
        for freq in frequencies:
            filt_real, filt_imag = gabor(img_norm, frequency=freq, theta=theta)
            gabor_magnitude = np.sqrt(filt_real**2 + filt_imag**2)
            gabor_responses.append(gabor_magnitude)
            
    gabor_map = np.max(np.stack(gabor_responses, axis=0), axis=0)
    gabor_map[~mask_bool] = 0.0
    if gabor_map.max() > 0:
        gabor_map = gabor_map / gabor_map.max()
        
    # 2. Biến đổi Wavelet 2D (DWT mức 1)
    coeffs2 = pywt.dwt2(img_norm, 'haar')
    LL, (LH, HL, HH) = coeffs2
    dwt_energy_half = np.sqrt(LH**2 + HL**2 + HH**2)
    dwt_energy_map = cv2.resize(dwt_energy_half, (w, h), interpolation=cv2.INTER_LINEAR)
    dwt_energy_map[~mask_bool] = 0.0
    if dwt_energy_map.max() > 0:
        dwt_energy_map = dwt_energy_map / dwt_energy_map.max()
        
    # 3. Bộ lọc Ridge (Frangi)
    frangi_map = frangi(img_norm, sigmas=range(1, 4, 1), black_ridges=False)
    frangi_map[~mask_bool] = 0.0
    if frangi_map.max() > 0:
        frangi_map = frangi_map / frangi_map.max()
        
    # Số liệu định lượng
    fruit_pixels_count = np.sum(mask_bool)
    mean_dwt_energy = np.sum(dwt_energy_map[mask_bool]) / max(1, fruit_pixels_count)
    mean_frangi_ridge = np.sum(frangi_map[mask_bool]) / max(1, fruit_pixels_count)
    mean_gabor = np.sum(gabor_map[mask_bool]) / max(1, fruit_pixels_count)
    
    stats_dict = {
        "mean_dwt_energy": float(mean_dwt_energy),
        "mean_frangi_ridge": float(mean_frangi_ridge),
        "mean_gabor": float(mean_gabor)
    }
    
    return gabor_map, dwt_energy_map, frangi_map, stats_dict

def run_step4_input_cube(img_rgb, highlight_map, frangi_map, dwt_energy_map, target_size=(384, 384)):
    """
    Bước 4: Gộp kênh dữ liệu (Input Cube)
    """
    rgb_resized = cv2.resize(img_rgb, target_size, interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    hl_resized = cv2.resize(highlight_map, target_size, interpolation=cv2.INTER_NEAREST).astype(np.float32)
    frangi_resized = cv2.resize(frangi_map, target_size, interpolation=cv2.INTER_LINEAR).astype(np.float32)
    dwt_resized = cv2.resize(dwt_energy_map, target_size, interpolation=cv2.INTER_LINEAR).astype(np.float32)
    
    input_cube_np = np.stack([
        rgb_resized[:, :, 0],      # R
        rgb_resized[:, :, 1],      # G
        rgb_resized[:, :, 2],      # B
        hl_resized,                 # Highlight Map
        frangi_resized,             # Ridge Map (Frangi)
        dwt_resized                 # DWT Energy Map
    ], axis=-1)
    
    tensor_6ch = torch.from_numpy(input_cube_np).permute(2, 0, 1).unsqueeze(0).float()
    return input_cube_np, tensor_6ch

class ResNet18_6Channel(nn.Module):
    def __init__(self, mode="regression", num_classes=4):
        super().__init__()
        base_model = resnet18(weights=ResNet18_Weights.DEFAULT)
        old_conv = base_model.conv1
        new_conv = nn.Conv2d(
            in_channels=6,
            out_channels=old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=old_conv.bias is not None
        )
        with torch.no_grad():
            new_conv.weight[:, :3, :, :] = old_conv.weight
            new_conv.weight[:, 3:, :, :] = old_conv.weight.mean(dim=1, keepdim=True).repeat(1, 3, 1, 1)
            
        base_model.conv1 = new_conv
        self.backbone = base_model
        
        in_features = base_model.fc.in_features
        if mode == "regression":
            self.backbone.fc = nn.Sequential(
                nn.Linear(in_features, 128),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(128, 1),
                nn.Sigmoid()
            )
        else:
            self.backbone.fc = nn.Sequential(
                nn.Linear(in_features, 128),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(128, num_classes)
            )
            
    def forward(self, x):
        return self.backbone(x)

def evaluate_all_samples():
    print("=" * 70)
    print("RP9: BAT DAU CHAY THU NGHIEM PIPELINE CUA THAY TREN CAC MAU CHANH DAY")
    print("=" * 70)
    
    samples = [
        ("sample_Đo_1_IMG_2198.JPG", "Dot 1 (Tuoi / Cang bong)"),
        ("sample_Đo_2_IMG_3720.JPG", "Dot 2 (Chom nhan)"),
        ("sample_Đo_3_IMG_3878.JPG", "Dot 3 (Nhan ro ret)"),
        ("sample_Đo_4_IMG_4614.JPG", "Dot 4 (Nhan sau / Teo top)")
    ]
    
    model = ResNet18_6Channel(mode="regression")
    model.eval()
    
    vis_data = []
    
    for filename, label_desc in samples:
        path = os.path.join("d:/NCKH", filename)
        if not os.path.exists(path):
            print(f"Khong tim thay file: {path}")
            continue
            
        t0 = time.time()
        img_bgr = imread_unicode(path)
        if img_bgr is None:
            print(f"Loi doc anh: {path}")
            continue
            
        img_bgr_small = cv2.resize(img_bgr, (512, 512))
        
        # Bước 2
        img_rgb, intensity, mask, seg_int, hl_map, hl_stats = run_step2_preprocessing(img_bgr_small, use_lab=True)
        
        # Bước 3
        t_tex_0 = time.time()
        gabor_map, dwt_map, frangi_map, tex_stats = run_step3_texture_extraction(seg_int, mask)
        t_tex = time.time() - t_tex_0
        
        # Bước 4
        input_cube_np, tensor_6ch = run_step4_input_cube(img_rgb, hl_map, frangi_map, dwt_map, target_size=(384, 384))
        
        # Bước 5
        with torch.no_grad():
            score = model(tensor_6ch).item()
            
        total_time = time.time() - t0
        
        vis_data.append((label_desc, img_rgb, seg_int, hl_map, gabor_map, dwt_map, frangi_map))
        
        print(f"Da xu ly [{label_desc}]:")
        print(f"   - Dom sang: {hl_stats['num_fragments']} dom | Dien tich dom lon nhat: {hl_stats['max_spot_area']}")
        print(f"   - Nang luong DWT tan so cao: {tex_stats['mean_dwt_energy']:.4f}")
        print(f"   - Mat do ranh nep Frangi: {tex_stats['mean_frangi_ridge']:.4f}")
        print(f"   - Thoi gian trich xuat dac trung: {t_tex:.2f}s | Tong thoi gian: {total_time:.2f}s")
        print("-" * 50)
        
    if len(vis_data) > 0:
        fig, axes = plt.subplots(len(vis_data), 6, figsize=(20, 3.5 * len(vis_data)))
        col_titles = ["1. Anh RGB Goc", "2. Kenh L Tach Nen", "3. Ban Do Bong Sang", "4. Gabor Da Huong", "5. Nang Luong DWT", "6. Frangi Ridge"]
        
        for c, title in enumerate(col_titles):
            axes[0, c].set_title(title, fontsize=12, fontweight="bold")
            
        for r, (label_desc, rgb, seg_int, hl, gab, dwt, fran) in enumerate(vis_data):
            axes[r, 0].imshow(rgb)
            axes[r, 0].set_ylabel(label_desc, fontsize=11, fontweight="bold")
            axes[r, 0].axis("on")
            axes[r, 0].set_xticks([])
            axes[r, 0].set_yticks([])
            
            axes[r, 1].imshow(seg_int, cmap="gray")
            axes[r, 1].axis("off")
            
            axes[r, 2].imshow(hl, cmap="hot")
            axes[r, 2].axis("off")
            
            axes[r, 3].imshow(gab, cmap="inferno")
            axes[r, 3].axis("off")
            
            axes[r, 4].imshow(dwt, cmap="magma")
            axes[r, 4].axis("off")
            
            axes[r, 5].imshow(fran, cmap="cividis")
            axes[r, 5].axis("off")
            
        plt.tight_layout()
        output_fig_path = "d:/NCKH/teacher_pipeline_execution_comparison.png"
        plt.savefig(output_fig_path, dpi=200, bbox_inches="tight")
        print(f"Da luu hinh anh truc quan hoa tai: {output_fig_path}")
    print("=" * 70)

if __name__ == "__main__":
    evaluate_all_samples()
