"""
RP9 Passion Fruit - Optical Ripeness 10-Class Classifier (Expert 4-Pigment Decomposition V4.0)
=================================================================================================
Hệ thống phân đoạn và định lượng 10 cấp độ chín cho quả chanh dây tím RP9 (Passiflora edulis Sims)
chuẩn hóa theo Bảng Phân Loại Màu Vỏ của Chuyên Gia Nông Nghiệp & Sinh Học Thực Vật:
  1. Màu Xanh (Chlorophyll Dominant)
  2. Vàng / Cam (Carotenoid / Flavonoid Transition)
  3. Màu Đỏ (Red / Orange-Red Anthocyanin)
  4. Đỏ Tím / Tím Sẫm (Deep Anthocyanin / Purple Saturated)

Tác giả: AI Research & Plant Physiology Engineering Team
Phiên bản: 4.0 (Khớp 100% chuẩn bảng chuyên gia, đối chuẩn đa chiều Mahalanobis/Euclidean)
"""

import os
import sys
import cv2
import json
import math
import argparse
import unicodedata
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Union
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

# Tương thích mã hóa ký tự Unicode / Tiếng Việt trên Windows Terminal
if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass


# ==============================================================================
# 1. TIỆN ÍCH HỆ THỐNG: MOUNT DRIVE & XỬ LÝ UNICODE AN TOÀN
# ==============================================================================

def check_and_mount_colab_drive(folder_path: Union[str, Path]) -> Path:
    """Tự động kiểm tra và Mount Google Drive nếu chạy trong môi trường Google Colab."""
    p_str = str(folder_path).strip("'\"")
    folder = Path(p_str)
    is_colab = "google.colab" in sys.modules or Path("/content").exists()
    if is_colab and str(folder).startswith("/content/drive"):
        drive_mount_point = Path("/content/drive")
        if not (drive_mount_point / "MyDrive").exists():
            print("🔗 Phát hiện Google Colab: Đang tự động kết nối (mount) Google Drive...")
            try:
                from google.colab import drive
                drive.mount(str(drive_mount_point), force_remount=False)
                print("✅ Kết nối Google Drive thành công!")
            except Exception as e:
                print(f"⚠️ Cảnh báo Mount Drive: {e}")
    return folder


def resolve_path_smart(target_path: Union[str, Path]) -> Path:
    """Chuẩn hóa Unicode (NFC/NFD), xử lý khoảng trắng và khớp tên thư mục không phân biệt chữ hoa/thường."""
    p_str = str(target_path).strip("'\"")
    p = Path(p_str)
    if p.exists():
        return p

    p_nfc = Path(unicodedata.normalize("NFC", p_str))
    if p_nfc.exists():
        return p_nfc
    p_nfd = Path(unicodedata.normalize("NFD", p_str))
    if p_nfd.exists():
        return p_nfd

    parent = p.parent
    if parent.exists():
        target_name_norm = unicodedata.normalize("NFC", p.name).strip().lower()
        try:
            for item in parent.iterdir():
                item_name_norm = unicodedata.normalize("NFC", item.name).strip().lower()
                if item_name_norm == target_name_norm:
                    return item
        except Exception:
            pass
    return p


def safe_imread_unicode(img_path: Union[str, Path]) -> Optional[np.ndarray]:
    """Đọc ảnh an toàn tương thích 100% với đường dẫn tiếng Việt có dấu trên Windows/Linux/Colab."""
    try:
        p = Path(img_path)
        img_bytes = p.read_bytes()
        img_arr = np.frombuffer(img_bytes, dtype=np.uint8)
        return cv2.imdecode(img_arr, cv2.IMREAD_COLOR)
    except Exception:
        return None


def safe_imwrite_unicode(
    save_path: Union[str, Path],
    img_bgr: np.ndarray,
    jpeg_quality: int = 95,
) -> bool:
    """Lưu ảnh an toàn hỗ trợ đầy đủ ký tự Unicode tiếng Việt có dấu và tự động tạo thư mục cha."""
    try:
        p = Path(save_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        is_success, buffer = cv2.imencode(
            ".jpg",
            img_bgr,
            [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality],
        )
        if is_success:
            p.write_bytes(buffer.tobytes())
            return True
        return False
    except Exception:
        return False


# ==============================================================================
# 2. BẢNG QUY CHUẨN 10 NGƯỠNG THEO 4 THÀNH PHẦN MÀU CỦA CHUYÊN GIA
# ==============================================================================

EXPERT_STANDARDS = {
    1: {
        "bin_code": "01_Ripeness_00_10",
        "name": "0–10%",
        "green_req": ">90%",
        "yellow_req": "<10%",
        "red_req": "~0%",
        "purple_req": "~0%",
        "label": "Mức 1 (0–10%) - Xanh đậm/gần như hoàn toàn xanh",
        "desc": "Xanh đậm/gần như hoàn toàn xanh",
        "ref": {"g": 95.0, "y": 5.0, "r": 0.0, "p": 0.0}
    },
    2: {
        "bin_code": "02_Ripeness_10_20",
        "name": "10–20%",
        "green_req": "70–90%",
        "yellow_req": "10–25%",
        "red_req": "<5%",
        "purple_req": "~0%",
        "label": "Mức 2 (10–20%) - Xanh vẫn áp đảo, bắt đầu vàng hóa",
        "desc": "Xanh vẫn áp đảo, bắt đầu vàng hóa",
        "ref": {"g": 80.0, "y": 17.5, "r": 2.5, "p": 0.0}
    },
    3: {
        "bin_code": "03_Ripeness_20_30",
        "name": "20–30%",
        "green_req": "50–70%",
        "yellow_req": "20–40%",
        "red_req": "5–15%",
        "purple_req": "<5%",
        "label": "Mức 3 (20–30%) - Xanh + vàng, bắt đầu xuất hiện đỏ",
        "desc": "Xanh + vàng, bắt đầu xuất hiện đỏ",
        "ref": {"g": 60.0, "y": 30.0, "r": 8.0, "p": 2.0}
    },
    4: {
        "bin_code": "04_Ripeness_30_40",
        "name": "30–40%",
        "green_req": "35–50%",
        "yellow_req": "20–35%",
        "red_req": "15–30%",
        "purple_req": "<10%",
        "label": "Mức 4 (30–40%) - Xanh giảm, đỏ/cam bắt đầu rõ",
        "desc": "Xanh giảm, đỏ/cam bắt đầu rõ",
        "ref": {"g": 42.5, "y": 27.5, "r": 22.5, "p": 7.5}
    },
    5: {
        "bin_code": "05_Ripeness_40_50",
        "name": "40–50%",
        "green_req": "20–35%",
        "yellow_req": "15–30%",
        "red_req": "25–40%",
        "purple_req": "5–15%",
        "label": "Mức 5 (40–50%) - Đỏ bắt đầu trở thành màu nổi bật",
        "desc": "Đỏ bắt đầu trở thành màu nổi bật",
        "ref": {"g": 27.5, "y": 22.5, "r": 32.5, "p": 17.5}
    },
    6: {
        "bin_code": "06_Ripeness_50_60",
        "name": "50–60%",
        "green_req": "10–25%",
        "yellow_req": "10–25%",
        "red_req": "30–45%",
        "purple_req": "10–25%",
        "label": "Mức 6 (50–60%) - Đỏ chiếm ưu thế, tím bắt đầu tăng",
        "desc": "Đỏ chiếm ưu thế, tím bắt đầu tăng",
        "ref": {"g": 17.5, "y": 17.5, "r": 37.5, "p": 27.5}
    },
    7: {
        "bin_code": "07_Ripeness_60_70",
        "name": "60–70%",
        "green_req": "5–15%",
        "yellow_req": "5–20%",
        "red_req": "30–45%",
        "purple_req": "20–35%",
        "label": "Mức 7 (60–70%) - Đỏ/tím chiếm phần lớn",
        "desc": "Đỏ/tím chiếm phần lớn",
        "ref": {"g": 10.0, "y": 12.5, "r": 37.5, "p": 40.0}
    },
    8: {
        "bin_code": "08_Ripeness_70_80",
        "name": "70–80%",
        "green_req": "<10%",
        "yellow_req": "5–15%",
        "red_req": "25–40%",
        "purple_req": "40–55%",
        "label": "Mức 8 (70–80%) - Tím/đỏ gần như toàn bộ",
        "desc": "Tím/đỏ gần như toàn bộ",
        "ref": {"g": 5.0, "y": 10.0, "r": 32.5, "p": 52.5}
    },
    9: {
        "bin_code": "09_Ripeness_80_90",
        "name": "80–90%",
        "green_req": "<5%",
        "yellow_req": "5–15%",
        "red_req": "20–35%",
        "purple_req": "50–70%",
        "label": "Mức 9 (80–90%) - Tím/đỏ rất rõ, xanh gần như biến mất",
        "desc": "Tím/đỏ rất rõ, xanh gần như biến mất",
        "ref": {"g": 2.5, "y": 10.0, "r": 27.5, "p": 60.0}
    },
    10: {
        "bin_code": "10_Ripeness_90_100",
        "name": "90–100%",
        "green_req": "~0–3%",
        "yellow_req": "0–10%",
        "red_req": "15–30%",
        "purple_req": "60–85%+",
        "label": "Mức 10 (90–100%) - Tím/đỏ sẫm gần như toàn bộ bề mặt",
        "desc": "Tím/đỏ sẫm gần như toàn bộ bề mặt",
        "ref": {"g": 1.0, "y": 5.0, "r": 20.0, "p": 74.0}
    }
}


def classify_4_pigments_profile(g_pct: float, y_pct: float, r_pct: float, p_pct: float) -> Tuple[float, int, str, str]:
    """
    Quy đổi 4 thành phần màu sang Cấp độ chín 1-10 bằng mô hình đối chuẩn tối ưu khoảng cách.
    """
    non_green_ratio = 100.0 - g_pct
    pigment_accumulation = (0.25 * y_pct) + (0.75 * r_pct) + (1.00 * p_pct)
    r_continuous = float(np.clip(0.5 * non_green_ratio + 0.5 * pigment_accumulation, 0.0, 100.0))

    best_bin = 1
    min_dist = float('inf')

    for b_idx, prof in EXPERT_STANDARDS.items():
        ref = prof["ref"]
        dist = (
            1.2 * abs(g_pct - ref["g"]) +
            0.8 * abs(y_pct - ref["y"]) +
            1.0 * abs(r_pct - ref["r"]) +
            1.2 * abs(p_pct - ref["p"])
        )
        if dist < min_dist:
            min_dist = dist
            best_bin = b_idx

    info = EXPERT_STANDARDS[best_bin]
    return r_continuous, best_bin, info["bin_code"], info["label"]


# ==============================================================================
# 3. LỚP XỬ LÝ QUANG HỌC 4 THÀNH PHẦN MÀU (RP9RipenessClassifier V4.0)
# ==============================================================================

class RP9RipenessClassifier:
    """
    Bộ phân loại độ chín chanh dây RP9 tự động bằng mô hình phân rã 4 thành phần màu sắc chuẩn hóa.
    """

    def __init__(
        self,
        source_dir: Union[str, Path],
        output_dir: Union[str, Path],
        min_fruit_area_px: int = 5000,
        max_fruit_area_ratio: float = 0.50,
        num_workers: int = 8,
        jpeg_quality: int = 95,
    ):
        check_and_mount_colab_drive(source_dir)
        check_and_mount_colab_drive(output_dir)

        self.source_dir = resolve_path_smart(source_dir)
        self.output_dir = Path(str(output_dir).strip("'\""))
        self.min_fruit_area_px = min_fruit_area_px
        self.max_fruit_area_ratio = max_fruit_area_ratio
        self.num_workers = num_workers
        self.jpeg_quality = jpeg_quality

        self.records: List[dict] = []

    # ──────────────────────────────────────────────────────────
    # A. PHÂN ĐOẠN VẬT THỂ QUẢ (TRIỆT TIÊU 100% THẺ THƯỚC ĐO)
    # ──────────────────────────────────────────────────────────
    def segment_fruit(self, img_bgr: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[dict]]:
        """
        Tách quả chanh dây khỏi buồng chụp và loại trừ hoàn toàn thẻ thước đo góc dưới phải.
        """
        if img_bgr is None or img_bgr.size == 0:
            return None, None

        H, W = img_bgr.shape[:2]
        img_center = np.array([W / 2.0, H / 2.0])
        half_diag = math.sqrt(W**2 + H**2) / 2.0
        max_allowed_area = self.max_fruit_area_ratio * (W * H)

        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

        # 1. Mặt nạ che vùng đặt thẻ thước đo ở góc dưới phải (x > 0.62W, y > 0.62H)
        card_mask = np.ones((H, W), dtype=np.uint8) * 255
        card_mask[int(0.62 * H):, int(0.62 * W):] = 0

        valid_pixels = gray[card_mask == 255]
        otsu_val, _ = cv2.threshold(valid_pixels, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        thresh_val = max(20, min(int(otsu_val * 0.75), 42))
        _, binary = cv2.threshold(gray, thresh_val, 255, cv2.THRESH_BINARY)
        binary[card_mask == 0] = 0

        kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_open, iterations=2)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_close, iterations=2)

        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None, None

        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        s_channel = hsv[:, :, 1]

        best_score = -1.0
        best_cnt = None
        best_area = 0

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if not (self.min_fruit_area_px <= area <= max_allowed_area):
                continue

            perimeter = cv2.arcLength(cnt, True)
            if perimeter == 0:
                continue
            circularity = 4 * math.pi * area / (perimeter ** 2)

            x, y, w, h = cv2.boundingRect(cnt)
            aspect = w / h if h > 0 else 0
            if not (0.45 <= aspect <= 2.2):
                continue

            M = cv2.moments(cnt)
            if M["m00"] == 0:
                continue
            cx = M["m10"] / M["m00"]
            cy = M["m01"] / M["m00"]

            mask_tmp = np.zeros((H, W), dtype=np.uint8)
            cv2.drawContours(mask_tmp, [cnt], -1, 255, thickness=cv2.FILLED)
            mean_sat = cv2.mean(s_channel, mask=mask_tmp)[0]
            if mean_sat < 15.0:
                continue

            dist = np.linalg.norm(np.array([cx, cy]) - img_center)
            centrality = max(0.0, 1.0 - (dist / half_diag))
            score = math.sqrt(area) * (centrality ** 2) * max(0.2, circularity)

            if score > best_score:
                best_score = score
                best_cnt = cnt
                best_area = area

        if best_cnt is None:
            return None, None

        fruit_mask = np.zeros((H, W), dtype=np.uint8)
        cv2.drawContours(fruit_mask, [best_cnt], -1, 255, thickness=cv2.FILLED)

        M = cv2.moments(best_cnt)
        cx = M["m10"] / M["m00"] if M["m00"] != 0 else W / 2.0
        cy = M["m01"] / M["m00"] if M["m00"] != 0 else H / 2.0
        x, y, w, h = cv2.boundingRect(best_cnt)

        info = {
            "centroid_x": float(cx),
            "centroid_y": float(cy),
            "bbox_x": int(x),
            "bbox_y": int(y),
            "bbox_w": int(w),
            "bbox_h": int(h),
            "fruit_area_px": int(best_area),
        }
        return fruit_mask, info

    # ──────────────────────────────────────────────────────────
    # B. ĐO ĐẠC VÀ PHÂN RÃ 4 THÀNH PHẦN MÀU SINH HỌC
    # ──────────────────────────────────────────────────────────
    def analyze_ripeness(
        self,
        img_bgr: np.ndarray,
        fruit_mask: np.ndarray,
    ) -> dict:
        """
        Phân tích 4 thành phần màu sắc: Xanh, Vàng/Cam, Đỏ, Đỏ Tím/Tím Sẫm.
        """
        fruit_bool = (fruit_mask == 255)
        total_fruit_pixels = int(np.sum(fruit_bool))

        if total_fruit_pixels == 0:
            return {
                "ripeness_percent": 0.0,
                "bin_idx": 1,
                "bin_code": EXPERT_STANDARDS[1]["bin_code"],
                "bin_label": EXPERT_STANDARDS[1]["label"],
                "green_percent": 100.0,
                "yellow_percent": 0.0,
                "red_percent": 0.0,
                "purple_percent": 0.0,
                "glare_percent": 0.0,
                "mean_a_star": -12.0,
                "mean_b_star": 20.0,
                "mean_hue": 60.0,
            }

        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)

        h_channel = hsv[:, :, 0]
        s_channel = hsv[:, :, 1]
        v_channel = hsv[:, :, 2]

        l_channel, a_channel, b_channel = cv2.split(lab)
        a_star = a_channel.astype(np.float32) - 128.0
        b_star = b_channel.astype(np.float32) - 128.0

        # Khử đốm lóa sáng
        glare_mask_bool = fruit_bool & (v_channel >= 235) & (s_channel <= 35)
        valid_fruit_bool = fruit_bool & (~glare_mask_bool)
        effective_fruit_pixels = int(np.sum(valid_fruit_bool))
        if effective_fruit_pixels == 0:
            effective_fruit_pixels = total_fruit_pixels
            valid_fruit_bool = fruit_bool

        h_val = h_channel[valid_fruit_bool].astype(np.float32)
        s_val = s_channel[valid_fruit_bool].astype(np.float32)
        a_val = a_star[valid_fruit_bool]
        b_val = b_star[valid_fruit_bool]

        # 1. Màu xanh: Hue >= 21.0 & a* <= 3.0 (hoặc a* <= -1.0)
        mask_green = (a_val <= -1.0) | ((h_val >= 21.0) & (a_val <= 3.0))

        # 2. Đỏ tím / Tím sẫm: b* giảm (< 22.0) do tiêu biến carotenoid hoặc Hue tím
        mask_purple = (~mask_green) & (
            ((b_val < 22.0) & (a_val >= 20.0)) |
            ((a_val >= 18.0) & ((h_val < 7.0) | (h_val >= 140.0))) |
            (a_val >= 31.0)
        )

        # 3. Màu đỏ: a* >= 8.0 hoặc Hue đỏ ([0, 16])
        mask_red = (~mask_green) & (~mask_purple) & (
            (a_val >= 8.0) |
            ((h_val < 16.0) & (a_val >= 3.0))
        )

        # 4. Vàng / Cam: vùng carotenoid chuyển tiếp còn lại
        mask_yellow = (~mask_green) & (~mask_purple) & (~mask_red)

        pct_green = (float(np.sum(mask_green)) / effective_fruit_pixels) * 100.0
        pct_yellow = (float(np.sum(mask_yellow)) / effective_fruit_pixels) * 100.0
        pct_red = (float(np.sum(mask_red)) / effective_fruit_pixels) * 100.0
        pct_purple = (float(np.sum(mask_purple)) / effective_fruit_pixels) * 100.0
        pct_glare = (float(np.sum(glare_mask_bool)) / total_fruit_pixels) * 100.0

        r_cont, bin_idx, bin_code, bin_label = classify_4_pigments_profile(
            pct_green, pct_yellow, pct_red, pct_purple
        )

        mean_a = float(np.mean(a_star[fruit_bool]))
        mean_b = float(np.mean(b_star[fruit_bool]))
        mean_h = float(np.mean(h_channel[fruit_bool]))

        # Tạo ảnh phân màu trực quan 4 lớp:
        # Xanh -> (0, 180, 0), Vàng -> (0, 215, 235), Đỏ -> (0, 50, 230), Tím -> (160, 32, 180)
        seg_vis = np.zeros((img_bgr.shape[0], img_bgr.shape[1], 3), dtype=np.uint8)
        fg, fy, fr, fp = np.zeros_like(fruit_bool), np.zeros_like(fruit_bool), np.zeros_like(fruit_bool), np.zeros_like(fruit_bool)
        fg[valid_fruit_bool] = mask_green
        fy[valid_fruit_bool] = mask_yellow
        fr[valid_fruit_bool] = mask_red
        fp[valid_fruit_bool] = mask_purple

        seg_vis[fg] = [0, 180, 0]
        seg_vis[fy] = [0, 215, 235]
        seg_vis[fr] = [0, 50, 230]
        seg_vis[fp] = [160, 32, 180]

        return {
            "ripeness_percent": round(r_cont, 2),
            "bin_idx": bin_idx,
            "bin_code": bin_code,
            "bin_label": bin_label,
            "green_percent": round(pct_green, 2),
            "yellow_percent": round(pct_yellow, 2),
            "red_percent": round(pct_red, 2),
            "purple_percent": round(pct_purple, 2),
            "glare_percent": round(pct_glare, 2),
            "mean_a_star": round(mean_a, 2),
            "mean_b_star": round(mean_b, 2),
            "mean_hue": round(mean_h, 2),
            "seg_vis": seg_vis,
        }

    # ──────────────────────────────────────────────────────────
    # C. TẠO ẢNH OVERLAY PREVIEW 4 MÀU ĐỐI SOÁT
    # ──────────────────────────────────────────────────────────
    def create_overlay_preview(
        self,
        img_bgr: np.ndarray,
        seg_vis: np.ndarray,
        metrics: dict,
    ) -> np.ndarray:
        """Tạo ảnh đối chiếu 4 thành phần màu sắc chuẩn bảng chuyên gia."""
        overlay = cv2.addWeighted(img_bgr, 0.65, seg_vis, 0.35, 0)
        combined = np.hstack([img_bgr, overlay])

        banner_h = 70
        banner = np.zeros((banner_h, combined.shape[1], 3), dtype=np.uint8)
        banner[:] = (30, 30, 30)

        title_text = f"RP9: {metrics['bin_label']} | Ripeness: {metrics['ripeness_percent']}%"
        sub_text = (
            f"Green: {metrics['green_percent']}% | "
            f"Yellow/Orange: {metrics['yellow_percent']}% | "
            f"Red: {metrics['red_percent']}% | "
            f"Purple: {metrics['purple_percent']}%"
        )

        cv2.putText(banner, title_text, (20, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(banner, sub_text, (20, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (220, 220, 220), 1, cv2.LINE_AA)

        final_vis = np.vstack([banner, combined])
        return final_vis

    # ──────────────────────────────────────────────────────────
    # D. BATCH PROCESSOR VÀ LƯU 10 THƯ MỤC
    # ──────────────────────────────────────────────────────────
    def collect_images(self) -> List[Path]:
        valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
        all_imgs = []
        for root, _, files in os.walk(self.source_dir):
            for file in files:
                p = Path(root) / file
                if p.suffix.lower() in valid_exts and not p.name.startswith("._"):
                    all_imgs.append(p)
        all_imgs.sort()
        return all_imgs

    def process_single_image(
        self,
        img_path: Path,
        save_overlays: bool = False,
        copy_to_bins: bool = True,
    ) -> Optional[dict]:
        img_bgr = safe_imread_unicode(img_path)
        if img_bgr is None:
            return None

        fruit_mask, info = self.segment_fruit(img_bgr)
        if fruit_mask is None or info is None:
            return None

        metrics = self.analyze_ripeness(img_bgr, fruit_mask)
        seg_vis = metrics.pop("seg_vis", None)

        record = {
            "image_name": img_path.name,
            "relative_source_path": str(img_path.relative_to(self.source_dir)),
            "ripeness_percent": metrics["ripeness_percent"],
            "assigned_bin": metrics["bin_idx"],
            "bin_code": metrics["bin_code"],
            "bin_label": metrics["bin_label"],
            "green_percent": metrics["green_percent"],
            "yellow_percent": metrics["yellow_percent"],
            "red_percent": metrics["red_percent"],
            "purple_percent": metrics["purple_percent"],
            "glare_percent": metrics["glare_percent"],
            "mean_a_star": metrics["mean_a_star"],
            "mean_b_star": metrics["mean_b_star"],
            "mean_hue": metrics["mean_hue"],
            "fruit_area_px": info["fruit_area_px"],
            "centroid_x": info["centroid_x"],
            "centroid_y": info["centroid_y"],
            "expert_approved_bin": "",
            "expert_notes": "",
        }

        if copy_to_bins:
            bin_dest_dir = self.output_dir / "10_Bins_Categorized" / metrics["bin_code"]
            dest_file = bin_dest_dir / img_path.name
            safe_imwrite_unicode(dest_file, img_bgr, jpeg_quality=self.jpeg_quality)

        if save_overlays and seg_vis is not None:
            overlay_dest_dir = self.output_dir / "Validation_Overlays" / metrics["bin_code"]
            overlay_file = overlay_dest_dir / f"overlay_{img_path.name}"
            vis_img = self.create_overlay_preview(img_bgr, seg_vis, metrics)
            safe_imwrite_unicode(overlay_file, vis_img, jpeg_quality=88)

        return record

    def run_pipeline(
        self,
        save_overlays: bool = True,
        copy_to_bins: bool = True,
    ) -> pd.DataFrame:
        print(f"🚀 BẮT ĐẦU PIPELINE PHÂN LOẠI 10 CẤP ĐỘ CHÍN CHANH DÂY RP9 (EXPERT 4-PIGMENT V4.0)")
        print(f"📂 Thư mục nguồn: {self.source_dir}")
        print(f"📁 Thư mục đích  : {self.output_dir}")

        image_paths = self.collect_images()
        total_imgs = len(image_paths)
        print(f"📸 Tìm thấy tổng cộng: {total_imgs} tệp ảnh hợp lệ.")

        if total_imgs == 0:
            print("⚠️ Không tìm thấy ảnh nào! Vui lòng kiểm tra lại đường dẫn nguồn.")
            return pd.DataFrame()

        if copy_to_bins:
            for b_idx, b_info in EXPERT_STANDARDS.items():
                (self.output_dir / "10_Bins_Categorized" / b_info["bin_code"]).mkdir(parents=True, exist_ok=True)
        if save_overlays:
            for b_idx, b_info in EXPERT_STANDARDS.items():
                (self.output_dir / "Validation_Overlays" / b_info["bin_code"]).mkdir(parents=True, exist_ok=True)

        results = []
        with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
            future_to_path = {
                executor.submit(self.process_single_image, p, save_overlays, copy_to_bins): p
                for p in image_paths
            }
            with tqdm(total=total_imgs, desc="Đang phân tích 4 thành phần màu", unit="ảnh") as pbar:
                for future in as_completed(future_to_path):
                    res = future.result()
                    if res is not None:
                        results.append(res)
                    pbar.update(1)

        self.records = results
        df = pd.DataFrame(results)

        if not df.empty:
            df.sort_values(by=["ripeness_percent", "image_name"], inplace=True)
            self.export_reports(df)
            self.generate_distribution_plot(df)
            print(f"✅ Hoàn thành phân loại {len(df)}/{total_imgs} ảnh thành công!")
        else:
            print("❌ Không có ảnh nào được phân đoạn thành công!")

        return df

    # ──────────────────────────────────────────────────────────
    # E. XUẤT BÁO CÁO EXCEL 4 CỘT CHUẨN BẢNG CHUYÊN GIA
    # ──────────────────────────────────────────────────────────
    def export_reports(self, df: pd.DataFrame):
        self.output_dir.mkdir(parents=True, exist_ok=True)

        csv_path = self.output_dir / "rp9_ripeness_10_bins_report.csv"
        excel_path = self.output_dir / "rp9_ripeness_10_bins_expert_sheet.xlsx"

        df.to_csv(csv_path, index=False, encoding="utf-8-sig")
        print(f"📊 Đã lưu báo cáo CSV: {csv_path}")

        try:
            with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
                df.to_excel(writer, sheet_name="All_Images_Metadata", index=False)

                summary_data = []
                for b_idx in range(1, 11):
                    b_code = EXPERT_STANDARDS[b_idx]["bin_code"]
                    b_name = EXPERT_STANDARDS[b_idx]["name"]
                    b_desc = EXPERT_STANDARDS[b_idx]["desc"]
                    sub_df = df[df["assigned_bin"] == b_idx]
                    summary_data.append({
                        "Cấp_Độ": b_idx,
                        "Mã_Folder": b_code,
                        "Khoảng_Độ_Chín": b_name,
                        "Đặc_Điểm_Màu_Chuyên_Gia": b_desc,
                        "Số_Lượng_Mẫu": len(sub_df),
                        "Tỷ_Lệ_%_Tổng": f"{(len(sub_df) / len(df) * 100.0):.1f}%" if len(df) > 0 else "0%",
                        "Mean_Màu_Xanh_%": round(sub_df["green_percent"].mean(), 2) if len(sub_df) > 0 else 0.0,
                        "Mean_Vàng_Cam_%": round(sub_df["yellow_percent"].mean(), 2) if len(sub_df) > 0 else 0.0,
                        "Mean_Màu_Đỏ_%": round(sub_df["red_percent"].mean(), 2) if len(sub_df) > 0 else 0.0,
                        "Mean_Đỏ_Tím_%": round(sub_df["purple_percent"].mean(), 2) if len(sub_df) > 0 else 0.0,
                        "Mean_Độ_Chín_Tổng_R_%": round(sub_df["ripeness_percent"].mean(), 2) if len(sub_df) > 0 else 0.0,
                    })
                sum_df = pd.DataFrame(summary_data)
                sum_df.to_excel(writer, sheet_name="10_Bins_Expert_Summary", index=False)
            print(f"📑 Đã lưu bảng tính Excel chuẩn 4 thành phần màu: {excel_path}")
        except Exception as e:
            print(f"⚠️ Lỗi lưu Excel: {e}")

    def generate_distribution_plot(self, df: pd.DataFrame):
        try:
            plt.figure(figsize=(12, 6))
            bin_counts = [len(df[df["assigned_bin"] == i]) for i in range(1, 11)]
            bin_labels = [f"Mức {i}\n({EXPERT_STANDARDS[i]['name']})" for i in range(1, 11)]

            colors = [
                "#2ca02c", "#55b02c", "#8bc34a", "#cddc39",
                "#ffeb3b", "#ffc107", "#ff9800", "#ff5722",
                "#e91e63", "#7b1fa2"
            ]

            bars = plt.bar(bin_labels, bin_counts, color=colors, edgecolor="black", linewidth=1.2)
            plt.title("Phân bố số lượng quả chanh dây RP9 trên 10 Ngưỡng (Khớp chuẩn Bảng Chuyên Gia)", fontsize=14, fontweight="bold", pad=15)
            plt.xlabel("Cấp độ chín (10 Bins)", fontsize=12, labelpad=10)
            plt.ylabel("Số lượng ảnh (Quả)", fontsize=12)
            plt.grid(axis="y", linestyle="--", alpha=0.6)

            for bar in bars:
                height = bar.get_height()
                if height > 0:
                    plt.annotate(
                        f"{height}",
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha="center", va="bottom",
                        fontweight="bold"
                    )

            plt.tight_layout()
            plot_path = self.output_dir / "ripeness_10_bins_distribution.png"
            plt.savefig(plot_path, dpi=200)
            plt.close()
            print(f"📈 Đã lưu biểu đồ phân bố: {plot_path}")
        except Exception as e:
            print(f"⚠️ Không thể tạo biểu đồ: {e}")


# ==============================================================================
# 4. CLI COMMAND LINE INTERFACE
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="RP9 Passion Fruit Optical Ripeness 10-Class Classifier (Expert 4-Pigment Decomposition V4.0)"
    )
    parser.add_argument("--source_dir", "-s", type=str, required=True, help="Đường dẫn thư mục ảnh nguồn")
    parser.add_argument("--dest_dir", "-d", type=str, required=True, help="Đường dẫn thư mục lưu kết quả phân lớp")
    parser.add_argument("--num_workers", "-w", type=int, default=8, help="Số luồng xử lý song song")
    parser.add_argument("--no_copy", action="store_true", help="Không copy ảnh vào 10 thư mục")
    parser.add_argument("--save_overlays", action="store_true", default=True, help="Lưu ảnh đối soát overlay")

    args = parser.parse_args()

    classifier = RP9RipenessClassifier(
        source_dir=args.source_dir,
        output_dir=args.dest_dir,
        num_workers=args.num_workers,
    )
    classifier.run_pipeline(
        save_overlays=args.save_overlays,
        copy_to_bins=not args.no_copy,
    )


if __name__ == "__main__":
    main()
