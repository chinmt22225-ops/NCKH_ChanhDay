"""
RP9 Image Preprocessing & Cropping Pipeline Visualizer
======================================================
Module & Script trực quan hóa toàn bộ các bước trong quy trình tiền xử lý và cắt ảnh:
  1. Ảnh gốc (Raw RGB)
  2. Ảnh xám & Khử nhiễu Gaussian (Grayscale & Gaussian Blur)
  3. Phân ngưỡng Otsu thích nghi (Adaptive Otsu Thresholding)
  4. Phép toán hình thái học (Morphological Open & Close)
  5. Phát hiện Contour, Xác định Tâm & Lọc thẻ màu (Centroid Moments & HSV Filter)
  6. Cắt ảnh khung chuẩn đối xứng tâm có bù viền (Fixed Window Zero-padded Crop)
  7. Ghép toàn bộ vào 1 ảnh tổng hợp (Side-by-side / Multi-panel Montage) và lưu vào folder.

Tương thích 100% với Google Colab, Google Drive FUSE, Unicode/tiếng Việt và CPU/GPU.
"""

import os
import sys

# Đảm bảo UTF-8 cho console print trên mọi hệ điều hành (Windows, Linux, Colab)
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if sys.stderr and hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

import cv2
import numpy as np
import math
import argparse
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# =====================================================================
# 1. HÀM TIỆN ÍCH ĐỌC GHI ẢNH & ĐƯỜNG DẪN AN TOÀN (UNICODE / DRIVE)
# =====================================================================

def check_and_mount_colab_drive(folder_path: Union[str, Path]) -> Path:
    """Tự động mount Google Drive nếu đang chạy trên Google Colab."""
    p_str = str(folder_path).strip("'\"")
    folder = Path(p_str)
    is_colab = "google.colab" in sys.modules or Path("/content").exists()
    if is_colab and str(folder).startswith("/content/drive"):
        drive_mount_point = Path("/content/drive")
        if not (drive_mount_point / "MyDrive").exists():
            print("🔗 Đang tự động kết nối Google Drive...")
            try:
                from google.colab import drive
                drive.mount(str(drive_mount_point), force_remount=False)
                print("✅ Kết nối Google Drive thành công!")
            except Exception as e:
                print(f"⚠️ Cảnh báo Mount Drive: {e}")
    return folder


def resolve_path_smart(target_path: Union[str, Path]) -> Path:
    """Xử lý đường dẫn Unicode NFC/NFD, khoảng trắng thừa và ký tự đặc biệt."""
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
        target_norm = unicodedata.normalize("NFC", p.name).strip().lower()
        try:
            for item in parent.iterdir():
                if unicodedata.normalize("NFC", item.name).strip().lower() == target_norm:
                    return item
        except Exception:
            pass
    return p


def safe_imread_unicode(img_path: Union[str, Path]) -> Optional[np.ndarray]:
    """Đọc ảnh hỗ trợ đường dẫn tiếng Việt có dấu và Google Colab FUSE."""
    try:
        p = Path(img_path)
        img_bytes = p.read_bytes()
        img_arr = np.frombuffer(img_bytes, dtype=np.uint8)
        img = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)
        return img
    except Exception:
        return None


def safe_imwrite_unicode(save_path: Union[str, Path], img_bgr: np.ndarray, jpeg_quality: int = 95) -> bool:
    """Ghi ảnh an toàn hỗ trợ đường dẫn Unicode tiếng Việt."""
    try:
        p = Path(save_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        is_success, buffer = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
        if is_success:
            p.write_bytes(buffer.tobytes())
            return True
        return False
    except Exception:
        return False


# =====================================================================
# 2. CLASS XỬ LÝ VÀ TRÍCH XUẤT TỪNG BƯỚC (STEP-BY-STEP PIPELINE)
# =====================================================================

class RP9PipelineVisualizer:
    """
    Trích xuất chi tiết từng giai đoạn trung gian của thuật toán cắt ảnh RP9
    và vẽ hình minh họa tổng hợp (Multi-panel Pipeline Montage).
    """

    def __init__(
        self,
        fixed_size: int = 1024,
        min_area: int = 2000,
        max_area_ratio: float = 0.85,
        min_aspect: float = 0.45,
        max_aspect: float = 2.20,
        min_saturation: int = 15,
        r_min: float = 40.0,
        r_max: float = 3000.0,
        pad_color: Tuple[int, int, int] = (0, 0, 0),
        scale_mm_per_pixel: float = 0.102,
    ):
        self.fixed_size = fixed_size
        self.min_area = min_area
        self.max_area_ratio = max_area_ratio
        self.min_aspect = min_aspect
        self.max_aspect = max_aspect
        self.min_saturation = min_saturation
        self.r_min = r_min
        self.r_max = r_max
        self.pad_color = list(pad_color)
        self.scale_mm_per_pixel = scale_mm_per_pixel

    def process_and_extract_steps(self, img_bgr: np.ndarray) -> Optional[Dict]:
        """
        Thực hiện tuần tự 6 bước tiền xử lý và trả về toàn bộ ảnh trung gian cùng tham số đo đạc.
        """
        if img_bgr is None:
            return None

        H, W = img_bgr.shape[:2]
        max_area = self.max_area_ratio * W * H
        half_diag = math.sqrt(W**2 + H**2) / 2.0
        img_center = np.array([W / 2.0, H / 2.0])

        # BƯỚC 1: Ảnh gốc RGB
        step1_raw_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        # BƯỚC 2: Chuyển ảnh xám & Khử nhiễu Gaussian
        step2_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        step2_blurred = cv2.GaussianBlur(step2_gray, (11, 11), 0)

        # BƯỚC 3: Tách ngưỡng Otsu thích nghi kết hợp ngưỡng an toàn
        otsu_val, _ = cv2.threshold(step2_blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thresh_val = max(35, int(otsu_val * 0.85))
        _, step3_otsu_mask = cv2.threshold(step2_blurred, thresh_val, 255, cv2.THRESH_BINARY)

        # BƯỚC 4: Phép toán hình thái học (Morphological Opening & Closing)
        kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        step4_morph = cv2.morphologyEx(step3_otsu_mask, cv2.MORPH_OPEN, kernel_open, iterations=2)
        step4_morph = cv2.morphologyEx(step4_morph, cv2.MORPH_CLOSE, kernel_close, iterations=2)

        # BƯỚC 5: Tìm Contours & Định vị tâm đối xứng + Lọc thẻ chuẩn màu
        contours, _ = cv2.findContours(step4_morph, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None

        img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        s_channel = img_hsv[:, :, 1]

        best = None
        best_score = -1.0
        candidate_contours = []

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if not (self.min_area <= area <= max_area):
                continue

            x, y, w, h = cv2.boundingRect(cnt)
            aspect = w / h if h > 0 else 0
            if not (self.min_aspect <= aspect <= self.max_aspect):
                continue

            mask = np.zeros((H, W), dtype=np.uint8)
            cv2.drawContours(mask, [cnt], -1, 255, thickness=cv2.FILLED)
            mean_sat = cv2.mean(s_channel, mask=mask)[0]
            if mean_sat < self.min_saturation:
                continue

            M = cv2.moments(cnt)
            if M["m00"] == 0:
                continue
            cx = M["m10"] / M["m00"]
            cy = M["m01"] / M["m00"]

            dist_to_center = np.linalg.norm(np.array([cx, cy]) - img_center)
            centrality = max(0.0, 1.0 - (dist_to_center / half_diag))
            score = math.sqrt(area) * (centrality**2)

            candidate_contours.append((cnt, cx, cy, area, mean_sat, score))

            if score > best_score:
                best_score = score
                best = (cnt, cx, cy, area, mean_sat)

        if best is None:
            return None

        cnt, cx, cy, area, mean_sat = best
        pts = cnt.reshape(-1, 2).astype(np.float32)
        centroid = np.array([cx, cy])
        dists = np.linalg.norm(pts - centroid, axis=1)
        r_max_val = float(dists.max())
        r_mean_val = float(dists.mean())

        if not (self.r_min <= r_max_val <= self.r_max):
            return None

        # Tạo ảnh trực quan hóa bước 5 (Contour + Bounding Box + Centroid)
        step5_vis = step1_raw_rgb.copy()
        # Vẽ tất cả contour phụ bằng màu xám mảnh
        for c, _, _, _, _, _ in candidate_contours:
            cv2.drawContours(step5_vis, [c], -1, (160, 160, 160), 2)
        # Vẽ contour quả chính màu xanh lá
        cv2.drawContours(step5_vis, [cnt], -1, (0, 255, 0), 4)
        # Vẽ tâm quả màu đỏ & vòng tròn tâm vàng
        cx_i, cy_i = int(round(cx)), int(round(cy))
        cv2.circle(step5_vis, (cx_i, cy_i), 14, (255, 0, 0), -1)
        cv2.circle(step5_vis, (cx_i, cy_i), int(round(r_max_val)), (255, 215, 0), 3)

        # Vẽ khung crop chuẩn hóa 1024x1024
        hw = self.fixed_size // 2
        bx1, by1 = max(0, cx_i - hw), max(0, cy_i - hw)
        bx2, by2 = min(W, cx_i + hw), min(H, cy_i + hw)
        cv2.rectangle(step5_vis, (bx1, by1), (bx2, by2), (0, 255, 255), 4)

        # BƯỚC 6: Cắt khung ảnh chuẩn hóa (Fixed size Zero-padded Crop)
        step6_crop = self.crop_fixed_frame(img_bgr, cx, cy, self.fixed_size, self.pad_color)
        step6_crop_rgb = cv2.cvtColor(step6_crop, cv2.COLOR_BGR2RGB)

        # Đo đạc kích thước thực tế
        diameter_px = 2.0 * r_mean_val
        diameter_mm = diameter_px * self.scale_mm_per_pixel
        area_mm2 = area * (self.scale_mm_per_pixel ** 2)

        return {
            "step1_raw_rgb": step1_raw_rgb,
            "step2_gray": step2_gray,
            "step2_blurred": step2_blurred,
            "step3_otsu_mask": step3_otsu_mask,
            "step4_morph": step4_morph,
            "step5_vis": step5_vis,
            "step6_crop_rgb": step6_crop_rgb,
            "step6_crop_bgr": step6_crop,
            "cx": cx,
            "cy": cy,
            "r_max": r_max_val,
            "r_mean": r_mean_val,
            "area": area,
            "mean_sat": mean_sat,
            "diameter_mm": diameter_mm,
            "area_mm2": area_mm2,
            "otsu_thresh": thresh_val,
            "orig_shape": (H, W),
        }

    def crop_fixed_frame(
        self,
        img_bgr: np.ndarray,
        cx: float,
        cy: float,
        fixed_size: int = 1024,
        pad_color: List[int] = [0, 0, 0],
    ) -> np.ndarray:
        """Cắt vùng ảnh chuẩn hóa kích thước fixed_size x fixed_size px với zero-padding."""
        H, W = img_bgr.shape[:2]
        hw_left = fixed_size // 2
        hw_right = fixed_size - hw_left

        cx_i, cy_i = int(round(cx)), int(round(cy))
        x1, y1 = cx_i - hw_left, cy_i - hw_left
        x2, y2 = cx_i + hw_right, cy_i + hw_right

        pad_top = max(0, -y1)
        pad_bottom = max(0, y2 - H)
        pad_left = max(0, -x1)
        pad_right = max(0, x2 - W)

        x1c, y1c = max(0, x1), max(0, y1)
        x2c, y2c = min(W, x2), min(H, y2)
        cropped = img_bgr[y1c:y2c, x1c:x2c]

        if pad_top or pad_bottom or pad_left or pad_right:
            cropped = cv2.copyMakeBorder(
                cropped,
                pad_top,
                pad_bottom,
                pad_left,
                pad_right,
                cv2.BORDER_CONSTANT,
                value=pad_color,
            )
        return cropped

    def create_pipeline_montage(
        self,
        steps_data: Dict,
        image_name: str = "RP9 Sample",
        max_preview_dim: int = 640,
    ) -> np.ndarray:
        """
        Tạo 1 ảnh tổng hợp đồ họa độ phân giải cao hiển thị toàn bộ 6 bước xử lý.
        Tối ưu RAM: Tự động downscale ảnh preview xuống max_preview_dim để tránh rò rỉ bộ nhớ (OOM) trong Matplotlib.
        """
        def _downscale(im: Optional[np.ndarray]) -> Optional[np.ndarray]:
            if im is None:
                return None
            h, w = im.shape[:2]
            if max(h, w) <= max_preview_dim:
                return im
            scale = max_preview_dim / max(h, w)
            nw, nh = int(round(w * scale)), int(round(h * scale))
            return cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)

        s1 = _downscale(steps_data["step1_raw_rgb"])
        s2 = _downscale(steps_data["step2_blurred"])
        s3 = _downscale(steps_data["step3_otsu_mask"])
        s4 = _downscale(steps_data["step4_morph"])
        s5 = _downscale(steps_data["step5_vis"])
        s6 = _downscale(steps_data["step6_crop_rgb"])

        fig = plt.figure(figsize=(16, 10), dpi=100, facecolor="#14141E")
        gs = fig.add_gridspec(2, 3, wspace=0.08, hspace=0.20, left=0.04, right=0.96, top=0.90, bottom=0.04)

        # Style tiêu đề
        title_font = {"fontsize": 11, "fontweight": "bold", "color": "#E6E6FA"}

        # 1. Ảnh Gốc
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.imshow(s1)
        H, W = steps_data["orig_shape"]
        ax1.set_title(f"1. Ảnh Gốc (Raw Input RGB)\n{W} × {H} px", fontdict=title_font, pad=6)
        ax1.axis("off")

        # 2. Ảnh Xám + Gauss
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.imshow(s2, cmap="gray")
        ax2.set_title("2. Ảnh Xám & Khử Nhiễu Gauss\nKernel 11×11, σ = 0", fontdict=title_font, pad=6)
        ax2.axis("off")

        # 3. Mặt nạ Otsu
        ax3 = fig.add_subplot(gs[0, 2])
        ax3.imshow(s3, cmap="gray")
        ax3.set_title(f"3. Phân Ngưỡng Otsu Thích Nghi\nNgưỡng T = {steps_data['otsu_thresh']}", fontdict=title_font, pad=6)
        ax3.axis("off")

        # 4. Phẫu thuật hình thái
        ax4 = fig.add_subplot(gs[1, 0])
        ax4.imshow(s4, cmap="gray")
        ax4.set_title("4. Phép Toán Hình Thái Kép\nOpen(7×7) → Close(15×15)", fontdict=title_font, pad=6)
        ax4.axis("off")

        # 5. Định vị & Đo đạc
        ax5 = fig.add_subplot(gs[1, 1])
        ax5.imshow(s5)
        cx, cy = steps_data["cx"], steps_data["cy"]
        rmax = steps_data["r_max"]
        d_mm = steps_data["diameter_mm"]
        ax5.set_title(f"5. Định Vị Đối Tượng & Moment Tâm\n(Cx, Cy)=({cx:.0f}, {cy:.0f}) | Ø ≈ {d_mm:.1f} mm", fontdict=title_font, pad=6)
        ax5.axis("off")

        # 6. Ảnh Crop Chuẩn Hóa
        ax6 = fig.add_subplot(gs[1, 2])
        ax6.imshow(s6)
        sz = self.fixed_size
        ax6.set_title(f"6. Khung Cắt Chuẩn Hóa 1:1\n{sz} × {sz} px (Zero-padded)", fontdict=title_font, pad=6)
        ax6.axis("off")

        # Tiêu đề lớn
        fig.suptitle(
            f"QUY TRÌNH TIỀN XỬ LÝ & CẮT ẢNH CHUẨN HÓA KHÔNG GIAN — {image_name}\n"
            f"Diện tích: {steps_data['area_mm2']:.1f} mm² | Độ bão hòa Saturation: {steps_data['mean_sat']:.1f} | Bán kính R_max: {rmax:.1f} px",
            fontsize=13,
            fontweight="bold",
            color="#FFFFFF",
            y=0.97,
        )

        fig.canvas.draw()
        rgba_img = np.asarray(fig.canvas.buffer_rgba())
        rgb_img = rgba_img[:, :, :3].copy()

        # Dọn dẹp bộ nhớ Matplotlib triệt để chống tràn RAM (OOM)
        fig.clf()
        plt.close(fig)
        plt.close("all")
        del fig, gs, ax1, ax2, ax3, ax4, ax5, ax6, s1, s2, s3, s4, s5, s6, rgba_img

        # Chuyển sang BGR để OpenCV ghi file
        montage_bgr = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
        return montage_bgr


# =====================================================================
# 3. HÀM CHẠY XỬ LÝ HÀNG LOẠT (BATCH PROCESSING TO FOLDER)
# =====================================================================

def process_and_save_visualizations(
    source_dir: Union[str, Path],
    output_dir: Union[str, Path],
    max_samples: Optional[int] = None,
    fixed_size: int = 1024,
    save_cropped_fruit: bool = True,
) -> int:
    """
    Quét thư mục nguồn, xử lý và xuất các ảnh Montage trực quan hóa vào folder đích.
    """
    import gc

    check_and_mount_colab_drive(source_dir)
    check_and_mount_colab_drive(output_dir)

    src = resolve_path_smart(source_dir)
    dst = Path(str(output_dir).strip("'\""))
    dst.mkdir(parents=True, exist_ok=True)

    if save_cropped_fruit:
        cropped_out_dir = dst / "01_Cropped_Standardized_1024"
        montage_out_dir = dst / "02_Pipeline_Step_Montages"
        cropped_out_dir.mkdir(parents=True, exist_ok=True)
        montage_out_dir.mkdir(parents=True, exist_ok=True)
    else:
        montage_out_dir = dst

    # Quét tất cả file ảnh
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    all_files = sorted([p for p in src.rglob("*") if p.is_file() and p.suffix.lower() in valid_exts])

    if not all_files:
        print(f"❌ Không tìm thấy ảnh nào trong: {src}")
        return 0

    if max_samples and max_samples > 0:
        all_files = all_files[:max_samples]

    print(f"🚀 Bắt đầu tiền xử lý và trích xuất trực quan {len(all_files)} ảnh...")
    print(f"📂 Thư mục nguồn : {src}")
    print(f"💾 Thư mục kết quả: {dst}")

    visualizer = RP9PipelineVisualizer(fixed_size=fixed_size)
    success_count = 0

    for p in tqdm(all_files, desc="Đang tạo ảnh Montage"):
        try:
            rel_dir = p.relative_to(src).parent
        except Exception:
            rel_dir = Path("")

        img = safe_imread_unicode(p)
        if img is None:
            continue

        steps_data = visualizer.process_and_extract_steps(img)
        if steps_data is None:
            del img
            continue

        # 1. Tạo và lưu ảnh Montage (tự động tạo thư mục con tương ứng)
        montage_bgr = visualizer.create_pipeline_montage(steps_data, image_name=p.name)
        montage_save_path = (montage_out_dir / rel_dir) / f"montage_{p.stem}.jpg"
        safe_imwrite_unicode(montage_save_path, montage_bgr, jpeg_quality=95)

        # 2. Lưu ảnh quả đã crop chuẩn hóa (tự động tạo thư mục con tương ứng)
        if save_cropped_fruit:
            crop_save_path = (cropped_out_dir / rel_dir) / f"crop_{p.stem}.jpg"
            safe_imwrite_unicode(crop_save_path, steps_data["step6_crop_bgr"], jpeg_quality=95)

        # Giải phóng bộ nhớ vòng lặp chống tràn RAM
        del img, steps_data, montage_bgr
        gc.collect()

        success_count += 1

    print(f"\n🎉 Hoàn thành! Đã xử lý thành công {success_count}/{len(all_files)} ảnh.")
    print(f"📁 Xem toàn bộ ảnh Montage tại: {montage_out_dir}")
    if save_cropped_fruit:
        print(f"📁 Xem toàn bộ ảnh Cropped tại: {cropped_out_dir}")
    return success_count


def create_research_paper_figure(
    samples_info: List[Dict],
    output_path: Union[str, Path] = "RP9_Research_Paper_Figure.png",
    dpi: int = 300,
    margin_ratio: float = 0.08,
) -> Optional[Path]:
    """
    Tạo ảnh minh họa khoa học chuẩn xuất bản (3 cột x N dòng):
      - Cột 1: Ảnh gốc kèm nhãn [Folder] | [Độ chín %] | [Tên file]
      - Cột 2: detected fruit mask (Mặt nạ nhị phân)
      - Cột 3: full-resolution crop region (Vùng cắt chi tiết quả)
    """
    visualizer = RP9PipelineVisualizer()
    processed_data = []

    for item in samples_info:
        img_p = resolve_path_smart(item["path"])
        img_bgr = safe_imread_unicode(img_p)
        if img_bgr is None:
            print(f"⚠️ Bỏ qua file do không đọc được: {img_p}")
            continue

        steps = visualizer.process_and_extract_steps(img_bgr)
        if steps is not None:
            # Tạo tight bounding crop với margin
            cnt = None
            H, W = img_bgr.shape[:2]
            # Lấy contour từ steps_data nếu cần hoặc crop trực tiếp từ bbox
            # Bbox tight crop
            cx, cy = steps["cx"], steps["cy"]
            # Tính crop với margin quanh bán kính
            r_max = steps["r_max"]
            side = int(2.0 * r_max * (1.0 + margin_ratio))
            half = side // 2
            cx_i, cy_i = int(round(cx)), int(round(cy))
            x1, y1 = cx_i - half, cy_i - half
            x2, y2 = x1 + side, y1 + side

            pad_t = max(0, -y1)
            pad_b = max(0, y2 - H)
            pad_l = max(0, -x1)
            pad_r = max(0, x2 - W)

            crop = img_bgr[max(0, y1):min(H, y2), max(0, x1):min(W, x2)]
            if pad_t or pad_b or pad_l or pad_r:
                crop = cv2.copyMakeBorder(crop, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=[0, 0, 0])

            processed_data.append({
                "raw_rgb": steps["step1_raw_rgb"],
                "mask": steps["step4_morph"],
                "crop_rgb": cv2.cvtColor(crop, cv2.COLOR_BGR2RGB),
                "title": item.get("title", img_p.name),
            })
            print(f"✔️ Đã xử lý: {item.get('title', img_p.name)}")
        else:
            print(f"⚠️ Không nhận diện được quả trong: {img_p}")

    if not processed_data:
        print("❌ Lỗi: Không có mẫu nào được xử lý thành công!")
        return None

    N = len(processed_data)
    fig, axes = plt.subplots(N, 3, figsize=(12, 3.8 * N), facecolor="white")
    if N == 1:
        axes = np.array([axes])

    for row_idx, res in enumerate(processed_data):
        # Cột 1: Ảnh gốc
        ax0 = axes[row_idx, 0]
        ax0.imshow(res["raw_rgb"])
        ax0.set_title(res["title"], fontsize=11, fontweight="normal", pad=8, color="#111111")
        ax0.axis("off")

        # Cột 2: Mặt nạ nhị phân
        ax1 = axes[row_idx, 1]
        ax1.imshow(res["mask"], cmap="gray", vmin=0, vmax=255)
        ax1.set_title("detected fruit mask", fontsize=11, fontweight="normal", pad=8, color="#111111")
        ax1.axis("off")

        # Cột 3: Vùng cắt độ phân giải cao
        ax2 = axes[row_idx, 2]
        ax2.imshow(res["crop_rgb"])
        ax2.set_title("full-resolution crop region", fontsize=11, fontweight="normal", pad=8, color="#111111")
        ax2.axis("off")

    plt.subplots_adjust(wspace=0.03, hspace=0.14, left=0.02, right=0.98, top=0.96, bottom=0.02)

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_p, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.savefig(out_p.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"✅ Đã xuất ảnh minh họa bài báo tại: {out_p.resolve()} (DPI={dpi})")
    return out_p


# =====================================================================
# 4. CLI COMMAND-LINE INTERFACE
# =====================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RP9 Image Preprocessing & Cropping Pipeline Visualizer")
    parser.add_argument("--source", type=str, default="Image", help="Đường dẫn thư mục ảnh đầu vào")
    parser.add_argument("--dest", type=str, default="RP9_Preprocessing_Visualization", help="Thư mục lưu ảnh Montage kết quả")
    parser.add_argument("--samples", type=int, default=10, help="Số lượng ảnh tối đa muốn trực quan hóa (0 để xử lý tất cả)")
    parser.add_argument("--fixed_size", type=int, default=1024, help="Kích thước khung ảnh cắt chuẩn hóa (mặc định 1024 px)")
    parser.add_argument("--no_crop_save", action="store_true", help="Không lưu riêng ảnh crop")
    parser.add_argument("--paper_figure", action="store_true", help="Xuất ảnh minh họa bài báo 3x3")

    args = parser.parse_args()
    samples = None if args.samples <= 0 else args.samples
    process_and_save_visualizations(
        source_dir=args.source,
        output_dir=args.dest,
        max_samples=samples,
        fixed_size=args.fixed_size,
        save_cropped_fruit=not args.no_crop_save,
    )

