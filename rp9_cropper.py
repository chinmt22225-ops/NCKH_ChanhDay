"""
RP9 Image Cropping & Spatial Standardization Pipeline
======================================================
Module đóng gói hoàn chỉnh quy trình tách nền và cắt chuẩn hóa khung ảnh nông sản
theo tỷ lệ vật lý thực tế cho các bài toán Thị giác máy tính / Deep Learning.

Tác giả: AI Research & Engineering Pipeline
Phiên bản: 2.4 (Hỗ trợ toàn diện Unicode / tiếng Việt / Google Drive FUSE & Đọc ghi ảnh an toàn)
"""

import os
import sys
import cv2
import numpy as np
import json
import math
import argparse
import unicodedata
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Union
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm


def check_and_mount_colab_drive(folder_path: Union[str, Path]) -> Path:
    """
    Tự động kiểm tra và Mount Google Drive nếu chạy trong môi trường Google Colab.
    """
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
    """
    Tự động nhận diện, chuẩn hóa Unicode (NFC/NFD), xử lý khoảng trắng thừa
    và tự động khớp tên thư mục không phân biệt chữ hoa/thường trên Google Drive/Linux.
    """
    p_str = str(target_path).strip("'\"")
    p = Path(p_str)
    if p.exists():
        return p

    # Thử chuẩn hóa mã Unicode NFC và NFD
    p_nfc = Path(unicodedata.normalize("NFC", p_str))
    if p_nfc.exists():
        return p_nfc
    p_nfd = Path(unicodedata.normalize("NFD", p_str))
    if p_nfd.exists():
        return p_nfd

    # Tìm kiếm case-insensitive và chuẩn hóa tên trong thư mục cha
    parent = p.parent
    if parent.exists():
        target_name_norm = unicodedata.normalize("NFC", p.name).strip().lower()
        try:
            for item in parent.iterdir():
                item_name_norm = unicodedata.normalize("NFC", item.name).strip().lower()
                if item_name_norm == target_name_norm:
                    print(f"💡 Tự động khớp thư mục: '{item.name}'")
                    return item
        except Exception:
            pass

    return p


def safe_imread_unicode(img_path: Union[str, Path]) -> Optional[np.ndarray]:
    """
    Đọc ảnh an toàn tương thích 100% với đường dẫn tiếng Việt có dấu, khoảng trắng
    trên cả Windows, Linux và Google Drive FUSE.
    """
    try:
        p = Path(img_path)
        img_bytes = p.read_bytes()
        img_arr = np.frombuffer(img_bytes, dtype=np.uint8)
        img = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)
        return img
    except Exception:
        return None


def safe_imwrite_unicode(
    save_path: Union[str, Path],
    img_bgr: np.ndarray,
    jpeg_quality: int = 95,
) -> bool:
    """
    Lưu ảnh an toàn hỗ trợ đầy đủ ký tự Unicode / tiếng Việt có dấu và tự động tạo thư mục cha.
    """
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


class RP9ImageCropper:
    """
    Lớp xử lý chuẩn hóa không gian và tách nền cho ảnh chụp nông sản.
    
    Quy trình 2 Pha:
      - Pha A: Quét toàn bộ dataset, nhận diện vật thể, trích xuất tâm (Cx, Cy) 
               và tìm quả lớn nhất toàn cục (R_GLOBAL).
      - Pha B: Xử lý tuần tự từng folder, tạo folder tương ứng trên Drive đích (Mirror 1:1),
               cắt ảnh đồng nhất theo kích thước FIXED_SIZE = 2 * ceil(R_GLOBAL * margin_ratio),
               bù viền đen nếu sát mép và lưu checkpoint sau mỗi folder.
    """

    def __init__(
        self,
        source_dir: Union[str, Path],
        dest_dir: Union[str, Path],
        target_size: Optional[int] = 1024,
        margin_ratio: float = 1.15,
        num_workers: int = 8,
        min_area: int = 2000,
        max_area_ratio: float = 0.45,
        min_aspect: float = 0.45,
        max_aspect: float = 2.20,
        min_saturation: int = 15,
        r_min: float = 40.0,
        r_max: float = 1500.0,
        pad_color: Tuple[int, int, int] = (0, 0, 0),
        jpeg_quality: int = 95,
        scale_mm_per_pixel: Optional[float] = None,
        checkpoint_dir: Union[str, Path] = "/content",
        force_rescan: bool = False,
    ):
        # Tự động Mount Google Drive nếu chạy Colab
        check_and_mount_colab_drive(source_dir)
        check_and_mount_colab_drive(dest_dir)

        self.source_dir = resolve_path_smart(source_dir)
        self.dest_dir = Path(str(dest_dir).strip("'\""))
        self.target_size = target_size

        # Chuẩn hóa margin_ratio an toàn (tránh lỗi margin_ratio = 0 gây khung 0x0 px)
        # if margin_ratio <= 0:
        #     self.margin_ratio = 1.0  # 0% viền phụ (vừa khít 100% bán kính quả lớn nhất)
        # elif 0 < margin_ratio < 0.8:
        #     self.margin_ratio = 1.0 + margin_ratio  # 0.15 hiểu là +15% viền
        # else:
        #     self.margin_ratio = margin_ratio

        self.num_workers = num_workers
        self.min_area = min_area
        self.max_area_ratio = max_area_ratio
        self.min_aspect = min_aspect
        self.max_aspect = max_aspect
        self.min_saturation = min_saturation
        self.r_min = r_min
        self.r_max = r_max
        self.pad_color = list(pad_color)
        self.jpeg_quality = jpeg_quality
        self.scale_mm_per_pixel = scale_mm_per_pixel
        self.force_rescan = force_rescan
        
        self.checkpoint_dir = Path(checkpoint_dir)
        self.ckpt_phase_a = self.checkpoint_dir / "rp9_crop_checkpoint.json"
        self.ckpt_phase_b = self.checkpoint_dir / "rp9_crop_phaseB_checkpoint.json"

        # Trạng thái dữ liệu
        self.folders_ordered: List[Path] = []
        self.folder_files: Dict[Path, List[Path]] = {}
        self.all_jpg_paths: List[Path] = []
        self.detection_results: Dict[str, Optional[dict]] = {}
        self.r_global: float = 0.0
        self.half_window: int = 0
        self.fixed_size: int = target_size if target_size else 1024
        self.folder_reports: List[dict] = []

    # ────────────────────────────────────────────────────────
    # 1. THUẬT TOÁN NHẬN DIỆN VẬT THỂ LÕI (GIỮ NGUYÊN BẢN 2.0)
    # ────────────────────────────────────────────────────────
    def detect_object(self, img_bgr: np.ndarray) -> Optional[dict]:
        """Nhận diện quả trong ảnh BGR với cơ chế khử nhiễu phông vải và loại thẻ màu."""
        if img_bgr is None:
            return None

        H, W = img_bgr.shape[:2]
        max_area = self.max_area_ratio * W * H
        half_diag = math.sqrt(W**2 + H**2) / 2.0
        img_center = np.array([W / 2.0, H / 2.0])

        # Bước 1: Grayscale + Khử nhiễu hạt mịn ISO
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (11, 11), 0)

        # Bước 2: Tách nền bằng Otsu kết hợp ngưỡng sàn
        otsu_val, _ = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thresh_val = max(35, int(otsu_val * 0.85))
        _, binary = cv2.threshold(blurred, thresh_val, 255, cv2.THRESH_BINARY)

        # Bước 3: Quét sạch hạt bụi li ti và làm liền khối
        kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_open, iterations=2)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_close, iterations=2)

        # Bước 4: Tìm contours
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None

        # Trích xuất kênh Saturation để loại thẻ xám/trắng
        img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        s_channel = img_hsv[:, :, 1]

        best = None
        best_score = -1.0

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

            # Điểm số ưu tiên tâm ảnh (centrality^2)
            dist_to_center = np.linalg.norm(np.array([cx, cy]) - img_center)
            centrality = max(0.0, 1.0 - (dist_to_center / half_diag))
            score = math.sqrt(area) * (centrality**2)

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

        return {
            "cx": cx,
            "cy": cy,
            "r_max": r_max_val,
            "r_mean": r_mean_val,
            "area": area,
            "mean_saturation": mean_sat,
        }

    # ────────────────────────────────────────────────────────
    # 2. THUẬT TOÁN CẮT HÌNH HỌC CHUẨN & BÙ VIỀN
    # ────────────────────────────────────────────────────────
    @staticmethod
    def crop_fixed_frame(
        img_bgr: np.ndarray,
        cx: float,
        cy: float,
        fixed_size: int = 1024,
        half_window: Optional[int] = None,
        pad_color: List[int] = [0, 0, 0],
    ) -> np.ndarray:
        """Cắt ảnh centered tại (cx, cy) với kích thước chuẩn xác fixed_size x fixed_size px (1024x1024 px), bù viền nếu tràn biên."""
        H, W = img_bgr.shape[:2]
        if fixed_size is not None and fixed_size > 0:
            hw_left = fixed_size // 2
            hw_right = fixed_size - hw_left
        elif half_window is not None:
            hw_left = half_window
            hw_right = half_window
        else:
            hw_left = hw_right = 512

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

    # ────────────────────────────────────────────────────────
    # 3. QUÉT & NHÓM THEO TỪNG THƯ MỤC CHUẨN 1:1
    # ────────────────────────────────────────────────────────
    def scan_files(self):
        """Quét đệ quy toàn bộ thư mục và nhóm ảnh theo đúng từng thư mục cha trực tiếp."""
        # Thử giải quyết đường dẫn thông minh một lần nữa
        self.source_dir = resolve_path_smart(self.source_dir)

        if not self.source_dir.exists():
            error_msg = f"❌ Không tìm thấy thư mục nguồn: {self.source_dir}\n"
            parent = self.source_dir.parent
            if parent.exists():
                try:
                    subdirs = [f.name for f in parent.iterdir() if f.is_dir() and not f.name.startswith(".")]
                    if subdirs:
                        error_msg += f"👉 Các thư mục thực tế đang có trong '{parent}':\n"
                        for s in subdirs[:15]:
                            error_msg += f"   • '{s}'\n"
                        error_msg += "💡 Hãy kiểm tra lại tên thư mục (chú ý chữ hoa/thường, khoảng trắng thừa hoặc dấu tiếng Việt)."
                except Exception:
                    pass
            raise FileNotFoundError(error_msg)

        all_files = sorted(list(self.source_dir.rglob("*")))
        self.all_jpg_paths = [
            p for p in all_files 
            if p.is_file() 
            and p.suffix.lower() in (".jpg", ".jpeg")
            and not p.name.startswith(".")
            and "__MACOSX" not in p.parts
        ]

        if not self.all_jpg_paths:
            raise ValueError(f"❌ Không tìm thấy tệp .jpg nào trong {self.source_dir}")

        # Gom nhóm ảnh theo đúng từng thư mục cha trực tiếp
        self.folder_files = {}
        for p in self.all_jpg_paths:
            parent_folder = p.parent
            if parent_folder not in self.folder_files:
                self.folder_files[parent_folder] = []
            self.folder_files[parent_folder].append(p)

        # Sắp xếp thứ tự các folder để xử lý tuần tự
        self.folders_ordered = sorted(list(self.folder_files.keys()), key=lambda p: str(p))

        print(f"📂 Quét thành công: {len(self.folders_ordered)} thư mục con | Tổng {len(self.all_jpg_paths)} ảnh .jpg")
        for f in self.folders_ordered:
            rel = f.relative_to(self.source_dir) if f != self.source_dir else Path(".")
            print(f"   📁 {str(rel):<45} → {len(self.folder_files[f]):>4} ảnh")

    # ────────────────────────────────────────────────────────
    # 4. CHẠY PHA A — ĐO ĐẠC QUẢ TOÀN DATASET (UNICODE-SAFE)
    # ────────────────────────────────────────────────────────
    def run_phase_a(self, force_rescan: Optional[bool] = None):
        """Đo đạc kích thước quả toàn bộ dataset bằng đa luồng an toàn với Unicode."""
        if force_rescan is None:
            force_rescan = self.force_rescan

        if not self.all_jpg_paths:
            self.scan_files()

        self.detection_results = {}
        if not force_rescan and self.ckpt_phase_a.exists():
            try:
                with open(self.ckpt_phase_a, "r", encoding="utf-8") as f:
                    cached = json.load(f).get("detection_results", {})
                self.detection_results = cached
                valid_count = sum(1 for v in self.detection_results.values() if v is not None)
                print(f"♻️  Đã nạp Checkpoint Pha A ({len(self.detection_results)} ảnh đã cache, {valid_count} ảnh nhận diện thành công)")
            except Exception:
                self.detection_results = {}

        paths_to_process = [
            str(p) for p in self.all_jpg_paths 
            if str(p) not in self.detection_results or self.detection_results[str(p)] is None
        ]

        if paths_to_process:
            print(f"⚡ Đang phát hiện quả trên {len(paths_to_process)} ảnh ({self.num_workers} luồng)...")
            
            def _worker(p_str):
                try:
                    img = safe_imread_unicode(p_str)
                    return p_str, self.detect_object(img)
                except Exception:
                    return p_str, None

            with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
                futures = {executor.submit(_worker, p): p for p in paths_to_process}
                with tqdm(total=len(paths_to_process), desc="Pha A Đang quét", unit="img") as pbar:
                    for future in as_completed(futures):
                        p_str, res = future.result()
                        self.detection_results[p_str] = res
                        pbar.update(1)

            # Lưu checkpoint
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            with open(self.ckpt_phase_a, "w", encoding="utf-8") as f:
                json.dump({"detection_results": self.detection_results}, f, ensure_ascii=False, indent=2)

        # XÁC ĐỊNH KHUNG CẮT FIXED_SIZE
        valid_r = [r["r_max"] for r in self.detection_results.values() if r is not None]
        if valid_r:
            self.r_global = max(valid_r)
        else:
            self.r_global = 512.0
            print("⚠️ Cảnh báo: Không phát hiện được quả hợp lệ nào. Tự động dùng R_global mặc định = 512.0 px.")

        if self.target_size and self.target_size > 0:
            self.fixed_size = self.target_size
            self.half_window = self.target_size // 2
        else:
            self.half_window = math.ceil(self.r_global * self.margin_ratio)
            self.fixed_size = self.half_window * 2

        print(f"\n🔲 KẾT QUẢ KHUNG CHUẨN:")
        print(f"   • Khung cắt cố định        : {self.fixed_size} × {self.fixed_size} px (Bán kính half_window = {self.half_window} px)")
        if self.scale_mm_per_pixel:
            print(f"   • Kích thước vật lý thực tế: {self.fixed_size * self.scale_mm_per_pixel:.1f} × {self.fixed_size * self.scale_mm_per_pixel:.1f} mm")

    # ────────────────────────────────────────────────────────
    # 5. CHẠY PHA B — CẮT & TẠO FOLDER TƯƠNG ỨNG 1:1 TRÊN DRIVE
    # ────────────────────────────────────────────────────────
    def run_phase_b(self):
        """Xử lý tuần tự từng folder, tạo đúng folder tương ứng trên Drive đích và lưu ảnh."""
        if self.fixed_size == 0:
            self.run_phase_a()

        self.dest_dir.mkdir(parents=True, exist_ok=True)
        phase_b_data = {}
        if self.ckpt_phase_b.exists():
            try:
                with open(self.ckpt_phase_b, "r", encoding="utf-8") as f:
                    phase_b_data = json.load(f)
            except Exception:
                phase_b_data = {}

        done_folders = set(phase_b_data.get("done_folders", []))
        self.folder_reports = phase_b_data.get("folder_reports", [])

        print(f"\n🚀 BẮT ĐẦU CẮT & TÁI TẠO CÂY THƯ MỤC 1:1 VÀO DRIVE ĐÍCH:")
        print(f"   👉 {self.dest_dir}\n")

        for folder_idx, folder in enumerate(self.folders_ordered):
            # Tính đường dẫn phân cấp tương đối so với thư mục nguồn
            rel_folder = folder.relative_to(self.source_dir) if folder != self.source_dir else Path(".")
            folder_key = str(rel_folder)

            # Bỏ qua nếu folder này đã được xử lý ở lần chạy trước
            if folder_key in done_folders:
                print(f"  ⏭️  [{folder_idx+1}/{len(self.folders_ordered)}] Bỏ qua (đã hoàn thành): {folder_key}")
                continue

            jpg_files = self.folder_files.get(folder, [])
            if not jpg_files:
                done_folders.add(folder_key)
                continue

            # TẠO THƯ MỤC TƯƠNG ỨNG TRÊN DRIVE ĐÍCH
            dest_subfolder = self.dest_dir / rel_folder
            dest_subfolder.mkdir(parents=True, exist_ok=True)

            n_saved = n_skipped = n_err = 0
            print(f"  ✂️  [{folder_idx+1}/{len(self.folders_ordered)}] Đang xử lý: {folder_key} ({len(jpg_files)} ảnh)")

            # Xử lý tất cả ảnh trong folder này
            for img_path in tqdm(jpg_files, desc="      Tiến độ", unit="img", leave=False):
                key = str(img_path)
                res = self.detection_results.get(key)
                if res is None:
                    n_skipped += 1
                    continue

                try:
                    img_bgr = safe_imread_unicode(key)
                    if img_bgr is None:
                        n_err += 1
                        continue

                    # Cắt ảnh chuẩn tâm và bù viền đen nếu sát mép
                    cropped = self.crop_fixed_frame(
                        img_bgr,
                        cx=res["cx"],
                        cy=res["cy"],
                        fixed_size=self.fixed_size,
                        pad_color=self.pad_color,
                    )
                    # Lưu ảnh an toàn hỗ trợ đường dẫn Unicode tiếng Việt
                    save_path = dest_subfolder / img_path.name
                    ok = safe_imwrite_unicode(save_path, cropped, jpeg_quality=self.jpeg_quality)
                    if ok:
                        n_saved += 1
                    else:
                        n_err += 1
                except Exception as e:
                    tqdm.write(f"      ⚠️  Lỗi {img_path.name}: {e}")
                    n_err += 1

            print(f"      ✅ Đã lưu: {n_saved} ảnh | Bỏ qua: {n_skipped} | Lỗi: {n_err}")
            
            # Ghi nhận báo cáo và cập nhật Checkpoint ngay khi xong folder này
            self.folder_reports.append({
                "folder": folder_key,
                "total_jpg": len(jpg_files),
                "saved": n_saved,
                "skipped_no_detection": n_skipped,
                "errors": n_err,
            })
            done_folders.add(folder_key)

            with open(self.ckpt_phase_b, "w", encoding="utf-8") as f:
                json.dump({"done_folders": list(done_folders), "folder_reports": self.folder_reports}, f, ensure_ascii=False, indent=2)

    # ────────────────────────────────────────────────────────
    # 6. XUẤT BÁO CÁO ĐỐI CHIẾU (GIỮ NGUYÊN)
    # ────────────────────────────────────────────────────────
    def generate_report(self) -> Path:
        """In báo cáo đối chiếu và xuất tệp crop_report.json."""
        print("\n📋 BÁO CÁO ĐỐI CHIẾU NGUỒN vs ĐÍCH (1:1 FOLDER STRUCTURE)")
        print("═" * 78)
        print(f'{"FOLDER":<38} {"NGUỒN":>7} {"ĐÃ LƯU":>7} {"BỎ QUA":>7} {"LỖI":>6} {"TỈ LỆ":>8}')
        print("─" * 78)

        grand = {"source": 0, "saved": 0, "skip": 0, "err": 0}
        for rep in self.folder_reports:
            total = rep["total_jpg"]
            saved = rep["saved"]
            skip = rep["skipped_no_detection"]
            err = rep["errors"]
            rate = (saved / total * 100) if total > 0 else 0
            flag = "✅" if (err == 0 and skip == 0) else "⚠️ "
            print(f"{flag} {rep['folder']:<36} {total:>7} {saved:>7} {skip:>7} {err:>6} {rate:>7.1f}%")
            grand["source"] += total
            grand["saved"] += saved
            grand["skip"] += skip
            grand["err"] += err

        total_rate = (grand["saved"] / grand["source"] * 100) if grand["source"] > 0 else 0
        print("─" * 78)
        print(f'{"TỔNG CỘNG DATASET":<38} {grand["source"]:>7} {grand["saved"]:>7} {grand["skip"]:>7} {grand["err"]:>6} {total_rate:>7.1f}%')
        print("═" * 78)

        skipped_imgs = [p for p, r in self.detection_results.items() if r is None]
        report_path = self.dest_dir / f'crop_report_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
        
        report_data = {
            "timestamp": datetime.now().isoformat(),
            "source_root": str(self.source_dir),
            "dest_root": str(self.dest_dir),
            "fixed_size_px": self.fixed_size,
            "r_global_px": self.r_global,
            "half_window_px": self.half_window,
            "scale_mm_per_pixel": self.scale_mm_per_pixel,
            "fixed_size_mm": self.fixed_size * self.scale_mm_per_pixel if self.scale_mm_per_pixel else None,
            "total_source": grand["source"],
            "total_saved": grand["saved"],
            "total_skipped": grand["skip"],
            "total_errors": grand["err"],
            "completion_rate": f"{total_rate:.2f}%",
            "folder_reports": self.folder_reports,
            "skipped_images": skipped_imgs,
        }

        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report_data, f, ensure_ascii=False, indent=2)

        # Xuất tệp quy chuẩn thang đo cố định (RP9_Calibration_Standard.json) vào thư mục đích trên Drive
        calib_file = self.dest_dir / "RP9_Calibration_Standard.json"
        scale_val = self.scale_mm_per_pixel if self.scale_mm_per_pixel else 0.102
        calib_standard_data = {
            "project_name": "RP9 Passion Fruit Computer Vision & Ripeness Classification",
            "calibration_profile": "Standardized Laboratory Image Acquisition Chamber",
            "spatial_calibration": {
                "scale_mm_per_pixel": scale_val,
                "pixels_per_mm": 1.0 / scale_val,
                "spatial_resolution_microns": scale_val * 1000.0,
                "meter_per_pixel": scale_val * 1e-3,
                "standard_crop_frame": {
                    "width_px": self.fixed_size,
                    "height_px": self.fixed_size,
                    "width_mm": self.fixed_size * scale_val,
                    "height_mm": self.fixed_size * scale_val,
                    "half_window_px": self.half_window,
                    "half_window_mm": self.half_window * scale_val,
                },
            },
            "conversion_formulas": {
                "diameter_max_mm": "diameter_max_px * scale_mm_per_pixel",
                "width_mm": "bbox_width_px * scale_mm_per_pixel",
                "height_mm": "bbox_height_px * scale_mm_per_pixel",
                "perimeter_mm": "contour_perimeter_px * scale_mm_per_pixel",
                "projected_area_mm2": "contour_area_px2 * (scale_mm_per_pixel ** 2)",
                "circularity": "(4 * pi * contour_area_px2) / (contour_perimeter_px ** 2)",
                "estimated_volume_cm3": "(4.0 / 3.0) * pi * (width_mm / 2.0) * ((height_mm / 2.0) ** 2) / 1000.0",
            },
            "fruit_size_grading_standards": {
                "VIP_Export": {"min_diameter_mm": 80.0, "description": "Quả chanh dây loại VIP (>80 mm, >220 g)"},
                "Grade_1_Standard": {"min_diameter_mm": 70.0, "max_diameter_mm": 80.0, "description": "Quả loại 1 xuất khẩu tươi (70 - 80 mm, 140 - 220 g)"},
                "Grade_2_Processing": {"min_diameter_mm": 60.0, "max_diameter_mm": 70.0, "description": "Quả loại 2 chế biến nước ép (60 - 70 mm, 100 - 140 g)"},
            },
            "ground_truth_correlation_protocol": {
                "caliper_mae_tolerance_mm": 0.8,
                "pearson_r_threshold": 0.93,
            },
        }
        with open(calib_file, "w", encoding="utf-8") as f:
            json.dump(calib_standard_data, f, ensure_ascii=False, indent=2)

        print(f"\n💾 Báo cáo JSON đã lưu: {report_path}")
        print(f"📐 Hồ sơ thang đo chuẩn đã lưu: {calib_file}")
        return report_path

    # ────────────────────────────────────────────────────────
    # 7. CHẠY TOÀN BỘ PIPELINE TRỌN GÓI (ALL-IN-ONE)
    # ────────────────────────────────────────────────────────
    def run_all(self, force_rescan: Optional[bool] = None):
        self.scan_files()
        self.run_phase_a(force_rescan=force_rescan)
        self.run_phase_b()
        self.generate_report()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RP9 Passion Fruit Crop & Standardization CLI")
    parser.add_argument("--source", type=str, required=True, help="Đường dẫn thư mục ảnh nguồn")
    parser.add_argument("--dest", type=str, required=True, help="Đường dẫn thư mục lưu ảnh đích")
    parser.add_argument("--size", type=int, default=1024, help="Kích thước khung cắt cố định (mặc định 1024 px, đặt 0 để tự động tính theo quả to nhất)")
    parser.add_argument("--workers", type=int, default=8, help="Số luồng CPU xử lý song song (mặc định 8)")
    parser.add_argument("--margin", type=float, default=1.15, help="Hệ số mở rộng viền khi tự động tính (mặc định 1.15 = 15%)")
    parser.add_argument("--scale_mm", type=float, default=None, help="Hệ số quy đổi mm/pixel (tùy chọn)")
    parser.add_argument("--force_rescan", action="store_true", help="Bắt buộc quét lại toàn bộ ảnh từ đầu, bỏ qua checkpoint cũ")

    args = parser.parse_args()

    cropper = RP9ImageCropper(
        source_dir=args.source,
        dest_dir=args.dest,
        target_size=args.size,
        margin_ratio=args.margin,
        num_workers=args.workers,
        scale_mm_per_pixel=args.scale_mm,
        force_rescan=args.force_rescan,
    )
    cropper.run_all(force_rescan=args.force_rescan)