"""
RP9 Passion Fruit - Physical Metric Measurement & Spatial Calibration Tool
===========================================================================
Công cụ chuyên dụng đo đạc và trích xuất chỉ số hình thái học thực tế (mm, mm², cm³)
trực tiếp từ tập ảnh đã cắt chuẩn hóa (Cropped Images) phục vụ phân tích Ground Truth,
huấn luyện mô hình AI và viết báo cáo Nghiên cứu Khoa học.

Tác giả: AI Research & Engineering Pipeline
Phiên bản: 1.0 (Đo đạc ảnh đã crop & Tự động xuất báo cáo thống kê CSV/JSON/Plots)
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
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Union
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm


def check_and_mount_colab_drive(folder_path: Union[str, Path]) -> Path:
    """Tự động kiểm tra và Mount Google Drive nếu chạy trên Google Colab."""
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
    """Chuẩn hóa đường dẫn Unicode và tự động tìm thư mục."""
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
                if unicodedata.normalize("NFC", item.name).strip().lower() == target_name_norm:
                    return item
        except Exception:
            pass
    return p


def safe_imread_unicode(img_path: Union[str, Path]) -> Optional[np.ndarray]:
    """Đọc ảnh an toàn tương thích 100% với đường dẫn tiếng Việt có dấu."""
    try:
        p = Path(img_path)
        img_bytes = p.read_bytes()
        img_arr = np.frombuffer(img_bytes, dtype=np.uint8)
        return cv2.imdecode(img_arr, cv2.IMREAD_COLOR)
    except Exception:
        return None


class RP9MetricsExtractor:
    """
    Bộ trích xuất chỉ số hình thái học và kích thước thực tế từ ảnh chanh dây đã cắt.
    """

    def __init__(
        self,
        input_dir: Union[str, Path],
        output_dir: Optional[Union[str, Path]] = None,
        scale_mm_per_pixel: float = 0.102,
        num_workers: int = 8,
        min_area_px: int = 2000,
    ):
        check_and_mount_colab_drive(input_dir)
        self.input_dir = resolve_path_smart(input_dir)
        
        if output_dir:
            check_and_mount_colab_drive(output_dir)
            self.output_dir = Path(str(output_dir).strip("'\""))
        else:
            self.output_dir = self.input_dir

        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.scale_mm = scale_mm_per_pixel
        self.num_workers = num_workers
        self.min_area_px = min_area_px
        self.df_results: Optional[pd.DataFrame] = None

    def measure_single_image(self, img_bgr: np.ndarray) -> Optional[dict]:
        """Đo đạc các thông số pixel và quy đổi sang đơn vị vật lý (mm, mm², cm³)."""
        if img_bgr is None:
            return None

        H, W = img_bgr.shape[:2]
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (11, 11), 0)
        otsu_val, _ = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thresh_val = max(30, int(otsu_val * 0.82))
        _, binary = cv2.threshold(blurred, thresh_val, 255, cv2.THRESH_BINARY)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)

        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None

        # Lọc contour lớn nhất (quả chanh dây ở giữa)
        cnt = max(contours, key=cv2.contourArea)
        area_px = float(cv2.contourArea(cnt))
        if area_px < self.min_area_px:
            return None

        x, y, w_px, h_px = cv2.boundingRect(cnt)
        perimeter_px = float(cv2.arcLength(cnt, True))

        M = cv2.moments(cnt)
        if M["m00"] > 0:
            cx = float(M["m10"] / M["m00"])
            cy = float(M["m01"] / M["m00"])
            pts = cnt.reshape(-1, 2).astype(np.float32)
            centroid = np.array([cx, cy])
            dists = np.linalg.norm(pts - centroid, axis=1)
            r_max_px = float(dists.max())
            r_mean_px = float(dists.mean())
        else:
            cx, cy = float(x + w_px / 2.0), float(y + h_px / 2.0)
            r_max_px = float(max(w_px, h_px) / 2.0)
            r_mean_px = r_max_px

        # ── QUY ĐỔI SANG ĐƠN VỊ VẬT LÝ THỰC TẾ ──
        d_max_mm = (r_max_px * 2.0) * self.scale_mm
        d_mean_mm = (r_mean_px * 2.0) * self.scale_mm
        width_mm = w_px * self.scale_mm
        height_mm = h_px * self.scale_mm
        area_mm2 = area_px * (self.scale_mm ** 2)
        perimeter_mm = perimeter_px * self.scale_mm
        aspect_ratio = width_mm / height_mm if height_mm > 0 else 1.0

        # Độ tròn Circularity (1.0 = hình tròn hoàn hảo)
        circularity = (4.0 * math.pi * area_px) / (perimeter_px ** 2) if perimeter_px > 0 else 0.0

        # Đường kính tương đương (Equivalent Diameter)
        d_equiv_mm = 2.0 * math.sqrt(area_mm2 / math.pi)

        # Thể tích ước tính dạng Ellipsoid (cm³)
        volume_cm3 = (4.0 / 3.0) * math.pi * (width_mm / 2.0) * ((height_mm / 2.0) ** 2) / 1000.0

        # Tỷ lệ diện tích quả chiếm trong khung cắt (%)
        frame_area_mm2 = (W * self.scale_mm) * (H * self.scale_mm)
        fill_ratio_pct = (area_mm2 / frame_area_mm2) * 100.0 if frame_area_mm2 > 0 else 0.0

        # Phân hạng kích thước thương mại
        if d_max_mm >= 80.0:
            size_grade = "Loại VIP (>80mm)"
        elif d_max_mm >= 70.0:
            size_grade = "Loại 1 (70-80mm)"
        elif d_max_mm >= 60.0:
            size_grade = "Loại 2 (60-70mm)"
        else:
            size_grade = "Loại 3 (<60mm)"

        return {
            "diameter_max_mm": round(d_max_mm, 2),
            "diameter_mean_mm": round(d_mean_mm, 2),
            "diameter_equiv_mm": round(d_equiv_mm, 2),
            "width_mm": round(width_mm, 2),
            "height_mm": round(height_mm, 2),
            "aspect_ratio": round(aspect_ratio, 3),
            "area_mm2": round(area_mm2, 1),
            "perimeter_mm": round(perimeter_mm, 2),
            "circularity": round(circularity, 3),
            "est_volume_cm3": round(volume_cm3, 2),
            "frame_fill_ratio_pct": round(fill_ratio_pct, 1),
            "size_grade": size_grade,
            "cx_px": round(cx, 1),
            "cy_px": round(cy, 1),
            "r_max_px": round(r_max_px, 1),
            "area_px": int(area_px),
        }

    def run(self, save_csv: bool = True, save_summary: bool = True, save_plot: bool = True) -> pd.DataFrame:
        """Chạy quét đa luồng trên toàn bộ ảnh đã crop và lưu báo cáo."""
        if not self.input_dir.exists():
            raise FileNotFoundError(f"❌ Không tìm thấy thư mục ảnh đã cắt: {self.input_dir}")

        all_files = sorted(list(self.input_dir.rglob("*")))
        img_paths = [
            p for p in all_files 
            if p.is_file() 
            and p.suffix.lower() in (".jpg", ".jpeg", ".png")
            and not p.name.startswith(".")
            and "__MACOSX" not in p.parts
        ]

        if not img_paths:
            raise ValueError(f"❌ Không tìm thấy tệp ảnh nào trong: {self.input_dir}")

        subfolders = set(p.parent for p in img_paths)
        print("=" * 75)
        print(f"📐 RP9 PHYSICAL METRIC EXTRACTOR (Scale = {self.scale_mm} mm/px)")
        print("=" * 75)
        print(f"📂 Thư mục nguồn  : {self.input_dir}")
        print(f"🖼️  Tổng số ảnh    : {len(img_paths)} ảnh trên {len(subfolders)} thư mục con")
        print(f"⚡ Xử lý đa luồng: {self.num_workers} workers\n")

        def _worker(p: Path):
            img = safe_imread_unicode(p)
            metrics = self.measure_single_image(img)
            if metrics is not None:
                rel_folder = p.parent.relative_to(self.input_dir) if p.parent != self.input_dir else Path(".")
                record = {
                    "folder": str(rel_folder),
                    "filename": p.name,
                    **metrics,
                    "filepath": str(p),
                }
                return record
            return None

        records = []
        with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
            futures = [executor.submit(_worker, p) for p in img_paths]
            for f in tqdm(as_completed(futures), total=len(futures), desc="Đang đo đạc", unit="ảnh"):
                res = f.result()
                if res is not None:
                    records.append(res)

        if not records:
            print("❌ Không đo đạc được ảnh nào. Vui lòng kiểm tra lại chất lượng ảnh crop.")
            return pd.DataFrame()

        df = pd.DataFrame(records)
        df.sort_values(by=["folder", "filename"], inplace=True)
        self.df_results = df

        self.output_dir.mkdir(parents=True, exist_ok=True)

        # 1. Lưu CSV
        csv_path = self.output_dir / "RP9_Fruit_Measurements.csv"
        if save_csv:
            df.to_csv(csv_path, index=False, encoding="utf-8-sig")
            print(f"\n💾 Đã lưu bảng chỉ số đầy đủ (CSV): {csv_path}")

        # 2. Lưu Summary JSON
        summary_path = self.output_dir / "RP9_Measurement_Summary.json"
        if save_summary:
            summary = {
                "timestamp": datetime.now().isoformat(),
                "total_measured": len(df),
                "scale_mm_per_pixel": self.scale_mm,
                "overall_statistics": {
                    "diameter_max_mm": {
                        "mean": round(float(df["diameter_max_mm"].mean()), 2),
                        "std": round(float(df["diameter_max_mm"].std()), 2),
                        "min": round(float(df["diameter_max_mm"].min()), 2),
                        "median": round(float(df["diameter_max_mm"].median()), 2),
                        "max": round(float(df["diameter_max_mm"].max()), 2),
                    },
                    "area_mm2": {
                        "mean": round(float(df["area_mm2"].mean()), 1),
                        "std": round(float(df["area_mm2"].std()), 1),
                        "min": round(float(df["area_mm2"].min()), 1),
                        "max": round(float(df["area_mm2"].max()), 1),
                    },
                    "circularity": {
                        "mean": round(float(df["circularity"].mean()), 3),
                        "std": round(float(df["circularity"].std()), 3),
                    },
                    "est_volume_cm3": {
                        "mean": round(float(df["est_volume_cm3"].mean()), 2),
                        "min": round(float(df["est_volume_cm3"].min()), 2),
                        "max": round(float(df["est_volume_cm3"].max()), 2),
                    },
                    "grade_counts": df["size_grade"].value_counts().to_dict(),
                },
                "folder_summary": df.groupby("folder")[["diameter_max_mm", "area_mm2", "circularity", "est_volume_cm3"]].agg(["mean", "std", "min", "max"]).round(2).to_dict(),
            }
            with open(summary_path, "w", encoding="utf-8") as f:
                json.dump(summary, f, ensure_ascii=False, indent=2)
            print(f"📊 Đã lưu báo cáo thống kê tóm tắt (JSON): {summary_path}")

        # 3. Vẽ biểu đồ phân phối thống kê
        if save_plot:
            try:
                import matplotlib.pyplot as plt
                plot_path = self.output_dir / "RP9_Morphology_Distribution.png"
                fig, axes = plt.subplots(2, 2, figsize=(12, 10))

                # Biểu đồ 1: Phân phối đường kính cực đại
                axes[0, 0].hist(df["diameter_max_mm"], bins=25, color="mediumpurple", edgecolor="black", alpha=0.85)
                axes[0, 0].axvline(df["diameter_max_mm"].mean(), color="red", ls="--", label=f"Mean = {df['diameter_max_mm'].mean():.1f} mm")
                axes[0, 0].set_title("Phân phối Đường kính Cực đại D_max (mm)", fontsize=11, fontweight="bold")
                axes[0, 0].set_xlabel("Đường kính (mm)")
                axes[0, 0].set_ylabel("Số lượng ảnh")
                axes[0, 0].legend()
                axes[0, 0].grid(True, alpha=0.3)

                # Biểu đồ 2: Phân phối diện tích mặt cắt
                axes[0, 1].hist(df["area_mm2"], bins=25, color="coral", edgecolor="black", alpha=0.85)
                axes[0, 1].axvline(df["area_mm2"].mean(), color="blue", ls="--", label=f"Mean = {df['area_mm2'].mean():.0f} mm²")
                axes[0, 1].set_title("Phân phối Diện tích Mặt cắt 2D (mm²)", fontsize=11, fontweight="bold")
                axes[0, 1].set_xlabel("Diện tích (mm²)")
                axes[0, 1].set_ylabel("Số lượng ảnh")
                axes[0, 1].legend()
                axes[0, 1].grid(True, alpha=0.3)

                # Biểu đồ 3: Phân phối độ tròn Circularity
                axes[1, 0].hist(df["circularity"], bins=25, color="teal", edgecolor="black", alpha=0.85)
                axes[1, 0].axvline(df["circularity"].mean(), color="red", ls="--", label=f"Mean = {df['circularity'].mean():.2f}")
                axes[1, 0].set_title("Phân phối Độ tròn Circularity (4πA / P²)", fontsize=11, fontweight="bold")
                axes[1, 0].set_xlabel("Độ tròn (1.0 = Tròn hoàn hảo)")
                axes[1, 0].set_ylabel("Số lượng ảnh")
                axes[1, 0].legend()
                axes[1, 0].grid(True, alpha=0.3)

                # Biểu đồ 4: Phân phối thể tích ước lượng
                axes[1, 1].hist(df["est_volume_cm3"], bins=25, color="seagreen", edgecolor="black", alpha=0.85)
                axes[1, 1].axvline(df["est_volume_cm3"].mean(), color="darkorange", ls="--", label=f"Mean = {df['est_volume_cm3'].mean():.1f} cm³")
                axes[1, 1].set_title("Phân phối Thể tích / Khối lượng Ước tính (cm³ ~ g)", fontsize=11, fontweight="bold")
                axes[1, 1].set_xlabel("Thể tích (cm³)")
                axes[1, 1].set_ylabel("Số lượng ảnh")
                axes[1, 1].legend()
                axes[1, 1].grid(True, alpha=0.3)

                plt.suptitle(f"BÁO CÁO PHÂN PHỐI HÌNH THÁI HỌC CHANH DÂY RP9 (N={len(df)} ảnh)", fontsize=13, fontweight="bold")
                plt.tight_layout()
                plt.savefig(str(plot_path), dpi=200)
                plt.close()
                print(f"📈 Đã lưu biểu đồ phân bố thống kê: {plot_path}")
            except Exception as e:
                print(f"⚠️ Không vẽ được biểu đồ: {e}")

        # In bảng tóm tắt ra Terminal
        print("\n" + "=" * 75)
        print("🏆 TỔNG HỢP KÍCH THƯỚC TOÀN BỘ DATASET:")
        print("=" * 75)
        print(f" • Tổng số ảnh đo đạc thành công : {len(df)} / {len(img_paths)} ({len(df)/len(img_paths)*100:.1f}%)")
        print(f" • Đường kính trung bình           : {df['diameter_max_mm'].mean():.2f} ± {df['diameter_max_mm'].std():.2f} mm")
        print(f" • Đường kính nhỏ nhất / lớn nhất  : {df['diameter_max_mm'].min():.2f} mm / {df['diameter_max_mm'].max():.2f} mm")
        print(f" • Diện tích mặt cắt trung bình    : {df['area_mm2'].mean():.1f} ± {df['area_mm2'].std():.1f} mm²")
        print(f" • Thể tích quả trung bình         : {df['est_volume_cm3'].mean():.1f} ± {df['est_volume_cm3'].std():.1f} cm³ (~gram)")
        print(f" • Độ tròn trung bình (Circularity): {df['circularity'].mean():.3f}")
        print("-" * 75)
        print("🏷️  PHÂN BỐ CẤP HẠNG KÍCH THƯỚC THƯƠNG MẠI:")
        for grade, count in df["size_grade"].value_counts().items():
            print(f"   • {grade:<25}: {count:>4} quả ({count/len(df)*100:>5.1f}%)")
        print("=" * 75)

        return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RP9 Passion Fruit Metric Extractor & Spatial Calibration CLI")
    parser.add_argument("--input", type=str, required=True, help="Đường dẫn thư mục chứa ảnh ĐÃ CẮT (ví dụ: /content/drive/MyDrive/RP9_Crop_Results_V2)")
    parser.add_argument("--output", type=str, default=None, help="Thư mục lưu file kết quả CSV, JSON, PNG (mặc định lưu cùng thư mục input)")
    parser.add_argument("--scale_mm", type=float, default=0.102, help="Hệ số quy đổi mm/pixel (mặc định 0.102)")
    parser.add_argument("--workers", type=int, default=8, help="Số luồng CPU xử lý song song (mặc định 8)")
    parser.add_argument("--no_plot", action="store_true", help="Không xuất file ảnh biểu đồ PNG")

    args = parser.parse_args()

    extractor = RP9MetricsExtractor(
        input_dir=args.input,
        output_dir=args.output,
        scale_mm_per_pixel=args.scale_mm,
        num_workers=args.workers,
    )
    extractor.run(save_plot=not args.no_plot)
