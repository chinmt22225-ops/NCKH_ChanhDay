"""
RP9 Passion Fruit - Baseline Size Finder & Spatial Calibration (Google Drive & Colab Ready)
===========================================================================================
Script chuyên dụng tìm quả chanh dây có ĐƯỜNG KÍNH CỰC ĐẠI lớn nhất trong dataset,
xuất bảng Top quả lớn nhất, hỗ trợ quy đổi ra kích thước vật lý thực tế (mm)
và đưa ra kích thước khung cắt Baseline chuẩn cho các mô hình Deep Learning (EfficientNet).

Tính năng tối ưu cho Google Drive & Google Colab:
  - Tự động phát hiện và kết nối (Auto-mount) Google Drive nếu đang chạy trên Colab.
  - Quét đệ quy sâu (deep recursive) qua MỌI thư mục con trong Drive.
  - Xử lý đường dẫn tiếng Việt có dấu, khoảng trắng và ký tự đặc biệt an toàn 100%.
  - Tự động bỏ qua file rác hệ thống (.DS_Store, __MACOSX, .trash).
"""

import os
import sys
import cv2
import math
import argparse
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm


def check_and_mount_colab_drive(folder_path: Union[str, Path]) -> Path:
    """
    Tự động kiểm tra và Mount Google Drive nếu chạy trong môi trường Google Colab.
    """
    p_str = str(folder_path).strip("'\"")
    folder = Path(p_str)

    # Kiểm tra nếu đang chạy trên Google Colab
    is_colab = "google.colab" in sys.modules or Path("/content").exists()
    
    if is_colab and str(folder).startswith("/content/drive"):
        drive_mount_point = Path("/content/drive")
        # Kiểm tra xem Drive đã được mount chưa
        if not (drive_mount_point / "MyDrive").exists():
            print("🔗 Phát hiện Google Colab: Đang tự động kết nối (mount) Google Drive...")
            try:
                from google.colab import drive
                drive.mount(str(drive_mount_point))
                print("✅ Kết nối Google Drive thành công!")
            except Exception as e:
                print(f"⚠️ Cảnh báo Mount Drive: {e}")

    return folder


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


def detect_fruit_metrics(
    img_bgr: np.ndarray,
    min_area: int = 2000,
    max_area_ratio: float = 0.40,
    min_aspect: float = 0.45,
    max_aspect: float = 2.20,
    min_saturation: int = 18,
    r_min: float = 40.0,
    r_max: float = 1500.0,
) -> Optional[dict]:
    """
    Nhận diện quả chanh dây và trích xuất các chỉ số hình học theo pixel.
    Tự động lọc nhiễu phông vải và thanh chuẩn màu/mã QR.
    """
    if img_bgr is None:
        return None

    H, W = img_bgr.shape[:2]
    max_area = max_area_ratio * W * H
    half_diag = math.sqrt(W**2 + H**2) / 2.0
    img_center = np.array([W / 2.0, H / 2.0])

    # 1. Grayscale + Khử nhiễu ISO
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (11, 11), 0)

    # 2. Ngưỡng Otsu kết hợp ngưỡng sàn
    otsu_val, _ = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresh_val = max(35, int(otsu_val * 0.85))
    _, binary = cv2.threshold(blurred, thresh_val, 255, cv2.THRESH_BINARY)

    # 3. Morphology làm sạch bụi và liền khối quả
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_open, iterations=2)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_close, iterations=2)

    # 4. Tìm contours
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
        if not (min_area <= area <= max_area):
            continue

        x, y, w, h = cv2.boundingRect(cnt)
        aspect = w / h if h > 0 else 0
        if not (min_aspect <= aspect <= max_aspect):
            continue

        mask = np.zeros((H, W), dtype=np.uint8)
        cv2.drawContours(mask, [cnt], -1, 255, thickness=cv2.FILLED)
        mean_sat = cv2.mean(s_channel, mask=mask)[0]
        if mean_sat < min_saturation:
            continue

        M = cv2.moments(cnt)
        if M["m00"] == 0:
            continue
        cx = M["m10"] / M["m00"]
        cy = M["m01"] / M["m00"]

        # Điểm số ưu tiên tâm ảnh
        dist_to_center = np.linalg.norm(np.array([cx, cy]) - img_center)
        centrality = max(0.0, 1.0 - (dist_to_center / half_diag))
        score = math.sqrt(area) * (centrality**2)

        if score > best_score:
            best_score = score
            best = (cnt, cx, cy, area, w, h, x, y)

    if best is None:
        return None

    cnt, cx, cy, area, bbox_w, bbox_h, bbox_x, bbox_y = best
    pts = cnt.reshape(-1, 2).astype(np.float32)
    centroid = np.array([cx, cy])
    dists = np.linalg.norm(pts - centroid, axis=1)
    r_max_val = float(dists.max())
    r_mean_val = float(dists.mean())

    if not (r_min <= r_max_val <= r_max):
        return None

    return {
        "cx": cx,
        "cy": cy,
        "r_max": r_max_val,
        "diameter_max": r_max_val * 2.0,
        "r_mean": r_mean_val,
        "area": area,
        "bbox_w": bbox_w,
        "bbox_h": bbox_h,
        "bbox_x": bbox_x,
        "bbox_y": bbox_y,
    }


def find_largest_passion_fruit(
    folder_path: Union[str, Path],
    scale_mm_per_pixel: Optional[float] = None,
    top_k: int = 5,
    margin_ratio: float = 1.15,
    num_workers: int = 8,
    save_vis_path: Optional[Union[str, Path]] = "largest_fruit_vis.jpg",
) -> Optional[dict]:
    """
    Quét đệ quy toàn bộ thư mục (kể cả trên Google Drive), tìm quả lớn nhất theo ĐƯỜNG KÍNH CỰC ĐẠI,
    in bảng xếp hạng Top-K và quy đổi sang kích thước vật lý (mm).
    """
    # 1. Tự động kiểm tra & Mount Google Drive nếu chạy Colab
    folder = check_and_mount_colab_drive(folder_path)

    if not folder.exists():
        raise FileNotFoundError(f"❌ Thư mục không tồn tại: {folder}\n   👉 Hãy kiểm tra lại đường dẫn Drive hoặc đã Mount Drive chưa.")

    extensions = (".jpg", ".jpeg", ".png", ".bmp")
    
    # 2. Quét đệ quy thông minh, bỏ qua các file/folder ẩn của Drive & macOS
    print(f"🔍 Đang quét đệ quy các thư mục trong: '{folder}'...")
    all_files = sorted(list(folder.rglob("*")))
    all_img_paths = [
        p for p in all_files 
        if p.is_file() 
        and p.suffix.lower() in extensions 
        and not p.name.startswith(".") 
        and "__MACOSX" not in p.parts
    ]

    if not all_img_paths:
        print(f"❌ Không tìm thấy tệp ảnh nào trong thư mục: {folder}")
        return None

    # Thống kê số lượng folder con
    subfolders = set(p.parent for p in all_img_paths)
    print(f"📂 Tìm thấy {len(all_img_paths)} ảnh trải dài trên {len(subfolders)} thư mục con.")
    print(f"⚡ Đang phân tích đa luồng ({num_workers} luồng)...")

    def _worker(p: Path):
        try:
            img = safe_imread_unicode(p)
            res = detect_fruit_metrics(img)
            return p, res
        except Exception:
            return p, None

    results = []
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = [executor.submit(_worker, p) for p in all_img_paths]
        for f in tqdm(as_completed(futures), total=len(futures), desc="Tiến độ quét", unit="ảnh"):
            p, res = f.result()
            if res is not None:
                # Lưu đường dẫn tương đối so với thư mục gốc để hiển thị rõ tên folder
                try:
                    rel_p = p.relative_to(folder)
                except Exception:
                    rel_p = p.name
                res["path"] = p
                res["rel_path"] = str(rel_p)
                results.append(res)

    if not results:
        print("❌ Không nhận diện được quả nào. Vui lòng kiểm tra lại ảnh đầu vào.")
        return None

    # SẮP XẾP THEO ĐƯỜNG KÍNH CỰC ĐẠI GIẢM DẦN (TIÊU CHÍ 1)
    results.sort(key=lambda x: x["diameter_max"], reverse=True)

    largest = results[0]
    rec_crop_size = math.ceil(largest["r_max"] * margin_ratio * 2)

    # ────────────────────────────────────────────────────────
    # 3. IN KẾT QUẢ QUẢ LỚN NHẤT (BASELINE)
    # ────────────────────────────────────────────────────────
    print("\n" + "═" * 84)
    print("🏆 QUẢ CHANH DÂY CÓ ĐƯỜNG KÍNH LỚN NHẤT TOÀN DATASET (BASELINE)")
    print("═" * 84)
    print(f"📁 Vị trí trong Drive   : {largest['rel_path']}")
    print(f"📂 Đường dẫn đầy đủ     : {largest['path']}")
    print(f"⭕ Đường kính cực đại    : {largest['diameter_max']:.2f} px", end="")
    if scale_mm_per_pixel:
        print(f"  →  {largest['diameter_max'] * scale_mm_per_pixel:.2f} mm")
    else:
        print()

    print(f"📏 Bán kính cực đại (R)  : {largest['r_max']:.2f} px", end="")
    if scale_mm_per_pixel:
        print(f"  →  {largest['r_max'] * scale_mm_per_pixel:.2f} mm")
    else:
        print()

    print(f"📦 Bounding Box (W × H)  : {largest['bbox_w']} × {largest['bbox_h']} px", end="")
    if scale_mm_per_pixel:
        print(f"  →  {largest['bbox_w'] * scale_mm_per_pixel:.1f} × {largest['bbox_h'] * scale_mm_per_pixel:.1f} mm")
    else:
        print()

    print(f"⬛ Diện tích quả         : {largest['area']:.0f} px²", end="")
    if scale_mm_per_pixel:
        print(f"  →  {largest['area'] * (scale_mm_per_pixel**2):.1f} mm²")
    else:
        print()

    print(f"🎯 Tọa độ tâm (Cx, Cy)   : ({largest['cx']:.1f}, {largest['cy']:.1f})")
    print("─" * 84)
    print(f"💡 GỢI Ý KHUNG CẮT CỐ ĐỊNH CHUẨN (BASELINE CROP SIZE):")
    print(f"   • Khung vuông (+{int((margin_ratio - 1) * 100)}% viền dự phòng): {rec_crop_size} × {rec_crop_size} px", end="")
    if scale_mm_per_pixel:
        print(f" ({rec_crop_size * scale_mm_per_pixel:.1f} × {rec_crop_size * scale_mm_per_pixel:.1f} mm)")
    else:
        print()
    print("═" * 84)

    # ────────────────────────────────────────────────────────
    # 4. IN BẢNG XẾP HẠNG TOP-K QUẢ LỚN NHẤT
    # ────────────────────────────────────────────────────────
    k = min(top_k, len(results))
    print(f"\n📊 BẢNG XẾP HẠNG TOP {k} QUẢ CHANH DÂY LỚN NHẤT:")
    if scale_mm_per_pixel:
        print("─" * 100)
        print(f"{'HẠNG':<6} {'VỊ TRÍ FILE / FOLDER TRONG DRIVE':<40} {'Đ.KÍNH (px)':>12} {'Đ.KÍNH (mm)':>14} {'DIỆN TÍCH (mm²)':>18}")
        print("─" * 100)
        for idx, r in enumerate(results[:k], 1):
            d_mm = r["diameter_max"] * scale_mm_per_pixel
            a_mm2 = r["area"] * (scale_mm_per_pixel**2)
            rel_display = r['rel_path']
            if len(rel_display) > 38:
                rel_display = "..." + rel_display[-35:]
            print(f"#{idx:<5} {rel_display:<40} {r['diameter_max']:>12.1f} {d_mm:>13.2f} mm {a_mm2:>15.1f} mm²")
        print("─" * 100)
    else:
        print("─" * 90)
        print(f"{'HẠNG':<6} {'VỊ TRÍ FILE / FOLDER TRONG DRIVE':<42} {'Đ.KÍNH CỰC ĐẠI (px)':>20} {'DIỆN TÍCH (px²)':>16}")
        print("─" * 90)
        for idx, r in enumerate(results[:k], 1):
            rel_display = r['rel_path']
            if len(rel_display) > 40:
                rel_display = "..." + rel_display[-37:]
            print(f"#{idx:<5} {rel_display:<42} {r['diameter_max']:>20.1f} {r['area']:>16.0f}")
        print("─" * 90)

    # ────────────────────────────────────────────────────────
    # 5. TRỰC QUAN HÓA & LƯU ẢNH MINH HỌA
    # ────────────────────────────────────────────────────────
    if save_vis_path:
        try:
            vis_img = safe_imread_unicode(largest["path"])
            if vis_img is not None:
                cx, cy = int(round(largest["cx"])), int(round(largest["cy"]))
                r_val = int(round(largest["r_max"]))

                # Vẽ vòng tròn đường kính cực đại (Xanh lá)
                cv2.circle(vis_img, (cx, cy), r_val, (0, 255, 0), 3)
                # Vẽ tâm quả (Đỏ)
                cv2.circle(vis_img, (cx, cy), 6, (0, 0, 255), -1)
                # Vẽ Bounding Box (Xanh dương)
                bx, by, bw, bh = largest["bbox_x"], largest["bbox_y"], largest["bbox_w"], largest["bbox_h"]
                cv2.rectangle(vis_img, (bx, by), (bx + bw, by + bh), (255, 120, 0), 2)

                # Chèn chú thích thông số lên ảnh
                if scale_mm_per_pixel:
                    txt1 = f"Max Diam: {largest['diameter_max']:.1f} px ({largest['diameter_max']*scale_mm_per_pixel:.1f} mm)"
                    txt2 = f"BBox: {bw*scale_mm_per_pixel:.1f}x{bh*scale_mm_per_pixel:.1f} mm | Area: {largest['area']*(scale_mm_per_pixel**2):.0f} mm2"
                else:
                    txt1 = f"Max Diam: {largest['diameter_max']:.1f} px (R: {largest['r_max']:.1f} px)"
                    txt2 = f"BBox: {bw}x{bh} px | Area: {int(largest['area'])} px2"

                cv2.putText(vis_img, txt1, (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 0), 3)
                cv2.putText(vis_img, txt2, (30, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 200, 0), 2)

                # Lưu ảnh an toàn
                is_success, buffer = cv2.imencode(".jpg", vis_img)
                if is_success:
                    Path(save_vis_path).write_bytes(buffer.tobytes())
                    print(f"\n🖼️  Đã lưu ảnh trực quan hóa quả lớn nhất tại: {save_vis_path}")
        except Exception as e:
            print(f"⚠️ Lỗi khi lưu ảnh minh họa: {e}")

    return {
        "largest_image_path": str(largest["path"]),
        "largest_relative_path": largest["rel_path"],
        "diameter_max_px": largest["diameter_max"],
        "r_max_px": largest["r_max"],
        "bbox_width_px": largest["bbox_w"],
        "bbox_height_px": largest["bbox_h"],
        "area_px": largest["area"],
        "recommended_crop_size_px": rec_crop_size,
        "diameter_max_mm": largest["diameter_max"] * scale_mm_per_pixel if scale_mm_per_pixel else None,
        "recommended_crop_size_mm": rec_crop_size * scale_mm_per_pixel if scale_mm_per_pixel else None,
        "total_scanned": len(all_img_paths),
        "total_detected": len(results),
        "top_k_results": results[:k],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RP9 Passion Fruit Baseline Size Finder (Google Drive & Colab Ready)")
    parser.add_argument("--folder", type=str, required=True, help="Đường dẫn đến thư mục ảnh trên Drive (VD: /content/drive/MyDrive/... hoặc D:/NCKH/...)")
    parser.add_argument("--scale_mm", type=float, default=None, help="Hệ số quy đổi mm/pixel (VD: 0.102). Nếu không truyền sẽ chỉ hiển thị pixel.")
    parser.add_argument("--top_k", type=int, default=5, help="Số lượng quả lớn nhất muốn in trong bảng xếp hạng (mặc định 5)")
    parser.add_argument("--margin", type=float, default=1.15, help="Hệ số mở rộng viền an toàn cho khung cắt (mặc định 1.15 = 15%%)")
    parser.add_argument("--workers", type=int, default=8, help="Số luồng CPU xử lý song song (mặc định 8)")
    parser.add_argument("--save_vis", type=str, default="largest_fruit_vis.jpg", help="Tên file ảnh trực quan hóa xuất ra (mặc định largest_fruit_vis.jpg)")

    args = parser.parse_args()

    find_largest_passion_fruit(
        folder_path=args.folder,
        scale_mm_per_pixel=args.scale_mm,
        top_k=args.top_k,
        margin_ratio=args.margin,
        num_workers=args.workers,
        save_vis_path=args.save_vis,
    )
