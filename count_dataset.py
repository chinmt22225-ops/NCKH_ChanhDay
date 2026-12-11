"""
RP9 Passion Fruit - Dataset Statistics & Folder Image Counter
==============================================================
Công cụ tự động quét, đếm và thống kê số lượng ảnh của từng ngưỡng độ chín,
hỗ trợ gom nhóm 10 ngưỡng -> 5 ngưỡng, xuất bảng Markdown, LaTeX (Overleaf)
và file CSV/JSON chi tiết.

Tác giả: AI Research & Engineering Pipeline
Phiên bản: 1.0 (Hỗ trợ 100% Google Drive / Unicode / Colab / Overleaf Export)
"""

import os
import re
import sys
import json
import unicodedata
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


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


def natural_sort_key(s: str) -> list:
    """Tách số để sắp xếp tự nhiên: 0-10, 10-20, 20-30,... thay vì thứ tự chữ cái."""
    return [int(text) if text.isdigit() else text.lower() for text in re.split(r'(\d+)', str(s))]


def is_valid_image(p: Path) -> bool:
    """Kiểm tra file ảnh hợp lệ, bỏ qua rác hệ thống."""
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    if p.suffix.lower() not in valid_exts:
        return False
    if p.name.startswith(".") or "Thumbs.db" in p.name:
        return False
    if "__MACOSX" in p.parts:
        return False
    return True


def count_images_in_dataset(
    dataset_dir: Union[str, Path],
    output_dir: Optional[Union[str, Path]] = None,
    export_latex: bool = True,
    export_csv: bool = True,
    export_json: bool = True,
) -> Dict[str, int]:
    """
    Đếm số lượng ảnh của từng thư mục ngưỡng độ chín và in thống kê.
    """
    check_and_mount_colab_drive(dataset_dir)
    root = resolve_path_smart(dataset_dir)

    if not root.exists():
        raise FileNotFoundError(f"❌ Không tìm thấy thư mục: {dataset_dir}")

    # Tìm tất cả các thư mục con trực tiếp hoặc chứa ảnh
    subdirs = sorted([d for d in root.iterdir() if d.is_dir() and not d.name.startswith(".")], key=lambda x: natural_sort_key(x.name))
    
    # Nếu không có thư mục con, duyệt toàn bộ
    if not subdirs:
        subdirs = [root]

    folder_counts = {}
    total_images = 0

    for folder in subdirs:
        # Tìm tất cả ảnh trong thư mục này
        imgs = [f for f in folder.rglob("*") if f.is_file() and is_valid_image(f)]
        count = len(imgs)
        folder_counts[folder.name] = count
        total_images += count

    # In Bảng Báo Cáo Ra Màn Hình
    print("\n" + "=" * 72)
    print(f"📊 THỐNG KÊ SỐ LƯỢNG ẢNH THEO TỪNG NGƯỠNG ĐỘ CHÍN")
    print(f"📂 Thư mục nguồn  : {root}")
    print(f"📁 Tổng số thư mục: {len(folder_counts)} | 🖼️  Tổng số ảnh: {total_images}")
    print("=" * 72)
    print(f"{'NGƯỠNG / THƯ MỤC':<25} {'SỐ LƯỢNG (ẢNH)':>15} {'TỶ LỆ (%)':>12}  {'BIỂU ĐỒ':<15}")
    print("-" * 72)

    max_count = max(folder_counts.values()) if folder_counts else 1
    bar_width = 15

    for folder_name, count in folder_counts.items():
        pct = (count / total_images * 100) if total_images > 0 else 0
        filled = int(round(bar_width * (count / max_count))) if max_count > 0 else 0
        bar = "█" * filled + "░" * (bar_width - filled)
        print(f"📁 {folder_name:<22} {count:>12} ảnh {pct:>11.1f}%  {bar}")

    print("-" * 72)
    print(f"{'👉 TỔNG CỘNG DATASET':<25} {total_images:>12} ảnh {100.0:>11.1f}%")
    print("=" * 72 + "\n")

    # ── GOM NHÓM 10 NGƯỠNG THÀNH 5 NGƯỠNG ──
    group_5_scheme = {
        "0% - 20% (Xanh)": ["0-10", "10-20", "0%-10%", "10%-20%", "0-10%", "10-20%"],
        "20% - 40% (Ửng tím)": ["20-30", "30-40", "20%-30%", "30%-40%", "20-30%", "30-40%"],
        "40% - 60% (Nửa chín)": ["40-50", "50-60", "40%-50%", "50%-60%", "40-50%", "50-60%"],
        "60% - 80% (Chín tới)": ["60-70", "70-80", "60%-70%", "70%-80%", "60-70%", "70-80%"],
        "80% - 100% (Chín muồi)": ["80-90", "90-100", "80%-90%", "90%-100%", "80-90%", "90-100%"],
    }

    five_stage_counts = {}
    matched_any = False
    for group_name, patterns in group_5_scheme.items():
        group_sum = 0
        for p in patterns:
            for fname, cnt in folder_counts.items():
                if fname.strip().lower() == p.lower():
                    group_sum += cnt
                    matched_any = True
        five_stage_counts[group_name] = group_sum

    if matched_any:
        print("🎯 BẢNG ĐỐI SÁNH GOM NHÓM 5 CẤP ĐỘ ĐỘ CHÍN (BƯỚC NHẢY 20%):")
        print("-" * 68)
        print(f"{'CẤP ĐỘ 5 NGƯỠNG':<32} {'SỐ LƯỢNG (ẢNH)':>15} {'TỶ LỆ (%)':>12}")
        print("-" * 68)
        for gname, gcount in five_stage_counts.items():
            gpct = (gcount / total_images * 100) if total_images > 0 else 0
            print(f"🔸 {gname:<29} {gcount:>12} ảnh {gpct:>11.1f}%")
        print("-" * 68)
        print(f"{'👉 TỔNG 5 CẤP ĐỘ':<32} {sum(five_stage_counts.values()):>12} ảnh {100.0:>11.1f}%\n")

    # ── XUẤT RA FILE (CSV, JSON, LATEX) ──
    out_dir = Path(output_dir) if output_dir else root
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Xuất CSV
    if export_csv:
        csv_path = out_dir / "dataset_count_summary.csv"
        rows = ["Folder,Image_Count,Percentage"]
        for fname, count in folder_counts.items():
            pct = (count / total_images * 100) if total_images > 0 else 0
            rows.append(f'"{fname}",{count},{pct:.2f}')
        rows.append(f'"TOTAL",{total_images},100.00')
        csv_path.write_text("\n".join(rows), encoding="utf-8-sig")
        print(f"💾 Đã lưu file CSV: {csv_path}")

    # 2. Xuất JSON
    if export_json:
        json_path = out_dir / "dataset_count_summary.json"
        json_data = {
            "dataset_root": str(root),
            "total_images": total_images,
            "counts_per_folder": folder_counts,
            "five_stage_grouped_counts": five_stage_counts if matched_any else None,
        }
        json_path.write_text(json.dumps(json_data, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"📊 Đã lưu file JSON: {json_path}")

    # 3. Xuất bảng LaTeX Overleaf
    if export_latex:
        tex_path = out_dir / "dataset_table_overleaf.tex"
        latex_lines = [
            r"% --- BẢNG THỐNG KÊ SỐ LƯỢNG ẢNH ĐỘ CHÍN (COPY VÀO OVERLEAF) ---",
            r"\begin{table}[H]",
            r"\centering",
            r"\caption{Phân bố số lượng ảnh chanh dây RP9 theo từng cấp độ chín.}",
            r"\label{tab:dataset_counts}",
            r"\small",
            r"\begin{tabular}{lrr}",
            r"\toprule",
            r"\textbf{Ngưỡng / Thư mục} & \textbf{Số lượng (ảnh)} & \textbf{Tỷ lệ (\%)} \\",
            r"\midrule",
        ]
        for fname, count in folder_counts.items():
            pct = (count / total_images * 100) if total_images > 0 else 0
            clean_name = fname.replace("%", r"\%").replace("_", r"\_")
            latex_lines.append(f"{clean_name} & {count} & {pct:.1f}\\% \\\\")
        
        latex_lines.extend([
            r"\midrule",
            f"\\textbf{{Tổng cộng}} & \\textbf{{{total_images}}} & \\textbf{{100.0\\%}} \\\\",
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
        ])
        tex_path.write_text("\n".join(latex_lines), encoding="utf-8")
        print(f"📑 Đã tạo file LaTeX Overleaf: {tex_path}\n")

    return folder_counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RP9 Passion Fruit Dataset Image Counter CLI")
    parser.add_argument("--dir", type=str, required=True, help="Đường dẫn thư mục chứa dataset (ví dụ: /content/drive/MyDrive/RP9_Crop_Results_V2)")
    parser.add_argument("--output", type=str, default=None, help="Thư mục lưu báo cáo (mặc định lưu cùng thư mục dữ liệu)")
    
    args = parser.parse_args()
    count_images_in_dataset(dataset_dir=args.dir, output_dir=args.output)
