import os
import sys
import io
import cv2
import math
import unicodedata
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

# Đảm bảo in tiếng Việt chuẩn trên Windows console
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if sys.stderr and hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")


def resolve_path_smart(target_path):
    """Xử lý đường dẫn Unicode NFC/NFD và tìm file không phân biệt hoa thường."""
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


def safe_imread_unicode(img_path):
    """Đọc ảnh an toàn tương thích 100% tiếng Việt có dấu trên Windows."""
    try:
        p = Path(img_path)
        img_bytes = p.read_bytes()
        img_arr = np.frombuffer(img_bytes, dtype=np.uint8)
        return cv2.imdecode(img_arr, cv2.IMREAD_COLOR)
    except Exception as e:
        print(f"⚠️ Lỗi đọc file {img_path}: {e}")
        return None


def crop_fixed_frame(img_bgr, cx, cy, fixed_size=1024, pad_color=[0, 0, 0]):
    """Cắt khung chuẩn hóa không gian cố định fixed_size x fixed_size px (1024x1024 px) có bù viền đen nếu sát mép."""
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


def process_fruit_sample(
    img_bgr,
    fixed_size=1024,
    min_area=2000,
    max_area_ratio=0.85,
    min_aspect=0.45,
    max_aspect=2.20,
    min_saturation=15,
):
    """Phân đoạn Otsu, lọc thẻ màu và cắt khung chuẩn cố định 1024x1024 px."""
    if img_bgr is None:
        return None
    H, W = img_bgr.shape[:2]

    # 1. Chuyển ảnh xám và khử nhiễu Gauss
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (11, 11), 0)

    # 2. Phân đoạn Otsu thích nghi kết hợp ngưỡng an toàn
    otsu_val, _ = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresh_val = max(35, int(otsu_val * 0.85))
    _, binary = cv2.threshold(blurred, thresh_val, 255, cv2.THRESH_BINARY)

    # 3. Phép toán hình thái học kép (Open 7x7 và Close 15x15)
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k_open, iterations=2)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k_close, iterations=2)

    # 4. Tìm Contours & Bộ lọc độ bão hòa HSV loại thẻ màu
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    s_channel = img_hsv[:, :, 1]
    img_center = np.array([W / 2.0, H / 2.0])
    half_diag = math.sqrt(W**2 + H**2) / 2.0

    best_cnt = None
    best_score = -1.0
    best_cx, best_cy = W / 2.0, H / 2.0

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if not (min_area <= area <= max_area_ratio * W * H):
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        aspect = w / h if h > 0 else 0
        if not (min_aspect <= aspect <= max_aspect):
            continue

        mask_c = np.zeros((H, W), dtype=np.uint8)
        cv2.drawContours(mask_c, [cnt], -1, 255, thickness=cv2.FILLED)
        if cv2.mean(s_channel, mask=mask_c)[0] < min_saturation:
            continue

        M = cv2.moments(cnt)
        if M["m00"] == 0:
            continue
        cx, cy = M["m10"] / M["m00"], M["m01"] / M["m00"]
        dist = np.linalg.norm(np.array([cx, cy]) - img_center)
        score = math.sqrt(area) * (max(0.0, 1.0 - dist / half_diag) ** 2)
        if score > best_score:
            best_score = score
            best_cnt = cnt
            best_cx, best_cy = cx, cy

    if best_cnt is None:
        return None

    # Tạo mặt nạ nhị phân cho quả
    mask = np.zeros((H, W), dtype=np.uint8)
    cv2.drawContours(mask, [best_cnt], -1, 255, thickness=cv2.FILLED)

    # Cắt khung chuẩn cố định 1024x1024 px (Spatial Standardization)
    crop = crop_fixed_frame(img_bgr, best_cx, best_cy, fixed_size=fixed_size)

    return {
        "raw_rgb": cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB),
        "mask": mask,
        "crop_rgb": cv2.cvtColor(crop, cv2.COLOR_BGR2RGB),
        "centroid": (best_cx, best_cy),
    }


def create_paper_figure(
    samples_list,
    output_png="RP9_Research_Paper_Figure_300DPI.png",
    dpi=300,
    fixed_size=1024,
):
    """Tạo biểu đồ N x 3 theo định dạng bài báo khoa học."""
    processed = []
    for item in samples_list:
        p = resolve_path_smart(item["path"])
        img_bgr = safe_imread_unicode(p)
        if img_bgr is None:
            print(f"⚠️ Bỏ qua file: {p}")
            continue
        res = process_fruit_sample(img_bgr, fixed_size=fixed_size)
        if res is not None:
            res["title"] = item.get("title", p.name)
            processed.append(res)
            print(f"✔️ Đã xử lý thành công: {res['title']}")
        else:
            print(f"⚠️ Không nhận diện được quả trong: {p}")

    if not processed:
        print("❌ Không có mẫu nào xử lý thành công!")
        return None

    N = len(processed)
    fig, axes = plt.subplots(N, 3, figsize=(12, 3.8 * N), facecolor="white")
    if N == 1:
        axes = np.array([axes])

    for row_idx, res in enumerate(processed):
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

        # Cột 3: Vùng cắt độ phân giải cao chuẩn 1024x1024
        ax2 = axes[row_idx, 2]
        ax2.imshow(res["crop_rgb"])
        ax2.set_title("full-resolution crop region", fontsize=11, fontweight="normal", pad=8, color="#111111")
        ax2.axis("off")

    plt.subplots_adjust(wspace=0.03, hspace=0.14, left=0.02, right=0.98, top=0.96, bottom=0.02)

    out_p = Path(output_png)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_p, dpi=dpi, bbox_inches="tight", facecolor="white")
    pdf_p = out_p.with_suffix(".pdf")
    plt.savefig(pdf_p, bbox_inches="tight", facecolor="white")
    plt.close()

    print(f"\n🎉 ĐÃ TẠO VÀ LƯU ẢNH MINH HỌA THÀNH CÔNG:")
    print(f"   📸 File PNG (300 DPI): {out_p.resolve()}")
    print(f"   📄 File PDF (Vector):   {pdf_p.resolve()}")
    return out_p


if __name__ == "__main__":
    workspace_dir = Path(__file__).resolve().parent

    samples = [
        {
            "path": str(workspace_dir / "Ảnh Chanh Dây" / "0-10" / "IMG_3471.JPG"),
            "title": "sang_1 | <10% | IMG_1252.JPG",
        },
        {
            "path": str(workspace_dir / "Ảnh Chanh Dây" / "40-50" / "IMG_3002.JPG"),
            "title": "chieu_5 | 30-50% | IMG_1717.JPG",
        },
        {
            "path": str(workspace_dir / "Ảnh Chanh Dây" / "90-100" / "IMG_2768.JPG"),
            "title": "sang_3 | 90-100% | IMG_1500.JPG",
        },
    ]

    create_paper_figure(
        samples_list=samples,
        output_png=str(workspace_dir / "RP9_Research_Paper_Figure_300DPI.png"),
        dpi=300,
        fixed_size=1024,
    )
