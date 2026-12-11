import os
import sys
from pathlib import Path
from PIL import Image
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Cấu hình UTF-8
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

base = Path("d:/NCKH/Ảnh Chanh Dây")
bins = ["0-10", "10-20", "20-30", "30-40", "40-50", "50-60", "60-70", "70-80", "80-90", "90-100"]

bin_titles = [
    "(a) Bậc 1 (0–10%)\nXanh lục hoàn toàn",
    "(b) Bậc 2 (10–20%)\nXanh lục nhạt",
    "(c) Bậc 3 (20–30%)\nChớm vệt tím mờ",
    "(d) Bậc 4 (30–40%)\nỬng tím một phần",
    "(e) Bậc 5 (40–50%)\nNửa xanh nửa tím",
    "(f) Bậc 6 (50–60%)\nSắc tím chiếm ưu thế",
    "(g) Bậc 7 (60–70%)\nTím phần lớn quả",
    "(h) Bậc 8 (70–80%)\nTím sẫm, ít xanh",
    "(i) Bậc 9: (80–90%)\nGần như tím toàn phần",
    "(j) Bậc 10 (90–100%)\nTím sẫm chín muồi"
]

fig, axes = plt.subplots(2, 5, figsize=(15, 6.8), facecolor="white")
axes = axes.flatten()

for idx, b in enumerate(bins):
    folder = base / b
    jpgs = sorted(folder.glob("*.JPG")) + sorted(folder.glob("*.jpg"))
    if jpgs:
        p = jpgs[0]
        # Đọc nhanh bằng PIL draft
        im = Image.open(p)
        im.draft("RGB", (750, 500))
        im.load()
        arr = np.array(im)
        
        # Tự động tìm bounding box quả chanh dây (loại bỏ nền đen và thẻ màu)
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        _, thresh = cv2.threshold(gray, 25, 255, cv2.THRESH_BINARY)
        # Bỏ góc dưới bên phải nơi có thẻ màu checker
        h_arr, w_arr = thresh.shape
        thresh[int(h_arr * 0.7):, int(w_arr * 0.7):] = 0
        
        cnts, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            # Lấy contour lớn nhất (chính là quả chanh dây)
            c = max(cnts, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(c)
            # Thêm padding 10%
            pad = int(max(w, h) * 0.12)
            cx, cy = x + w // 2, y + h // 2
            r = max(w, h) // 2 + pad
            
            x1 = max(0, cx - r)
            y1 = max(0, cy - r)
            x2 = min(w_arr, cx + r)
            y2 = min(h_arr, cy + r)
            
            crop_fruit = arr[y1:y2, x1:x2]
            crop_fruit = cv2.resize(crop_fruit, (400, 400), interpolation=cv2.INTER_LANCZOS4)
            axes[idx].imshow(crop_fruit)
        else:
            axes[idx].imshow(arr)
    else:
        axes[idx].text(0.5, 0.5, f"Bậc {idx+1}", ha="center", va="center")
        
    axes[idx].set_title(bin_titles[idx], fontsize=9.5, fontweight="bold", pad=6, color="#111111")
    axes[idx].axis("off")

plt.subplots_adjust(wspace=0.10, hspace=0.28, left=0.02, right=0.98, top=0.92, bottom=0.03)

out_file = "d:/NCKH/Hinh_1_Dai_Dien_10_Bac_Do_Chin.png"
plt.savefig(out_file, dpi=300, bbox_inches="tight", facecolor="white")
plt.close()
print("TIGHT_CROP_SUCCESS:", out_file)
