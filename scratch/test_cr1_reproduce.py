import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
import sys

sys.stdout.reconfigure(encoding='utf-8')

img_path = Path('Chanh_Day_Standard_Cropped_1024/10-20/188.03.3307.JPG')
bgr = cv2.imread(str(img_path))
rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

# Segment contour
gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
blurred = cv2.GaussianBlur(gray, (15, 15), 0)
otsu, _ = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
_, bin_ = cv2.threshold(blurred, max(25, int(otsu * 0.75)), 255, cv2.THRESH_BINARY)
k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
bin_ = cv2.morphologyEx(bin_, cv2.MORPH_CLOSE, k, iterations=3)
bin_ = cv2.morphologyEx(bin_, cv2.MORPH_OPEN, k, iterations=1)

cnts, _ = cv2.findContours(bin_, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
cnt = max(cnts, key=cv2.contourArea)

# Get bounding box and moments
x, y, w, h = cv2.boundingRect(cnt)
M = cv2.moments(cnt)
cy = int(M['m01'] / M['m00']) if M['m00'] > 0 else y + h // 2
cx = int(M['m10'] / M['m00']) if M['m00'] > 0 else x + w // 2

# Caliper line across equator at cy: find intersections with contour or bounding box
# Intersections of horizontal line at y=cy with contour
pts = cnt.reshape(-1, 2)
# Or caliper across bbox width
x_min = x
x_max = x + w

# Plot test
fig, ax = plt.subplots(figsize=(6, 6.8), dpi=120)
fig.patch.set_facecolor('white')
ax.imshow(rgb)

# Draw contour
cnt_pts = np.vstack([cnt.reshape(-1, 2), cnt.reshape(-1, 2)[0]])
ax.plot(cnt_pts[:, 0], cnt_pts[:, 1], color='#28a745', lw=1.5)

# Caliper line
ax.plot([x_min, x_max], [cy, cy], color='#ff7f0e', lw=2.0)
ax.plot([x_min, x_max], [cy, cy], 'o', color='#d32f2f', markersize=5)

title_text = (
    "CR1 (Chiều rộng 1) | Quả #188 (10-20)\n"
    "Thực tế: 54.97 mm | Pixel TB: 715.3 px\n"
    "Ước tính: 61.59 mm | Sai số: 6.62 mm"
)
ax.set_title(title_text, fontsize=11, fontweight='bold', color='#c0392b', pad=10)
ax.axis('off')

plt.tight_layout()
test_out = Path('scratch/test_cr1_reproduce.png')
plt.savefig(test_out, dpi=120, bbox_inches='tight', facecolor='white')
plt.close()

print(f"Generated test reproduction: {test_out}, shape = {cv2.imread(str(test_out)).shape}")
