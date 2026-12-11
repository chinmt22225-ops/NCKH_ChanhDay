import cv2
import sys
import numpy as np

sys.stdout.reconfigure(encoding='utf-8')

# Let's inspect OCR or visual features if possible, or crop sections of sample_fruit_cr1.png
img = cv2.imread('scratch/sample_fruit_cr1.png')
print(f"sample_fruit_cr1.png shape: {img.shape}")

# Look at top area where text is located
cv2.imwrite('scratch/sample_cr1_top.png', img[:200, :])
cv2.imwrite('scratch/sample_vol_top.png', cv2.imread('scratch/sample_fruit_volume.png')[:200, :])
print("Saved top slices for inspection")
