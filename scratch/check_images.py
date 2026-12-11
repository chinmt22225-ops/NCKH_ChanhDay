import cv2
import sys

sys.stdout.reconfigure(encoding='utf-8')

for name in ['sample_fruit_cr1.png', 'sample_fruit_volume.png', 'correlation_CR1.png']:
    p = f'scratch/{name}'
    img = cv2.imread(p)
    if img is not None:
        print(f"{name}: shape = {img.shape}")
    else:
        print(f"{name}: NOT FOUND")
