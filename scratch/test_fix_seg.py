import cv2
import numpy as np
from pathlib import Path

def test_fixed_segmentation_on_img_2772():
    p = Path('d:/NCKH/Ảnh Chanh Dây/90-100/IMG_2772.JPG')
    img = cv2.imdecode(np.frombuffer(p.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    H, W = img.shape[:2]
    
    # Tạo bản sao ảnh đã che góc dưới phải (nơi chứa thẻ đo) để tính Otsu
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Mask loại bỏ vùng thẻ đo góc dưới phải (x > 0.65 * W and y > 0.65 * H)
    card_mask = np.ones((H, W), dtype=np.uint8) * 255
    card_mask[int(0.65 * H):, int(0.65 * W):] = 0
    
    # Lấy các pixel không thuộc vùng thẻ đo để tính Otsu
    valid_pixels = gray[card_mask == 255]
    otsu_val, _ = cv2.threshold(valid_pixels, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Ngưỡng sàn dựa trên buồng chụp đen
    thresh_val = max(25, min(int(otsu_val * 0.75), 45))
    print(f"Otsu on valid region: {otsu_val} -> Applied threshold: {thresh_val}")
    
    _, binary = cv2.threshold(gray, thresh_val, 255, cv2.THRESH_BINARY)
    # Triệt tiêu vùng thẻ đo trên binary mask
    binary[card_mask == 0] = 0
    
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_open, iterations=2)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_close, iterations=2)
    
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    print(f"Found contours: {len(contours)}")
    
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > 10000:
            M = cv2.moments(cnt)
            cx = M["m10"] / M["m00"]
            cy = M["m01"] / M["m00"]
            print(f"  Contour area: {area}, Centroid: ({cx:.1f}, {cy:.1f})")

if __name__ == "__main__":
    test_fixed_segmentation_on_img_2772()
