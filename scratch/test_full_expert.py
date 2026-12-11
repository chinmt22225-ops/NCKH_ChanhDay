import sys
import os
import cv2
import math
import numpy as np
import pandas as pd
from pathlib import Path
from test_4_pigments import segment_fruit_robust, extract_4_pigment_components
from test_matching import classify_4_pigments_fuzzy, EXPERT_REFERENCE_PROFILE

def test_full_expert_standard():
    base = Path('d:/NCKH/Ảnh Chanh Dây')
    folders = ['0-10', '10-20', '20-30', '30-40', '40-50', '50-60', '60-70', '70-80', '80-90', '90-100']
    
    results = []
    for f_idx, f_name in enumerate(folders, 1):
        f_p = base / f_name
        if not f_p.exists(): continue
        jpgs = list(f_p.glob('*.JPG')) + list(f_p.glob('*.jpg'))
        
        correct = 0
        total = 0
        pred_bins = []
        r_scores = []
        
        for p in jpgs[:20]: # test 20 images each
            img = cv2.imdecode(np.frombuffer(p.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
            if img is None: continue
            f_mask, info = segment_fruit_robust(img)
            if f_mask is None: continue
            
            r_c, g_p, y_p, red_p, pur_p, _ = extract_4_pigment_components(img, f_mask)
            r_cont, pred_bin = classify_4_pigments_fuzzy(g_p, y_p, red_p, pur_p)
            
            total += 1
            if pred_bin == f_idx:
                correct += 1
            pred_bins.append(pred_bin)
            r_scores.append(r_cont)
            
        acc = (correct / total * 100.0) if total > 0 else 0
        results.append({
            "True_Folder": f_name,
            "Target_Bin": f_idx,
            "Mean_Pred_Bin": round(np.mean(pred_bins), 2),
            "Mean_R_%": round(np.mean(r_scores), 2),
            "Exact_Match_%": f"{acc:.1f}%",
            "Within_±1_Bin_%": f"{(sum(abs(b - f_idx) <= 1 for b in pred_bins) / total * 100.0):.1f}%"
        })
        
    df = pd.DataFrame(results)
    print("\n================ KẾT QUẢ ĐỐI SOÁT PHÂN LỚP 10 NGƯỠNG CHUẨN BẢNG CHUYÊN GIA ================")
    print(df.to_string(index=False))

if __name__ == "__main__":
    test_full_expert_standard()
