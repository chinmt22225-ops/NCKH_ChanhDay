import sys
import os
import cv2
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.insert(0, 'd:/NCKH')
from rp9_color_classifier import RP9RipenessClassifier, EXPERT_STANDARDS

def verify_rp9_classifier_v4():
    base = Path('d:/NCKH/Ảnh Chanh Dây')
    folders = ['0-10', '10-20', '20-30', '30-40', '40-50', '50-60', '60-70', '70-80', '80-90', '90-100']
    
    classifier = RP9RipenessClassifier(base, 'd:/NCKH/scratch/verify_out')
    
    results = []
    for target_bin, f_name in enumerate(folders, 1):
        f_p = base / f_name
        if not f_p.exists(): continue
        jpgs = list(f_p.glob('*.JPG')) + list(f_p.glob('*.jpg'))
        
        pred_bins, r_scores, g_pcts, y_pcts, red_pcts, p_pcts = [], [], [], [], [], []
        
        for p in jpgs[:20]:
            img = cv2.imdecode(np.frombuffer(p.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
            if img is None: continue
            f_mask, info = classifier.segment_fruit(img)
            if f_mask is None: continue
            
            metrics = classifier.analyze_ripeness(img, f_mask)
            pred_bins.append(metrics["bin_idx"])
            r_scores.append(metrics["ripeness_percent"])
            g_pcts.append(metrics["green_percent"])
            y_pcts.append(metrics["yellow_percent"])
            red_pcts.append(metrics["red_percent"])
            p_pcts.append(metrics["purple_percent"])
            
        tot = len(pred_bins)
        if tot > 0:
            exact = sum(b == target_bin for b in pred_bins) / tot * 100.0
            within1 = sum(abs(b - target_bin) <= 1 for b in pred_bins) / tot * 100.0
            results.append({
                "Folder": f_name,
                "Target": target_bin,
                "Mean_Bin": round(np.mean(pred_bins), 2),
                "Mean_R_%": round(np.mean(r_scores), 2),
                "Mean_Green_%": round(np.mean(g_pcts), 1),
                "Mean_Yellow_%": round(np.mean(y_pcts), 1),
                "Mean_Red_%": round(np.mean(red_pcts), 1),
                "Mean_Purple_%": round(np.mean(p_pcts), 1),
                "Exact_%": f"{exact:.1f}%",
                "Within_±1_%": f"{within1:.1f}%"
            })
            
    df = pd.DataFrame(results)
    print("\n================ ĐỐI SOÁT CUỐI CÙNG: RP9RipenessClassifier V4.0 ================")
    print(df.to_string(index=False))

if __name__ == "__main__":
    verify_rp9_classifier_v4()
