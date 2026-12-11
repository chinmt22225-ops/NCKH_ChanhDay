import sys
import os
import cv2
import numpy as np
import pandas as pd
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, 'd:/NCKH')
from rp9_color_classifier import RP9RipenessClassifier

if sys.platform.startswith("win"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

def evaluate_old_classifier_on_ground_truth_folders():
    base = Path('d:/NCKH/Ảnh Chanh Dây')
    folders = ['0-10', '10-20', '20-30', '30-40', '40-50', '50-60', '60-70', '70-80', '80-90', '90-100']
    
    classifier = RP9RipenessClassifier(source_dir=base, output_dir='d:/NCKH/scratch/eval')
    
    results = []
    for f_name in folders:
        folder_p = base / f_name
        if not folder_p.exists():
            continue
        jpgs = list(folder_p.glob('*.JPG')) + list(folder_p.glob('*.jpg'))
        print(f"\nEvaluating folder '{f_name}' (Total: {len(jpgs)} imgs)...")
        for p in jpgs[:5]: # test first 5 in each folder
            img_bgr = cv2.imdecode(np.frombuffer(p.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
            if img_bgr is None:
                continue
            fruit_mask, info = classifier.segment_fruit(img_bgr)
            if fruit_mask is None:
                print(f"  [FAIL] {p.name}: Fruit segmentation failed!")
                continue
            metrics = classifier.analyze_ripeness(img_bgr, fruit_mask)
            results.append({
                "true_folder": f_name,
                "file": p.name,
                "assigned_bin": metrics["bin_code"],
                "ripeness_pct": metrics["ripeness_percent"],
                "purple_pct": metrics["purple_red_percent"],
                "yellow_pct": metrics["yellow_percent"],
                "green_pct": metrics["green_percent"],
                "glare_pct": metrics["glare_percent"],
                "mean_a": metrics["mean_a_star"],
                "mean_b": metrics["mean_b_star"],
                "mean_h": metrics["mean_hue"],
                "fruit_area": info["fruit_area_px"],
            })
            print(f"  {p.name}: True='{f_name}' -> Pred='{metrics['bin_code']}' (R={metrics['ripeness_percent']}%, P={metrics['purple_red_percent']}%, Y={metrics['yellow_percent']}%, G={metrics['green_percent']}%, a*={metrics['mean_a_star']}, b*={metrics['mean_b_star']}, H={metrics['mean_hue']})")

    df = pd.DataFrame(results)
    df.to_csv('d:/NCKH/scratch/eval_results.csv', index=False, encoding='utf-8-sig')

if __name__ == "__main__":
    evaluate_old_classifier_on_ground_truth_folders()
