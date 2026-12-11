import sys
from pathlib import Path
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding='utf-8')

for fid, grp in [('121', '90-100'), ('213', '0-10')]:
    files = sorted(list(Path(f"Chanh_Day_Standard_Cropped_1024/{grp}").glob(f"{fid}.*.JPG")))
    print(f"Fruit {fid}: {[f.name for f in files]}")
    if len(files) == 6:
        fig, axes = plt.subplots(1, 6, figsize=(18, 3.5), dpi=150)
        for i, (ax, f) in enumerate(zip(axes, files)):
            raw = f.read_bytes()
            bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            ax.imshow(rgb)
            ax.set_title(f.name, fontsize=8)
            ax.axis('off')
        plt.tight_layout()
        plt.savefig(f"scratch/fruit_{fid}_6shots.png", bbox_inches='tight')
        plt.close()
        print(f"Saved scratch/fruit_{fid}_6shots.png")
