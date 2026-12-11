import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from pathlib import Path
import sys

import sys
sys.path.append('.')
sys.stdout.reconfigure(encoding='utf-8')

# Import architecture from rp9_sota_v5_ldl_supervised_pipeline
from rp9_sota_v5_ldl_supervised_pipeline import RP9_LDL_DualStreamModel

ckpt_10 = Path("models_pretrained/best_model_dualstream_ldl_10class.pth")
ckpt_5 = Path("models_pretrained/best_model_dualstream_ldl_5class.pth")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def test_ckpt(ckpt_path, num_classes=10):
    st = torch.load(ckpt_path, map_location=device)
    m_state = st["model_state"] if "model_state" in st else (st["model_state_dict"] if "model_state_dict" in st else st)
    model = RP9_LDL_DualStreamModel(num_classes=num_classes, hist_dim=70, pretrained=False).to(device)
    model.load_state_dict(m_state)
    model.eval()
    
    # Purple test vector
    dummy_hist = torch.zeros((1, 70), device=device, dtype=torch.float32)
    dummy_hist[0, 64] = 28.0 / 50.0
    dummy_img = torch.zeros((1, 3, 384, 384), device=device, dtype=torch.float32)
    with torch.no_grad():
        out = model(dummy_img, dummy_hist)
        probs = F.softmax(out, dim=-1).cpu().numpy()[0]
        centers = model.centers.cpu().numpy()
        pred_r = float(np.sum(probs * centers))
    print(f"Num classes: {num_classes}")
    print(f"  Probs: {np.round(probs, 3)}")
    print(f"  Pred r: {pred_r:.2f}%")

print("Testing 10-class model:")
test_ckpt(ckpt_10, 10)

print("\nTesting 5-class model:")
test_ckpt(ckpt_5, 5)
