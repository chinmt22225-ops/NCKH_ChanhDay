import sys, os
sys.stdout.reconfigure(encoding='utf-8')

for root, dirs, files in os.walk("d:\\NCKH"):
    if any(k in root for k in ['.git', 'Chanh_Day', 'Ảnh', '__pycache__']):
        continue
    for f in files:
        if f.endswith('.py') or f.endswith('.ipynb'):
            p = os.path.join(root, f)
            try:
                with open(p, 'r', encoding='utf-8', errors='ignore') as fp:
                    c = fp.read()
                    if 'Bang_1_Ground_Truth_106_qua.xlsx' in c or 'Bang_2_Predict' in c:
                        print(f"Match in: {p}")
            except Exception:
                pass
