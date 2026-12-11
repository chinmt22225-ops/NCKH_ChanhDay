import json
import sys

sys.stdout.reconfigure(encoding='utf-8')

with open(r'd:\NCKH\RP9_SOTA_V5_LDL_Supervised_Pipeline.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

for i in [28, 29, 30, 36, 37, 38, 39, 40, 41]:
    if i < len(nb['cells']):
        c = nb['cells'][i]
        src = "".join(c.get('source', []))
        print(f"=== CELL {i} ({c.get('cell_type')}) ===")
        print(src[:600])
        print("...\n")
