import json
import sys

sys.stdout.reconfigure(encoding='utf-8')

with open('RP9_SOTA_V5_LDL_Supervised_Pipeline.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

for idx in [4, 5, 37, 38, 44, 45, 46, 47]:
    if idx < len(nb['cells']):
        c = nb['cells'][idx]
        print(f"=== CELL {idx} ({c['cell_type']}) ===")
        src = "".join(c['source'])
        print(src[:400])
        print("...\n")
