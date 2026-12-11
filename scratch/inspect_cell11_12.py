import json
import sys

sys.stdout.reconfigure(encoding='utf-8')

with open(r'd:\NCKH\RP9_SOTA_V5_LDL_Supervised_Pipeline.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

for i in [10, 11, 12]:
    c = nb['cells'][i]
    src = "".join(c.get('source', []))
    print(f"=== FULL CELL {i} ===")
    print(src)
