import json
import sys

sys.stdout.reconfigure(encoding='utf-8')

with open(r'd:\NCKH\RP9_SOTA_V5_LDL_Supervised_Pipeline.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

c = nb['cells'][49]
src = "".join(c.get('source', []))
print(f"=== FULL CELL 49 ===")
print(src[:2000])
print("\n... [middle truncated] ...\n")
print(src[-1500:])
