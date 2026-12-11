import json
import sys

sys.stdout.reconfigure(encoding='utf-8')

with open('RP9_SOTA_V5_LDL_Supervised_Pipeline.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

for i, c in enumerate(nb['cells']):
    lines = c['source']
    total_chars = sum(len(l) for l in lines)
    first_line = lines[0].strip() if lines else 'EMPTY'
    print(f"Cell {i:2d} | Type: {c['cell_type']:8s} | Lines: {len(lines):4d} | Chars: {total_chars:6d} | {first_line[:60]}")
