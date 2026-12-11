import json
import sys

sys.stdout.reconfigure(encoding='utf-8')

with open(r'd:\NCKH\RP9_SOTA_V5_LDL_Supervised_Pipeline.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

print('Total cells:', len(nb['cells']))
for i, cell in enumerate(nb['cells']):
    ctype = cell.get('cell_type')
    source = cell.get('source', [])
    if isinstance(source, list):
        text = "".join(source)
    else:
        text = source
    first_lines = [l.strip() for l in text.split('\n') if l.strip()][:2]
    summary = " // ".join(first_lines)[:120]
    print(f"Cell {i:2d} ({ctype:4s}): {summary}")
