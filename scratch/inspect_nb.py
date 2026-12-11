import json
import sys

sys.stdout.reconfigure(encoding='utf-8')

with open('RP9_SOTA_V5_LDL_Supervised_Pipeline.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

print(f"Total cells: {len(nb['cells'])}")
for i, c in enumerate(nb['cells']):
    ctype = c['cell_type']
    first_line = c['source'][0].strip() if c['source'] else 'EMPTY'
    if ctype == 'markdown':
        print(f"Cell {i:2d} [MD]  : {first_line[:80]}")
    else:
        print(f"Cell {i:2d} [CODE]: {first_line[:80]}")
