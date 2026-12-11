import sys, os, pandas as pd
sys.stdout.reconfigure(encoding='utf-8')

# Let's check cell outputs in RP9_SOTA_V5_LDL_Supervised_Pipeline_Updated.ipynb!
import json
with open(r'd:\NCKH\RP9_SOTA_V5_LDL_Supervised_Pipeline_Updated.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

for i, cell in enumerate(nb['cells']):
    outs = cell.get('outputs', [])
    for out in outs:
        txt = str(out.get('text', '')) + str(out.get('data', ''))
        if '108.67' in txt or '56.8' in txt or '109.77' in txt or '65.86' in txt:
            print(f"Cell {i} output matches!")
            print(txt[:400])
