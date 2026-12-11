import json
import sys

sys.stdout.reconfigure(encoding='utf-8')

with open(r'd:\NCKH\RP9_SOTA_V5_LDL_Supervised_Pipeline.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

for i, cell in enumerate(nb['cells']):
    outs = cell.get('outputs', [])
    if outs:
        print(f"Cell {i} has {len(outs)} outputs:")
        for o in outs:
            if 'text' in o:
                text = "".join(o['text'])
                for line in text.split('\n')[:5]:
                    if line.strip():
                        print(f"   [text] {line[:100]}")
            if 'data' in o:
                print(f"   [data keys] {list(o['data'].keys())}")
