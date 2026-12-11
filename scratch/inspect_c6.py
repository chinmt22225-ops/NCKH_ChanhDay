import json
import sys

sys.stdout.reconfigure(encoding='utf-8')

with open('RP9_SOTA_V5_LDL_Supervised_Pipeline.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

lines = nb['cells'][6]['source']
print("".join(lines))
