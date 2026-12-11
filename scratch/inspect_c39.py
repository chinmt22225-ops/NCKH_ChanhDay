import json
import sys

sys.stdout.reconfigure(encoding='utf-8')

with open('RP9_SOTA_V5_LDL_Supervised_Pipeline.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

lines = nb['cells'][39]['source']
print("Cell 39 total lines:", len(lines))
print("First 60 lines of Cell 39:")
print("".join(lines[:60]))
