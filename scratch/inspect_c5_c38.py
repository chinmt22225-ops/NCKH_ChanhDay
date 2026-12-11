import json
import sys

sys.stdout.reconfigure(encoding='utf-8')

with open('RP9_SOTA_V5_LDL_Supervised_Pipeline.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

print("--- CELL 5 ---")
print("".join(nb['cells'][5]['source']))

print("--- CELL 38 (lines 1-80) ---")
lines = nb['cells'][38]['source']
print("".join(lines[:80]))
