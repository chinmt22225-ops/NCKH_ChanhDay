import json
import subprocess
import sys

with open("RP9_SOTA_V5_LDL_Supervised_Pipeline.ipynb", "r", encoding="utf-8") as f:
    nb = json.load(f)

cell_src = "".join(nb["cells"][49]["source"])

with open("scratch/run_cell49_test.py", "w", encoding="utf-8") as f:
    f.write(cell_src)

print("Saved scratch/run_cell49_test.py. Ready to test.")
