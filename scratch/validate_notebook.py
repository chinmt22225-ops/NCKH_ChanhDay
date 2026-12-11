import json, sys
sys.stdout.reconfigure(encoding='utf-8')
nb = json.load(open(r'd:\NCKH\RP9_EfficientNetV2S_Ripeness_Classification.ipynb', encoding='utf-8'))
cells = nb['cells']
print(f'Notebook nbformat: {nb["nbformat"]}')
print(f'Total cells: {len(cells)}')
print()
for i, c in enumerate(cells):
    src = c['source'] if isinstance(c['source'], str) else ''.join(c['source'])
    first_line = src.strip().splitlines()[0][:80] if src.strip() else '(empty)'
    print(f'  Cell {i}: [{c["cell_type"]:8}] {first_line}')
print()
print('JSON is valid! Notebook file OK.')
