import json, re, sys
sys.stdout.reconfigure(encoding='utf-8')

nb_path = r'd:\NCKH\RP9_SOTA_V4_Supervised_Pipeline.ipynb'
nb = json.load(open(nb_path, encoding='utf-8'))
print(f'Auditing Notebook: {nb_path}')
print(f'Total cells: {len(nb["cells"])}')

imports_list = []
file_references = []

for i, cell in enumerate(nb['cells']):
    src = ''.join(cell.get('source', []))
    lines = src.splitlines()
    for line in lines:
        l = line.strip()
        if l.startswith('import ') or l.startswith('from '):
            imports_list.append((i, l))
        if re.search(r'\.(py|json|csv|pth|txt|png|xlsx)', l) and not l.startswith('#'):
            file_references.append((i, l))

print('\n=== ALL IMPORTS FOUND IN NOTEBOOK ===')
for cell_idx, imp in imports_list:
    print(f'  [Cell {cell_idx:02d}]: {imp}')

print('\n=== ALL FILE REFERENCES FOUND IN NOTEBOOK ===')
for cell_idx, ref in file_references:
    print(f'  [Cell {cell_idx:02d}]: {ref}')
