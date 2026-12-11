import json, sys
sys.stdout.reconfigure(encoding='utf-8')
with open(r'd:\NCKH\RP9_SOTA_V4_Supervised_Pipeline.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)
print('Total cells:', len(nb['cells']))
print('nbformat:', nb.get('nbformat'))
for i, c in enumerate(nb['cells'][-3:]):
    idx = len(nb['cells'])-3+i
    src_list = c['source'] if isinstance(c['source'], list) else [c['source']]
    first = (src_list[0] if src_list else '')[:80]
    ctype = c['cell_type']
    print('Cell[' + str(idx) + ']: type=' + ctype + ' -> ' + repr(first))
