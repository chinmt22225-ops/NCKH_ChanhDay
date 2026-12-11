import json, sys
sys.stdout.reconfigure(encoding='utf-8')

for name in ['RP9_Crop_Pipeline.ipynb', 'RP9_Crop_Pipeline_1.ipynb', 'RP9_Crop_Pipeline_2.ipynb', 'RP9_Crop_Pipeline_3.ipynb']:
    path = f'd:/NCKH/{name}'
    try:
        nb = json.load(open(path, encoding='utf-8'))
        cells = nb.get('cells', [])
        print('='*70)
        print(f'FILE: {name} (Total cells: {len(cells)})')
        print('='*70)
        for i, c in enumerate(cells):
            src = ''.join(c.get('source', []))
            lines = [l.strip() for l in src.splitlines() if l.strip()]
            first_few = ' | '.join(lines[:3])[:100]
            ctype = c.get('cell_type')
            if ctype == 'markdown' or any(k in src for k in ['SOURCE', 'OUTPUT', 'def ', 'class ', 'RP9', 'threshold', 'crop', 'rembg', 'YOLO', 'SAM', 'contour']):
                print(f'  Cell {i:02d} [{ctype:8}]: {first_few}')
        print()
    except Exception as e:
        print(f'Error reading {name}: {e}')
