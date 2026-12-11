import json, sys
sys.stdout.reconfigure(encoding='utf-8')

for name in ['RP9_Crop_Pipeline_1.ipynb', 'RP9_Crop_Pipeline_2.ipynb', 'RP9_Crop_Pipeline_3.ipynb']:
    nb = json.load(open(f'd:/NCKH/{name}', encoding='utf-8'))
    print('='*70)
    print(f'NOTEBOOK: {name}')
    print('='*70)
    # Cell 2 (config)
    cfg_src = ''.join(nb['cells'][4]['source'])
    print('--- CONFIG (Cell 2/4) ---')
    for line in cfg_src.splitlines()[:15]:
        if any(k in line for k in ['SOURCE', 'OUTPUT', 'FIXED', 'RESIZE', 'PADDING', 'QUICK_TEST', 'USE_ZIP', 'MODE', 'VERSION']):
            print(' ', line)
    
    # Cell 3 (core function)
    core_src = ''.join(nb['cells'][6]['source'])
    print('--- CORE FUNCTION HIGHLIGHTS ---')
    for line in core_src.splitlines():
        if any(k in line for k in ['def detect_fruit', 'def crop_fixed', 'ThreadPoolExecutor', 'v1.', 'v1.4', 'morphologyEx', 'findContours', 'adaptiveThreshold', 'Otsu', 'CLAHE', 'HSV', 'Lab']):
            print(' ', line[:100])
    print()
