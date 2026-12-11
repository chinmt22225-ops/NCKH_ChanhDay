import re, unicodedata, sys
from pathlib import Path
from collections import defaultdict
sys.stdout.reconfigure(encoding='utf-8')

def normalize_text(text):
    text = unicodedata.normalize('NFKD', text)
    text = ''.join(c for c in text if not unicodedata.combining(c))
    return text.lower().strip()

# Test sample paths that might appear
sample_paths = [
    r"/content/drive/MyDrive/Dataset_RP9_Preprocessing/Đo lần 1/70-80/IMG_1498.JPG",
    r"/content/drive/MyDrive/Dataset_RP9_Preprocessing/Đo lần 2/Đo lần 2/80-90/IMG_2000.JPG",
    r"/content/drive/MyDrive/Dataset_RP9_Preprocessing/70-80/IMG_1234.JPG",
    r"/content/drive/MyDrive/Dataset_RP9_Preprocessing/80-90/IMG_5678.JPG",
    r"/content/drive/MyDrive/Dataset_RP9_Preprocessing/90-100/IMG_9999.JPG",
    r"/content/drive/MyDrive/Dataset_RP9_Preprocessing/08_70-80/IMG_1111.JPG",
    r"/content/drive/MyDrive/Dataset_RP9_Preprocessing/0-10/IMG_0001.JPG",
    r"/content/drive/MyDrive/Dataset_RP9_Preprocessing/Lan_1/Bin_70_80/IMG_2222.JPG",
    r"/content/drive/MyDrive/Dataset_RP9_Preprocessing/Measure_RP9_Delivery_Cropped/Đo lần 3/90-100/IMG_3333.JPG",
]

def smart_parse_path(p_str):
    p = Path(p_str)
    norm_str = normalize_text(str(p)).replace('\\', '/')
    
    # 1. Round detection
    round_idx = None
    if re.search(r'(do\s*lan\s*1|lan\s*1|round\s*1|day\s*1|dot\s*1|lan_1|do_lan_1|_l1|_r1)', norm_str):
        round_idx = 0
    elif re.search(r'(do\s*lan\s*2|lan\s*2|round\s*2|day\s*2|dot\s*2|lan_2|do_lan_2|_l2|_r2)', norm_str):
        round_idx = 1
    elif re.search(r'(do\s*lan\s*3|lan\s*3|round\s*3|day\s*3|dot\s*3|lan_3|do_lan_3|_l3|_r3)', norm_str):
        round_idx = 2
    elif re.search(r'(do\s*lan\s*4|lan\s*4|round\s*4|day\s*4|dot\s*4|lan_4|do_lan_4|_l4|_r4)', norm_str):
        round_idx = 3
    else:
        round_idx = 0 # Default fallback

    # 2. Bin detection (Focusing on 70-80, 80-90, 90-100)
    bin_idx = None
    if re.search(r'(70\s*[-_to\s]\s*80|muc\s*8|bin\s*8|08_)', norm_str):
        bin_idx = 0
    elif re.search(r'(80\s*[-_to\s]\s*90|muc\s*9|bin\s*9|09_)', norm_str):
        bin_idx = 1
    elif re.search(r'(90\s*[-_to\s]\s*100|muc\s*10|bin\s*10|10_)', norm_str):
        bin_idx = 2

    return round_idx, bin_idx

for sp in sample_paths:
    r, b = smart_parse_path(sp)
    print(f"{sp} -> Round={r}, Bin={b}")
