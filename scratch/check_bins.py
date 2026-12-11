import sys, io, urllib.request, pandas as pd
from pathlib import Path

nckh = Path('d:/NCKH')
img_folder = None
for item in nckh.iterdir():
    if item.is_dir():
        try:
            subs = [s.name for s in item.iterdir() if s.is_dir()]
            if '0-10' in subs and '90-100' in subs:
                img_folder = item
                break
        except:
            pass

BINS = ['0-10','10-20','20-30','30-40','40-50','50-60','60-70','70-80','80-90','90-100']
bin_files = {}
for b in BINS:
    bdir = img_folder / b
    if bdir.exists():
        bin_files[b] = sorted(bdir.glob('*.JPG'))
    else:
        bin_files[b] = []

url = 'https://docs.google.com/spreadsheets/d/1ZgTyelPJJeRLzgGAPE3vMM_ZYeC73N2KI0QIqt2qGiw/export?format=csv'
df = pd.read_csv(io.StringIO(urllib.request.urlopen(url).read().decode('utf-8')))
df.columns = ['stt_thuc_te','fruit_id','ripeness_bin','cr1_mm','cr2_mm','height_mm','volume_ml','unit']
df = df.dropna(subset=['fruit_id','cr1_mm'])
df['fruit_id'] = df['fruit_id'].astype(int)

print('BIN, GT_COUNT, JPG_COUNT, DIV6, REMAINDER, STATUS')
for b in BINS:
    gt = len(df[df['ripeness_bin']==b])
    imgs = len(bin_files.get(b,[]))
    d, r = divmod(imgs, 6)
    st = 'OK' if d == gt else 'MISMATCH'
    print(f'{b}, {gt}, {imgs}, {d}, {r}, {st}')

print(f'TOTAL_GT: {len(df)}')
print(f'IMG_FOLDER: {img_folder}')
print()
# Show first 6 files in each bin (to verify sort order)
print('--- First 6 files per bin ---')
for b in BINS:
    files = bin_files.get(b, [])[:6]
    print(f'{b}: {[f.name for f in files]}')
