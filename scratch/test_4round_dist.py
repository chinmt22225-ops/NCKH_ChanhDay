"""
Test merge logic for 4 measurement rounds.
"""
import sys
sys.stdout.reconfigure(encoding='utf-8')

counts = {
    'Đo lần 1': {'70-80': 16, '80-90': 72, '90-100': 33},
    'Đo lần 2': {'70-80': 12, '80-90': 65, '90-100': 60},
    'Đo lần 3': {'70-80': 12, '80-90': 65, '90-100': 61},
    'Đo lần 4': {'70-80': 6,  '80-90': 44, '90-100': 55},
}

ROUNDS = ['Đo lần 1', 'Đo lần 2', 'Đo lần 3', 'Đo lần 4']
BIN_NAMES = ['70-80', '80-90', '90-100']

print('='*70)
print('       BÁO CÁO PHÂN PHỐI DATASET HOÀN CHỈNH (4 LẦN ĐO)')
print('='*70)
print(f'{"Ngưỡng Độ Chín":<18}', end='')
for rn in ROUNDS:
    print(f'  {rn:>10}', end='')
print(f'  {"TỔNG CỘNG":>10}')
print('-'*70)

for bn in BIN_NAMES:
    print(f'{bn + " %":<18}', end='')
    row_tot = sum(counts[rn][bn] for rn in ROUNDS)
    for rn in ROUNDS:
        print(f'  {counts[rn][bn]:>10}', end='')
    print(f'  {row_tot:>10}')
print('-'*70)
print(f'{"TỔNG LẦN ĐO":<18}', end='')
grand_total = 0
for rn in ROUNDS:
    col_tot = sum(counts[rn].values())
    print(f'  {col_tot:>10}', end='')
    grand_total += col_tot
print(f'  {grand_total:>10}')
print('='*70)
print(f'🎯 Tổng số ảnh thu thập được: {grand_total} ảnh')
