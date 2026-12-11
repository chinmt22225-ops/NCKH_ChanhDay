import sys
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')

df = pd.read_csv(r'd:\NCKH\scratch\morphology_calibrated_106_fruits.csv')

# 10 classes order
order_10 = ['0-10', '10-20', '20-30', '30-40', '40-50', '50-60', '60-70', '70-80', '80-90', '90-100']
df['group'] = pd.Categorical(df['group'], categories=order_10, ordered=True)

tbl_10 = df.groupby('group', observed=False).agg(
    rep=('fruit_id', 'count'),
    CR_average=('CR_pred', 'mean'),
    H_average=('Height_pred', 'mean'),
    V_average=('Volume_pred', 'mean')
).reset_index()

print('=== BẢNG THỐNG KÊ 10 LỚP ĐỘ CHÍN (TĂNG DẦN) ===')
print(tbl_10.round(2).to_string(index=False))

# 5 classes mapping
def map_5(g):
    if g in ['0-10', '10-20']: return '0-20% (Xanh)'
    if g in ['20-30', '30-40']: return '20-40% (Ửng tím)'
    if g in ['40-50', '50-60']: return '40-60% (Nửa chín)'
    if g in ['60-70', '70-80']: return '60-80% (Chín tới)'
    if g in ['80-90', '90-100']: return '80-100% (Chín muồi)'
    return 'Other'

order_5 = ['0-20% (Xanh)', '20-40% (Ửng tím)', '40-60% (Nửa chín)', '60-80% (Chín tới)', '80-100% (Chín muồi)']
df['group_5'] = pd.Categorical(df['group'].map(map_5), categories=order_5, ordered=True)

tbl_5 = df.groupby('group_5', observed=False).agg(
    rep=('fruit_id', 'count'),
    CR_average=('CR_pred', 'mean'),
    H_average=('Height_pred', 'mean'),
    V_average=('Volume_pred', 'mean')
).reset_index()

print('\n=== BẢNG THỐNG KÊ 5 LỚP ĐỘ CHÍN (TĂNG DẦN) ===')
print(tbl_5.round(2).to_string(index=False))

# Save both tables to csv
tbl_10.to_csv(r'd:\NCKH\scratch\ripeness_morphology_summary_10class.csv', index=False, encoding='utf-8-sig')
tbl_5.to_csv(r'd:\NCKH\scratch\ripeness_morphology_summary_5class.csv', index=False, encoding='utf-8-sig')
print('\n✓ Đã lưu bảng thống kê 10 lớp và 5 lớp!')
