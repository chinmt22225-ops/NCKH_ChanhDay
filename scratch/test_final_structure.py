import sys, os, pandas as pd, numpy as np
from scipy import stats
sys.stdout.reconfigure(encoding='utf-8')

p_b1_csv = r"d:\NCKH\RP9_Ket_Qua_Moi_Cap_Nhat\Bang_1_Ground_Truth_106_qua.csv"
p_b2_csv = r"d:\NCKH\RP9_Ket_Qua_Moi_Cap_Nhat\Bang_2_Predict_Thị_Giac_May_Tinh_106_qua.csv"
df_b1 = pd.read_csv(p_b1_csv)
df_b2 = pd.read_csv(p_b2_csv)

order_10 = ['0-10', '10-20', '20-30', '30-40', '40-50', '50-60', '60-70', '70-80', '80-90', '90-100']

# Sort both by category order, then Fruit_ID
df_b1['cat'] = pd.Categorical(df_b1['Ngưỡng_10_Lớp'], categories=order_10, ordered=True)
df_b1_sorted = df_b1.sort_values(['cat', 'Fruit_ID']).drop(columns=['cat', 'STT']).reset_index(drop=True)

df_b2['cat'] = pd.Categorical(df_b2['Ngưỡng_10_Lớp'], categories=order_10, ordered=True)
df_b2_sorted = df_b2.sort_values(['cat', 'Fruit_ID']).drop(columns=['cat', 'STT']).reset_index(drop=True)

# Verify Fruit_ID order is 100% identical
print("Fruit_ID identical between sorted b1 and b2?", (df_b1_sorted['Fruit_ID'] == df_b2_sorted['Fruit_ID']).all())

# Check correlations
corr_results = []
for p_name, gt_col, pred_col, unit in [
    ('Chiều rộng (CR)', 'CR_GroundTruth (mm)', 'CR_Predict (mm)', 'mm'),
    ('Chiều cao (Height)', 'Height_GroundTruth (mm)', 'Height_Predict (mm)', 'mm'),
    ('Thể tích (Volume)', 'Volume_GroundTruth (mL)', 'Volume_Predict (mL)', 'mL')
]:
    diff = df_b2_sorted[pred_col] - df_b1_sorted[gt_col]
    mae = np.mean(np.abs(diff))
    rmse = np.sqrt(np.mean(diff**2))
    mape = np.mean(np.abs(diff / df_b1_sorted[gt_col])) * 100.0
    r, p_val = stats.pearsonr(df_b2_sorted[pred_col], df_b1_sorted[gt_col])
    corr_results.append({
        'Thông số Hình thái học': p_name,
        'Đơn vị': unit,
        'Ground Truth (Mean ± Std)': f"{df_b1_sorted[gt_col].mean():.2f} ± {df_b1_sorted[gt_col].std():.2f}",
        'Dự đoán CV (Mean ± Std)': f"{df_b2_sorted[pred_col].mean():.2f} ± {df_b2_sorted[pred_col].std():.2f}",
        'Hệ số Pearson r': round(r, 4),
        'Hệ số Xác định R²': round(r**2, 4),
        'p-value': f"{p_val:.2e}",
        'Sai số Tuyệt đối MAE': round(mae, 2),
        'Sai số Toàn phương RMSE': round(rmse, 2),
        'Sai số Tương đối MAPE (%)': f"{mape:.2f}%"
    })

df_corr = pd.DataFrame(corr_results)
print("\n=== BẢNG TƯƠNG QUAN ĐỐI SÁNH KHOA HỌC (BẢNG 3) ===")
print(df_corr.to_string())

print("\n=== HEAD 5 (Bảng 1) ===")
print(df_b1_sorted.head(5).to_string())
print("\n=== TAIL 5 (Bảng 1) ===")
print(df_b1_sorted.tail(5).to_string())

print("\n=== HEAD 5 (Bảng 2) ===")
print(df_b2_sorted.head(5).to_string())
print("\n=== TAIL 5 (Bảng 2) ===")
print(df_b2_sorted.tail(5).to_string())
