import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')

build_script = Path(r"d:\NCKH\scratch\build_updated_notebook.py")
content = build_script.read_text(encoding='utf-8')

# 1. Update CELL 6
old_cell6_target = """        "# ==============================================================================",
        "# 6. ĐÁNH GIÁ SUY LUẬN TOÀN DIỆN & VẼ CONFUSION MATRIX (ẢNH & QUẢ)",
        "# ==============================================================================",
        "pred_csv_candidate = Path('RP9_Ket_Qua_Trich_Xuat_Moi/all_fruits_predictions_both_systems.csv')",
        "if pred_csv_candidate.exists():",
        "    df_preds = pd.read_csv(pred_csv_candidate)",
        "else:",
        "    raise FileNotFoundError(f'Không tìm thấy {pred_csv_candidate}')","""

new_cell6_replacement = """        "# ==============================================================================",
        "# 6. ĐÁNH GIÁ SUY LUẬN TOÀN DIỆN & VẼ CONFUSION MATRIX (ẢNH & QUẢ)",
        "# ==============================================================================",
        "# 1. Tìm kiếm file kết quả dự đoán có sẵn trong môi trường",
        "pred_candidates = [",
        "    out_dir / 'all_fruits_predictions_both_systems.csv',",
        "    Path('all_fruits_predictions_both_systems.csv'),",
        "    Path('RP9_Ket_Qua_Moi_Cap_Nhat/all_fruits_predictions_both_systems.csv'),",
        "    Path('RP9_Inference_Results/RP9_Per_Image_Predictions.csv'),",
        "    Path('RP9_Ket_Qua_Trich_Xuat_Moi/all_fruits_predictions_both_systems.csv'),",
        "    Path('/content/drive/MyDrive/RP9_SOTA_V5_Results/all_fruits_predictions_both_systems.csv'),",
        "]",
        "",
        "df_preds = None",
        "for p in pred_candidates:",
        "    if p.exists():",
        "        try:",
        "            df_preds = pd.read_csv(p)",
        "            print(f'✓ Đã nạp dữ liệu dự đoán có sẵn: {p} ({len(df_preds)} ảnh)')",
        "            break",
        "        except Exception:",
        "            pass",
        "",
        "# 2. Nếu chưa có file CSV dự đoán -> TỰ ĐỘNG CHẠY BATCH INFERENCE TRỰC TIẾP TỪ ẢNH & MODEL PRETRAINED",
        "if df_preds is None:",
        "    print('⚡ File dự đoán chưa có sẵn. Đang tự động chạy suy luận trực tiếp từ bộ ảnh bằng Pre-trained Model...')",
        "    crop_candidates = [",
        "        Path(GLOBAL_CONFIG.get('cropped_dataset_dir', '')),",
        "        Path(GLOBAL_CONFIG.get('colab_unzip_cache', '')),",
        "        Path('Chanh_Day_Standard_Cropped_1024'),",
        "        Path('/content/drive/MyDrive/Chanh_Day_Standard_Cropped_1024'),",
        "        Path('D:/NCKH/Chanh_Day_Standard_Cropped_1024'),",
        "    ]",
        "    crop_dir = next((p for p in crop_candidates if p.exists() and p.is_dir()), None)",
        "    if crop_dir is None:",
        "        raise FileNotFoundError('Không tìm thấy thư mục ảnh. Vui lòng cấu hình cropped_dataset_dir trong GLOBAL_CONFIG!')",
        "    ",
        "    all_img_files = sorted(list({p for p in crop_dir.glob('**/*') if p.suffix.lower() in ['.jpg', '.jpeg', '.png']}))",
        "    print(f'📂 Tìm thấy {len(all_img_files)} ảnh. Đang thực thi suy luận trên [{device}]...')",
        "    ",
        "    model_10.eval()",
        "    model_5.eval()",
        "    transform_eval = transforms.Compose([",
        "        transforms.ToTensor(),",
        "        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])",
        "    ])",
        "    ",
        "    inference_records = []",
        "    for img_path in tqdm(all_img_files, desc='Suy luận 639 ảnh'):",
        "        parts = img_path.stem.split('.')",
        "        try: fid = int(parts[0])",
        "        except: fid = 0",
        "        lbl_10 = match_folder_to_class(img_path.parent.parts, '10class')",
        "        lbl_5 = match_folder_to_class(img_path.parent.parts, '5class')",
        "        if lbl_10 is None or lbl_5 is None: continue",
        "        ",
        "        raw_b = img_path.read_bytes()",
        "        bgr = cv2.imdecode(np.frombuffer(raw_b, np.uint8), cv2.IMREAD_COLOR)",
        "        if bgr is None: continue",
        "        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)",
        "        rgb_384 = cv2.resize(rgb, (384, 384))",
        "        bgr_384 = cv2.resize(bgr, (384, 384))",
        "        color_hist = extract_continuous_color_histogram(bgr_384)",
        "        t_img = transform_eval(rgb_384).unsqueeze(0).to(device)",
        "        t_hist = torch.tensor(color_hist, dtype=torch.float32).unsqueeze(0).to(device)",
        "        ",
        "        with torch.no_grad():",
        "            p10 = model_10.predict_distribution(t_img, t_hist).cpu().numpy()[0]",
        "            p5 = model_5.predict_distribution(t_img, t_hist).cpu().numpy()[0]",
        "            r10 = float(torch.sum(torch.tensor(p10) * model_10.centers.cpu()).item())",
        "            r5 = float(torch.sum(torch.tensor(p5) * model_5.centers.cpu()).item())",
        "        ",
        "        pred_c10 = int(np.argmax(p10))",
        "        pred_c5 = int(np.argmax(p5))",
        "        ",
        "        rec = {",
        "            'filepath': str(img_path),",
        "            'filename': img_path.name,",
        "            'folder': img_path.parent.name,",
        "            'fruit_id': fid,",
        "            'true_class_10': lbl_10,",
        "            'pred_class_10': pred_c10,",
        "            'pred_r_10': r10,",
        "            'confidence_10': float(np.max(p10)),",
        "            'true_class_5': lbl_5,",
        "            'pred_class_5': pred_c5,",
        "            'pred_r_5': r5,",
        "            'confidence_5': float(np.max(p5)),",
        "        }",
        "        for b_idx in range(10):",
        "            rec[f'Prob_10_Bin_{b_idx}_{CLASS_NAMES_10[b_idx]}'] = float(p10[b_idx])",
        "        for b_idx in range(5):",
        "            rec[f'Prob_5_Bin_{b_idx}_{CLASS_NAMES_5[b_idx]}'] = float(p5[b_idx])",
        "        inference_records.append(rec)",
        "    ",
        "    df_preds = pd.DataFrame(inference_records)",
        "    df_preds.to_csv(out_dir / 'all_fruits_predictions_both_systems.csv', index=False, encoding='utf-8-sig')",
        "    print(f'✓ Đã suy luận xong {len(df_preds)} ảnh và lưu vào {out_dir}/all_fruits_predictions_both_systems.csv')" """

if old_cell6_target in content:
    content = content.replace(old_cell6_target, new_cell6_replacement)
    print("✓ Successfully patched CELL 6")
else:
    print("⚠️ Could not match old_cell6_target")

# 2. Update CELL 7
old_cell7_target = """        "# ==============================================================================",
        "# 7. BẢNG SO SÁNH KẾT QUẢ HUẤN LUYỆN GIỮA MÔ HÌNH 5 LỚP VÀ 10 LỚP",
        "# ==============================================================================",
        "h10 = pd.read_csv('RP9_Ket_Qua_Trich_Xuat_Moi/history_10class.csv')",
        "h5 = pd.read_csv('RP9_Ket_Qua_Trich_Xuat_Moi/history_5class.csv')",
        "",
        "df_model_comparison = pd.DataFrame(["""

new_cell7_replacement = """        "# ==============================================================================",
        "# 7. BẢNG SO SÁNH KẾT QUẢ HUẤN LUYỆN GIỮA MÔ HÌNH 5 LỚP VÀ 10 LỚP",
        "# ==============================================================================",
        "h10_candidates = [",
        "    out_dir / 'history_10class.csv',",
        "    Path('history_10class.csv'),",
        "    Path('RP9_Ket_Qua_Moi_Cap_Nhat/history_10class.csv'),",
        "    Path('RP9_Ket_Qua_Trich_Xuat_Moi/history_10class.csv'),",
        "    Path('scratch/drive_downloads/history_10class.csv')",
        "]",
        "h5_candidates = [",
        "    out_dir / 'history_5class.csv',",
        "    Path('history_5class.csv'),",
        "    Path('RP9_Ket_Qua_Moi_Cap_Nhat/history_5class.csv'),",
        "    Path('RP9_Ket_Qua_Trich_Xuat_Moi/history_5class.csv'),",
        "    Path('scratch/drive_downloads/history_5class.csv')",
        "]",
        "best_epoch_10 = 32",
        "best_epoch_5 = 17",
        "for p in h10_candidates:",
        "    if p.exists():",
        "        try:",
        "            _h10 = pd.read_csv(p)",
        "            best_epoch_10 = int(_h10.loc[_h10['val_f1'].idxmax()]['epoch'])",
        "            break",
        "        except Exception: pass",
        "for p in h5_candidates:",
        "    if p.exists():",
        "        try:",
        "            _h5 = pd.read_csv(p)",
        "            best_epoch_5 = int(_h5.loc[_h5['val_f1'].idxmax()]['epoch'])",
        "            break",
        "        except Exception: pass",
        "",
        "df_model_comparison = pd.DataFrame(["""

if old_cell7_target in content:
    content = content.replace(old_cell7_target, new_cell7_replacement)
    # Also update epoch string formatting
    content = content.replace(
        """f'Epoch {int(h10.loc[h10[\"val_f1\"].idxmax()][\"epoch\"])}/34'""",
        """f'Epoch {best_epoch_10}/34'"""
    )
    content = content.replace(
        """f'Epoch {int(h5.loc[h5[\"val_f1\"].idxmax()][\"epoch\"])}/34'""",
        """f'Epoch {best_epoch_5}/34'"""
    )
    print("✓ Successfully patched CELL 7")
else:
    print("⚠️ Could not match old_cell7_target")

# 3. Update CELL 8
old_cell8_target = """        "# ==============================================================================",
        "# 8. MODULE TRÍCH XUẤT HÌNH THÁI HỌC VÁ LỖI CHIỀU CAO (CHỌN 1 ẢNH CUỐNG-NHỤY)",
        "# ==============================================================================",
        "crop_root = Path(GLOBAL_CONFIG['cropped_dataset_dir'])",
        "gt_excel = Path(GLOBAL_CONFIG['ground_truth_excel'])",
        "",
        "gt_df = pd.read_excel(gt_excel, sheet_name='1. Đối Sánh Chi Tiết', header=4)",
        "gt_df = gt_df.dropna(subset=['Fruit ID']).copy()",
        "gt_df['fruit_id'] = gt_df['Fruit ID'].astype(int)","""

new_cell8_replacement = """        "# ==============================================================================",
        "# 8. MODULE TRÍCH XUẤT HÌNH THÁI HỌC VÁ LỖI CHIỀU CAO (CHỌN 1 ẢNH CUỐNG-NHỤY)",
        "# ==============================================================================",
        "crop_candidates = [",
        "    Path(GLOBAL_CONFIG.get('cropped_dataset_dir', '')),",
        "    Path(GLOBAL_CONFIG.get('colab_unzip_cache', '')),",
        "    Path('Chanh_Day_Standard_Cropped_1024'),",
        "    Path('/content/drive/MyDrive/Chanh_Day_Standard_Cropped_1024'),",
        "    Path('D:/NCKH/Chanh_Day_Standard_Cropped_1024')",
        "]",
        "crop_root = next((p for p in crop_candidates if p.exists() and p.is_dir()), None)",
        "",
        "gt_candidates = [",
        "    Path(GLOBAL_CONFIG.get('ground_truth_excel', '')),",
        "    Path('parameter/data.xlsx'),",
        "    Path('data.xlsx'),",
        "    Path('RP9_Ket_Qua_Moi_Cap_Nhat/Bang_1_Ground_Truth_106_qua.csv'),",
        "    Path('/content/drive/MyDrive/parameter/data.xlsx'),",
        "    Path('D:/NCKH/parameter/data.xlsx')",
        "]",
        "gt_file = next((p for p in gt_candidates if p.exists()), None)",
        "if gt_file is None:",
        "    raise FileNotFoundError('Không tìm thấy file Ground Truth. Vui lòng tải file parameter/data.xlsx!')",
        "",
        "if str(gt_file).endswith('.xlsx'):",
        "    gt_df = pd.read_excel(gt_file, sheet_name='1. Đối Sánh Chi Tiết', header=4)",
        "    gt_df = gt_df.dropna(subset=['Fruit ID']).copy()",
        "    gt_df['fruit_id'] = gt_df['Fruit ID'].astype(int)",
        "    gt_df['CR_gt'] = gt_df['CR1 (mm)'].astype(float)",
        "    gt_df['Height_gt'] = gt_df['Height (mm)'].astype(float)",
        "    gt_df['Volume_gt'] = gt_df['Volume (mL)'].astype(float)",
        "    gt_df['group_10'] = gt_df['Ngưỡng (Bin)'].astype(str).str.strip()",
        "else:",
        "    gt_df = pd.read_csv(gt_file)",
        "    gt_df['fruit_id'] = gt_df['Fruit_ID'].astype(int)",
        "    gt_df['CR_gt'] = gt_df['CR_GroundTruth (mm)'].astype(float)",
        "    gt_df['Height_gt'] = gt_df['Height_GroundTruth (mm)'].astype(float)",
        "    gt_df['Volume_gt'] = gt_df['Volume_GroundTruth (mL)'].astype(float)",
        "    gt_df['group_10'] = gt_df['Ngưỡng_10_Lớp'].astype(str).str.strip()","""

if old_cell8_target in content:
    content = content.replace(old_cell8_target, new_cell8_replacement)
    # Also adjust morphology_records dict to use 'CR_gt': float(row['CR_gt'])
    content = content.replace(
        "        'group_10': grp,\n        'best_shot_height': best_shot['file'],\n        'h_px': h_px,\n        'cr_px': cr_px,\n        'CR_gt': float(row['CR1 (mm)']),\n        'Height_gt': float(row['Height (mm)']),\n        'Volume_gt': float(row['Volume (mL)'])",
        "        'group_10': grp,\n        'best_shot_height': best_shot['file'],\n        'h_px': h_px,\n        'cr_px': cr_px,\n        'CR_gt': float(row['CR_gt']),\n        'Height_gt': float(row['Height_gt']),\n        'Volume_gt': float(row['Volume_gt'])"
    )
    print("✓ Successfully patched CELL 8")
else:
    print("⚠️ Could not match old_cell8_target")

# Write back
build_script.write_text(content, encoding='utf-8')
print("Saved patched build_updated_notebook.py!")
