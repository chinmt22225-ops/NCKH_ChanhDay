import json, sys
sys.stdout.reconfigure(encoding='utf-8')

nb_path = r'd:\NCKH\RP9_EfficientNetV2S_Ripeness_Classification.ipynb'
nb = json.load(open(nb_path, encoding='utf-8'))

# Update Cell 3 (DataLoaders with safe Stratified Split)
cell_3_src = nb['cells'][3]['source']
if isinstance(cell_3_src, list):
    cell_3_str = ''.join(cell_3_src)
else:
    cell_3_str = cell_3_src

old_split_code = """# Stratified split by combined label (ripeness + round)
combined_labels = [r * 4 + rnd for _, r, rnd in image_paths]
train_paths, val_paths = train_test_split(
    image_paths,
    test_size=CFG['val_split'],
    stratify=combined_labels,
    random_state=CFG['seed']
)"""

new_split_code = """# Stratified split by combined label (với cơ chế Fallback an toàn)
try:
    combined_labels = [r * 4 + rnd for _, r, rnd in image_paths]
    train_paths, val_paths = train_test_split(
        image_paths,
        test_size=CFG['val_split'],
        stratify=combined_labels,
        random_state=CFG['seed']
    )
except Exception:
    # Fallback phân tầng theo nhãn Độ chín nếu có lớp ít hơn 2 mẫu
    rip_labels = [r for _, r, _ in image_paths]
    train_paths, val_paths = train_test_split(
        image_paths,
        test_size=CFG['val_split'],
        stratify=rip_labels,
        random_state=CFG['seed']
    )"""

if old_split_code in cell_3_str:
    cell_3_str = cell_3_str.replace(old_split_code, new_split_code)
    nb['cells'][3]['source'] = cell_3_str

# Update Cell 8 (Cross validation safe split)
cell_8_src = nb['cells'][8]['source']
if isinstance(cell_8_src, list):
    cell_8_str = ''.join(cell_8_src)
else:
    cell_8_str = cell_8_src

old_cv_split = """skf = StratifiedKFold(n_splits=CFG['n_folds'], shuffle=True, random_state=CFG['seed'])
combined_labels = np.array([r * 4 + rnd for _, r, rnd in image_paths])
paths_arr = np.array(image_paths, dtype=object)"""

new_cv_split = """skf = StratifiedKFold(n_splits=CFG['n_folds'], shuffle=True, random_state=CFG['seed'])
paths_arr = np.array(image_paths, dtype=object)
try:
    combined_labels = np.array([r * 4 + rnd for _, r, rnd in image_paths])
    cv_splits = list(skf.split(paths_arr, combined_labels))
except Exception:
    rip_labels = np.array([r for _, r, _ in image_paths])
    cv_splits = list(skf.split(paths_arr, rip_labels))"""

old_loop_line = "for fold, (train_idx, val_idx) in enumerate(skf.split(paths_arr, combined_labels)):"
new_loop_line = "for fold, (train_idx, val_idx) in enumerate(cv_splits):"

if old_cv_split in cell_8_str:
    cell_8_str = cell_8_str.replace(old_cv_split, new_cv_split)
if old_loop_line in cell_8_str:
    cell_8_str = cell_8_str.replace(old_loop_line, new_loop_line)

nb['cells'][8]['source'] = cell_8_str

with open(nb_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

print('Updated safe split in Cell 3 and Cell 8 successfully!')
