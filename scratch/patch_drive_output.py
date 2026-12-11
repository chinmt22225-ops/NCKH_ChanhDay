import sys
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')

build_script = Path(r"d:\NCKH\scratch\build_updated_notebook.py")
content = build_script.read_text(encoding='utf-8')

old_cfg = "'output_dir': 'RP9_SOTA_V5_Results_Updated',"
new_cfg = "'output_dir': '/content/drive/MyDrive/RP9_SOTA_V5_Results_Updated' if (IN_COLAB and Path('/content/drive/MyDrive').is_dir()) else 'RP9_SOTA_V5_Results_Updated',"

if old_cfg in content:
    content = content.replace(old_cfg, new_cfg)
    print("✓ Successfully patched output_dir logic")
else:
    print("⚠️ Could not match old_cfg")

# Also add print of out_dir in Cell 2
old_mkdir = "out_dir.mkdir(parents=True, exist_ok=True)"
new_mkdir = """out_dir.mkdir(parents=True, exist_ok=True)
print(f'📁 [THƯ MỤC XUẤT KẾT QUẢ]: {out_dir}')
if IN_COLAB and Path('/content/drive/MyDrive').is_dir():
    print('💡 Kết quả sẽ được lưu trực tiếp vào Google Drive tại: /content/drive/MyDrive/RP9_SOTA_V5_Results_Updated')"""

if old_mkdir in content:
    content = content.replace(old_mkdir, new_mkdir, 1)
    print("✓ Successfully added out_dir print statement")

# Also update the final print in Cell 13 (Cell 26 in nb)
old_finish = "print(f'📁 Thư mục kết quả: {out_dir}')"
new_finish = """print(f'📁 THƯ MỤC LƯU KẾT QUẢ CHÍNH THỨC: {out_dir.resolve()}')
if IN_COLAB and Path('/content/drive/MyDrive').is_dir():
    print('🌟 [GOOGLE DRIVE] Toàn bộ file Excel, biểu đồ và CSV đã nằm trong: MyDrive/RP9_SOTA_V5_Results_Updated')"""

if old_finish in content:
    content = content.replace(old_finish, new_finish)
    print("✓ Successfully updated finish prints")

build_script.write_text(content, encoding='utf-8')
print("Patch completed!")
