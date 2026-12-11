import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')

nb_path = Path("RP9_SOTA_V5_LDL_Supervised_Pipeline.ipynb")
with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

# Update Cell 6 (GLOBAL_CONFIG)
c6_src = "".join(nb["cells"][6]["source"])
c6_src = c6_src.replace(
    '"use_checkpoint_if_available": False,\n    "force_retrain": True,',
    '# Tùy chọn thực thi: Sử dụng mô hình đã huấn luyện (Pre-trained Models từ Google Drive)\n'
    '    # KHÔNG train model mới (force_retrain = False), tự động nạp checkpoint đã train để đánh giá & suy luận\n'
    '    "use_checkpoint_if_available": True,\n'
    '    "force_retrain": False,\n'
    '    "model_5class_drive_id": "1IkYFhHrxm5DQ447fkwPuyf1A-GqNsO0z",\n'
    '    "model_10class_drive_id": "1O3Wg32zhUzHCAqZsbqePmajFCUsOJjdP",'
)
nb["cells"][6]["source"] = [line + "\n" for line in c6_src.split("\n")]
print("✓ Cell 6 updated: use_checkpoint_if_available=True, force_retrain=False")

# Update Cell 39 (run_pipeline_v5_ldl)
c39_src = "".join(nb["cells"][39]["source"])
target_needle = 'have_ckpts = ckpt_10.exists() and ckpt_5.exists()'
replacement = '''have_ckpts = ckpt_10.exists() and ckpt_5.exists()

    # Tự động nạp hoặc tải checkpoint từ Google Drive nếu được cấu hình dùng pre-trained
    if not have_ckpts and GLOBAL_CONFIG.get("use_checkpoint_if_available", True):
        for fb in [Path("models_pretrained"), Path("scratch"), Path(".")]:
            if not ckpt_5.exists() and (fb / "best_model_dualstream_ldl_5class.pth").exists():
                shutil.copy(fb / "best_model_dualstream_ldl_5class.pth", ckpt_5)
            if not ckpt_10.exists() and (fb / "best_model_dualstream_ldl_10class.pth").exists():
                shutil.copy(fb / "best_model_dualstream_ldl_10class.pth", ckpt_10)
        try:
            import gdown
            if not ckpt_5.exists() and GLOBAL_CONFIG.get("model_5class_drive_id"):
                print("⬇️ Đang tải checkpoint 5 lớp đã huấn luyện từ Google Drive...")
                gdown.download(id=GLOBAL_CONFIG["model_5class_drive_id"], output=str(ckpt_5), quiet=False)
            if not ckpt_10.exists() and GLOBAL_CONFIG.get("model_10class_drive_id"):
                print("⬇️ Đang tải checkpoint 10 lớp đã huấn luyện từ Google Drive...")
                gdown.download(id=GLOBAL_CONFIG["model_10class_drive_id"], output=str(ckpt_10), quiet=False)
            have_ckpts = ckpt_10.exists() and ckpt_5.exists()
        except Exception as e:
            print(f"ℹ️ Tự động nạp checkpoint: {e}")'''

if target_needle in c39_src and 'model_5class_drive_id' not in c39_src:
    c39_src = c39_src.replace(target_needle, replacement, 1)
    nb["cells"][39]["source"] = [line + "\n" for line in c39_src.split("\n")]
    print("✓ Cell 39 updated with auto-download logic!")

with open(nb_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

print(f"Successfully saved updated {nb_path} with {len(nb['cells'])} cells.")
