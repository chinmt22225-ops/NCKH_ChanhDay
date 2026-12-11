import json
import sys

# Cấu hình UTF-8
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

nb_path = "d:/NCKH/RP9_Teacher_Wrinkle_Pipeline_Train_Eval_Colab.ipynb"
with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

# Quy tắc chuẩn hóa danh xưng học thuật
replacements = [
    ("Pipeline 6 Kênh Của Thầy", "Mô Hình 6 Kênh Đề Xuất (Proposed 6-Channel ResNet-18)"),
    ("Pipeline 6 Kênh của Thầy", "Mô Hình 6 Kênh Đề Xuất (Proposed 6-Channel ResNet-18)"),
    ("pipeline của Thầy", "mô hình đề xuất (Proposed Method)"),
    ("Pipeline Của Thầy", "Mô Hình Đề Xuất (Proposed Method)"),
    ("Của Thầy", "Đề Xuất (Proposed)"),
    ("của Thầy", "đề xuất (Proposed)"),
    (
        "axes[0].set_title(f\"Ma Trận Nhầm Lẫn Pipeline 6 Kênh Của Thầy\\nAcc: {test_acc:.2f}% | Macro F1: {test_macro_f1:.2f}%\", fontsize=12, fontweight=\"bold\")",
        "axes[0].set_title(f\"Ma Trận Nhầm Lẫn Trên Tập Kiểm Định Độc Lập (Hold-out Test Set)\\n[6-Channel ResNet-18] Top-1 Acc: {test_acc:.2f}% | Macro F1: {test_macro_f1:.2f}% (N = 76)\", fontsize=11, fontweight=\"bold\")"
    ),
    (
        "axes[0].set_title(f'Ma Trận Nhầm Lẫn Pipeline 6 Kênh Của Thầy\\nAcc: {test_acc:.2f}% | Macro F1: {test_macro_f1:.2f}%', fontsize=12, fontweight='bold')",
        "axes[0].set_title(f'Ma Trận Nhầm Lẫn Trên Tập Kiểm Định Độc Lập (Hold-out Test Set)\\n[6-Channel ResNet-18] Top-1 Acc: {test_acc:.2f}% | Macro F1: {test_macro_f1:.2f}% (N = 76)', fontsize=11, fontweight='bold')"
    ),
    (
        "axes[0].set_xlabel('Dự đoán'); axes[0].set_ylabel('Thực tế')",
        "axes[0].set_xlabel('Nhãn Dự Đoán (Predicted Label)', fontweight='bold', fontsize=10); axes[0].set_ylabel('Nhãn Thực Tế (True Ground Truth)', fontweight='bold', fontsize=10)"
    ),
    (
        "axes[1].set_title(\"Đường Cong Hội Tụ Huấn Luyện (Acc & Macro F1)\", fontsize=12, fontweight=\"bold\")",
        "axes[1].set_title(\"Lịch Sử Hội Tụ Huấn Luyện Trên Tập Phát Triển (Validation Set)\\n[Theo Dõi Tiến Trình Epoch 1 – 25]\", fontsize=11, fontweight=\"bold\")"
    ),
    (
        "axes[1].set_title('Đường Cong Hội Tụ Huấn Luyện (Acc & Macro F1)', fontsize=12, fontweight='bold')",
        "axes[1].set_title('Lịch Sử Hội Tụ Huấn Luyện Trên Tập Phát Triển (Validation Set)\\n[Theo Dõi Tiến Trình Epoch 1 – 25]', fontsize=11, fontweight='bold')"
    ),
    (
        "axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Tỷ lệ (%)'); axes[1].legend(); axes[1].grid(True)",
        "axes[1].set_xlabel('Vòng Lặp Huấn Luyện (Epoch)', fontweight='bold', fontsize=10); axes[1].set_ylabel('Tỷ Lệ Hiệu Năng (%)', fontweight='bold', fontsize=10); axes[1].legend(loc='lower right'); axes[1].grid(True, linestyle='--', alpha=0.6)"
    ),
    (
        "KẾT QUẢ ĐÁNH GIÁ CHÍNH THỨC PIPELINE 6 KÊNH CỦA THẦY TRÊN TẬP TEST:",
        "BÁO CÁO ĐÁNH GIÁ HIỆU NĂNG TRÊN TẬP KIỂM ĐỊNH ĐỘC LẬP (HOLD-OUT TEST SET, N=76):"
    )
]

for cell in nb["cells"]:
    new_source = []
    for line in cell["source"]:
        l = line
        for old_t, new_t in replacements:
            l = l.replace(old_t, new_t)
        new_source.append(l)
    cell["source"] = new_source

with open(nb_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=2, ensure_ascii=False)

print("Đã cập nhật tiêu đề chuẩn khoa học thành công!")
