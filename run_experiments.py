"""
RP9 Passion Fruit - End-to-End Comparative Experiment Runner
============================================================
Script tự động chạy toàn bộ quy trình tuần tự:
1. Huấn luyện & Kiểm toán Kịch bản 10 Ngưỡng (10-Class)
2. Huấn luyện & Kiểm toán Kịch bản 5 Ngưỡng (5-Class)
3. Tự động xuất Bảng Đối sánh Hiệu năng (CSV, JSON, LaTeX Overleaf)

Tác giả: AI Research & Engineering Pipeline
Phiên bản: 2.0 (Hỗ trợ 1-Click Run trên Google Colab / Local GPU)
"""

import os
import sys
import json
import time
import argparse
import pandas as pd
from pathlib import Path
from datetime import datetime

from rp9_dataset import check_and_mount_colab_drive, resolve_path_smart
from rp9_trainer import RP9Trainer
from rp9_evaluator import RP9Evaluator


def run_full_comparative_pipeline(
    dataset_dir: str,
    output_root: str = "./RP9_Experiment_Results",
    img_size: int = 384,
    batch_size: int = 32,
    warmup_epochs: int = 5,
    fine_tune_epochs: int = 30,
):
    check_and_mount_colab_drive(dataset_dir)
    dataset_path = resolve_path_smart(dataset_dir)
    output_path = Path(output_root)
    output_path.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("🔬 RP9 PASSION FRUIT - AUTOMATED COMPARATIVE EXPERIMENTS (10-CLASS vs 5-CLASS)")
    print("=" * 80)
    print(f"📂 Dataset Root      : {dataset_path}")
    print(f"💾 Experiment Outputs : {output_path}")
    print(f"🖼️  Image Resolution  : {img_size}x{img_size} px")
    print(f"📦 Batch Size        : {batch_size}")
    print(f"⏱️  Epochs Schedule   : {warmup_epochs} Warmup + {fine_tune_epochs} Fine-tuning\n")

    results_comparison = []

    # ════════════════════════════════════════════════════════════
    # ĐỢT 1: HUẤN LUYỆN & KIỂM TOÁN KỊCH BẢN 10 NGƯỠNG
    # ════════════════════════════════════════════════════════════
    print("\n" + "█" * 80)
    print("🚀 ĐỢT 1: BẮT ĐẦU KỊCH BẢN 10 NGƯỠNG ĐỘ CHÍN (BƯỚC NHẢY 10%)")
    print("█" * 80)
    out_10 = output_path / "10class_results"
    out_10.mkdir(parents=True, exist_ok=True)

    t0_10 = time.time()
    trainer_10 = RP9Trainer(
        dataset_dir=dataset_path,
        output_dir=out_10,
        mode="10class",
        img_size=img_size,
        batch_size=batch_size,
        warmup_epochs=warmup_epochs,
        fine_tune_epochs=fine_tune_epochs,
    )
    best_model_10 = trainer_10.run()
    train_time_10 = (time.time() - t0_10) / 60.0

    evaluator_10 = RP9Evaluator(
        model_path=best_model_10,
        dataset_dir=dataset_path,
        output_dir=out_10,
        mode="10class",
        img_size=img_size,
    )
    eval_10 = evaluator_10.run_full_evaluation(generate_gradcam=True)

    results_comparison.append({
        "Experiment": "EfficientNet-B0 (10 Ngưỡng)",
        "Number_of_Classes": 10,
        "Accuracy_Pct": eval_10["overall_accuracy_pct"],
        "Macro_F1_Pct": eval_10["macro_f1_pct"],
        "Pearson_r": eval_10["pearson_correlation_r"],
        "Spearman_rho": eval_10["spearman_correlation_rho"],
        "MAE_Stages": eval_10["mean_absolute_stage_error"],
        "Training_Time_Min": round(train_time_10, 1),
    })

    # ════════════════════════════════════════════════════════════
    # ĐỢT 2: HUẤN LUYỆN & KIỂM TOÁN KỊCH BẢN 5 NGƯỠNG
    # ════════════════════════════════════════════════════════════
    print("\n" + "█" * 80)
    print("🚀 ĐỢT 2: BẮT ĐẦU KỊCH BẢN 5 NGƯỠNG ĐỘ CHÍN (BƯỚC NHẢY 20%)")
    print("█" * 80)
    out_5 = output_path / "5class_results"
    out_5.mkdir(parents=True, exist_ok=True)

    t0_5 = time.time()
    trainer_5 = RP9Trainer(
        dataset_dir=dataset_path,
        output_dir=out_5,
        mode="5class",
        img_size=img_size,
        batch_size=batch_size,
        warmup_epochs=warmup_epochs,
        fine_tune_epochs=fine_tune_epochs,
    )
    best_model_5 = trainer_5.run()
    train_time_5 = (time.time() - t0_5) / 60.0

    evaluator_5 = RP9Evaluator(
        model_path=best_model_5,
        dataset_dir=dataset_path,
        output_dir=out_5,
        mode="5class",
        img_size=img_size,
    )
    eval_5 = evaluator_5.run_full_evaluation(generate_gradcam=True)

    results_comparison.append({
        "Experiment": "EfficientNet-B0 (5 Ngưỡng)",
        "Number_of_Classes": 5,
        "Accuracy_Pct": eval_5["overall_accuracy_pct"],
        "Macro_F1_Pct": eval_5["macro_f1_pct"],
        "Pearson_r": eval_5["pearson_correlation_r"],
        "Spearman_rho": eval_5["spearman_correlation_rho"],
        "MAE_Stages": eval_5["mean_absolute_stage_error"],
        "Training_Time_Min": round(train_time_5, 1),
    })

    # ════════════════════════════════════════════════════════════
    # TỔNG HỢP & XUẤT BẢNG ĐỐI SÁNH KHOA HỌC (CSV, JSON, LATEX)
    # ════════════════════════════════════════════════════════════
    df_comp = pd.DataFrame(results_comparison)
    csv_comp_path = output_path / "comparison_summary.csv"
    json_comp_path = output_path / "comparison_summary.json"
    tex_comp_path = output_path / "comparison_table_overleaf.tex"

    df_comp.to_csv(csv_comp_path, index=False, encoding="utf-8-sig")

    with open(json_comp_path, "w", encoding="utf-8") as f:
        json.dump(results_comparison, f, ensure_ascii=False, indent=2)

    # Sinh mã LaTeX
    latex_code = [
        r"% --- BẢNG ĐỐI SÁNH HIỆU NĂNG 10 NGƯỠNG vs 5 NGƯỠNG (OVERLEAF) ---",
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{Bảng đối sánh hiệu năng mô hình EfficientNet-B0 giữa kịch bản 10 ngưỡng và 5 ngưỡng trên tập kiểm định.}",
        r"\label{tab:comparative_performance}",
        r"\small",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"\textbf{Kịch bản Thử nghiệm} & \textbf{Số lớp} & \textbf{Accuracy (\%)} & \textbf{Macro F1 (\%)} & \textbf{Pearson $r$} & \textbf{MAE (bậc)} & \textbf{Thời gian (phút)} \\",
        r"\midrule",
    ]
    for row in results_comparison:
        latex_code.append(
            f"{row['Experiment']} & {row['Number_of_Classes']} & {row['Accuracy_Pct']:.1f}\\% & "
            f"{row['Macro_F1_Pct']:.1f}\\% & {row['Pearson_r']:.3f} & {row['MAE_Stages']:.2f} & {row['Training_Time_Min']} \\\\"
        )
    latex_code.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])
    tex_comp_path.write_text("\n".join(latex_code), encoding="utf-8")

    # In Bảng Báo Cáo Ra Màn Hình
    print("\n" + "=" * 85)
    print("🏆 BẢNG ĐỐI SÁNH HIỆU NĂNG TOÀN DIỆN (10 NGƯỠNG vs 5 NGƯỠNG):")
    print("=" * 85)
    print(f"{'KỊCH BẢN':<30} {'ACCURACY':>10} {'MACRO F1':>10} {'PEARSON r':>11} {'MAE':>8} {'THỜI GIAN':>12}")
    print("-" * 85)
    for r in results_comparison:
        print(f"🔸 {r['Experiment']:<28} {r['Accuracy_Pct']:>9.1f}% {r['Macro_F1_Pct']:>9.1f}% {r['Pearson_r']:>11.4f} {r['MAE_Stages']:>7.3f} {r['Training_Time_Min']:>10.1f}p")
    print("=" * 85)
    print(f"💾 Bảng đối sánh CSV     : {csv_comp_path}")
    print(f"📊 Báo cáo JSON           : {json_comp_path}")
    print(f"📑 Bảng mã LaTeX Overleaf: {tex_comp_path}\n")

    return results_comparison


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RP9 End-to-End Comparative Experiment CLI")
    parser.add_argument("--dir", type=str, required=True, help="Thư mục dataset ảnh chanh dây đã crop")
    parser.add_argument("--output", type=str, default="./RP9_Experiment_Results", help="Thư mục lưu toàn bộ kết quả")
    parser.add_argument("--size", type=int, default=384, help="Kích thước ảnh đầu vào")
    parser.add_argument("--batch", type=int, default=32, help="Batch size")
    parser.add_argument("--warmup", type=int, default=5, help="Số epochs warmup")
    parser.add_argument("--epochs", type=int, default=30, help="Số epochs fine-tuning")

    args = parser.parse_args()

    run_full_comparative_pipeline(
        dataset_dir=args.dir,
        output_root=args.output,
        img_size=args.size,
        batch_size=args.batch,
        warmup_epochs=args.warmup,
        fine_tune_epochs=args.epochs,
    )
