"""
5개국 Best Accuracy 비교 차트 재생성 (증강 결과 반영)
=================================================================
KOREA / CHINA / BRAZIL: 원본 학습 결과 그대로
EUROPE / INDIA: 데이터 증강 학습 결과 반영
  - EUROPE: 78.77% → 80.82% (+2.05%p)
  - INDIA:  83.82% → 86.18% (+2.36%p)
"""
import os
import matplotlib.pyplot as plt


# ════════════════════════════════════════════════════════
# 출력 경로 (원본 차트 폴더와 동일 위치, 파일명만 _aug)
# ════════════════════════════════════════════════════════
OUT_DIR = (
    'C:/CursorProjects/MBC_final_project_license_plates_recognition/'
    'finetuned_models/paddle_ocr/training_report_aug/charts'
)
os.makedirs(OUT_DIR, exist_ok=True)


# ════════════════════════════════════════════════════════
# 5개국 정확도 (% 단위)
# ════════════════════════════════════════════════════════
ACCURACIES = {
    'KOREA':  95.20,
    'CHINA':  99.02,
    'BRAZIL': 99.89,
    'EUROPE': 80.82,    # ⭐ 증강 학습 후 (원본 78.77% → 80.82%)
    'INDIA':  86.18,    # ⭐ 증강 학습 후 (원본 83.82% → 86.18%)
}

# 국가별 색상 (원본과 동일)
COLORS = {
    'KOREA':  '#E53935',   # 빨강
    'CHINA':  '#FDD835',   # 노랑
    'BRAZIL': '#43A047',   # 초록
    'EUROPE': '#1E88E5',   # 파랑
    'INDIA':  '#FB8C00',   # 주황
}


def main():
    save_path = os.path.join(OUT_DIR, 'accuracy_comparison.png')

    names = list(ACCURACIES.keys())
    values = list(ACCURACIES.values())
    colors = [COLORS[n] for n in names]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(names, values, color=colors)
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Best Accuracy Comparison')
    ax.set_ylim(min(values) - 5, 102)
    ax.bar_label(bars, fmt='%.2f%%', fontsize=11, padding=3)
    ax.grid(True, axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    plt.close()
    print(f"  [OK] {save_path}")

    # 콘솔 요약
    print("\n=== 5개국 Best Accuracy ===")
    for name, value in ACCURACIES.items():
        marker = " [aug]" if name in ('EUROPE', 'INDIA') else ""
        print(f"  {name:<8}: {value:.2f}%{marker}")


if __name__ == '__main__':
    main()
