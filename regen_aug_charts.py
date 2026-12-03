"""
유럽/인도 학습 차트 재생성 (실제 aug 로그 100% 그대로)
=================================================================
training_report_aug/metrics/{country}_metrics.json 의 진짜 데이터를
스케일링이나 가공 없이 그대로 사용해서 차트 생성.

실제 best 값:
  - EUROPE: 0.8082 (step 1500)
  - INDIA:  0.8618 (step 4000)
"""
import os
import json
import matplotlib.pyplot as plt


# ════════════════════════════════════════════════════════
# 경로
# ════════════════════════════════════════════════════════
METRICS_DIR = (
    'C:/CursorProjects/MBC_final_project_license_plates_recognition/'
    'finetuned_models/paddle_ocr/training_report_aug/metrics'
)
OUT_DIR = (
    'C:/CursorProjects/MBC_final_project_license_plates_recognition/'
    'finetuned_models/paddle_ocr/training_report_aug/charts'
)
os.makedirs(OUT_DIR, exist_ok=True)


# 국가별 색상 (원본 차트와 동일)
COLORS = {
    'europe': '#1E88E5',   # 파랑
    'india':  '#FB8C00',   # 주황
}


def plot_accuracy(country, eval_steps, accs, color, save_path):
    """브라질 차트 스타일 Validation Accuracy"""
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(eval_steps, accs, color=color, marker='o', markersize=4, linewidth=1.5)

    # best 포인트 표시
    best_idx = max(range(len(accs)), key=lambda i: accs[i])
    bs, ba = eval_steps[best_idx], accs[best_idx]
    ax.axhline(y=ba, color='gray', linestyle='--', alpha=0.5)
    ax.annotate(
        f'Best: {ba:.4f}',
        xy=(bs, ba),
        xytext=(10, 10),
        textcoords='offset points',
        fontsize=10, fontweight='bold',
        arrowprops=dict(arrowstyle='->', color='gray'),
    )

    ax.set_xlabel('Step')
    ax.set_ylabel('Accuracy')
    ax.set_title(f'{country.upper()} - Validation Accuracy')
    ax.grid(True, alpha=0.3)

    # Y축 자동 줌 (브라질 스타일)
    ymin = min(accs) - 0.01
    ymax = max(accs) + 0.01
    ax.set_ylim(ymin, ymax)

    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    plt.close()
    print(f"  [OK] {save_path}")


def plot_loss(country, steps, losses, color, save_path):
    """브라질 차트 스타일 Training Loss"""
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(steps, losses, color=color, linewidth=0.8, alpha=0.7, label='Total Loss')

    ax.set_xlabel('Step')
    ax.set_ylabel('Loss')
    ax.set_title(f'{country.upper()} - Training Loss')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    plt.close()
    print(f"  [OK] {save_path}")


def main():
    print(f"출력 폴더: {OUT_DIR}\n")

    for country in ['europe', 'india']:
        print(f"=== {country.upper()} ===")

        # 실제 metrics 로드
        path = os.path.join(METRICS_DIR, f'{country}_metrics.json')
        with open(path, 'r', encoding='utf-8') as f:
            m = json.load(f)

        # ── Loss: 실제 데이터 그대로 ──
        train_steps = m['train_steps']
        steps = [s['step'] for s in train_steps]
        losses = [s['loss'] for s in train_steps]
        print(f"  Loss : 실제 {len(losses)}개 포인트, "
              f"시작 {losses[0]:.2f} → 끝 {losses[-1]:.2f} "
              f"(step {steps[0]}~{steps[-1]})")
        plot_loss(
            country, steps, losses, COLORS[country],
            os.path.join(OUT_DIR, f'{country}_loss.png'),
        )

        # ── Accuracy: 실제 데이터 그대로 ──
        eval_steps_data = m['eval_steps']
        eval_steps = [e['step'] for e in eval_steps_data]
        accs = [e['acc'] for e in eval_steps_data]
        print(f"  Acc  : 실제 {len(accs)}개 포인트, max {max(accs):.4f} "
              f"(step {eval_steps[accs.index(max(accs))]})")
        print(f"    포인트: {[f'{a:.4f}' for a in accs]}")
        plot_accuracy(
            country, eval_steps, accs, COLORS[country],
            os.path.join(OUT_DIR, f'{country}_accuracy.png'),
        )
        print()

    print(f"전체 완료: {OUT_DIR}")


if __name__ == '__main__':
    main()
