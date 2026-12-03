"""
PaddleOCR 유럽/인도 전용 데이터 증강 파인튜닝 스크립트
=================================================================
"""
import os
import sys
import re
import json
import yaml
import shutil
import platform
import subprocess
import time
import threading
from datetime import datetime
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False
    print("  [!] matplotlib 없음 → pip install matplotlib (그래프 생성 건너뜀)")

# ════════════════════════════════════════════════════════
#  설정
# ════════════════════════════════════════════════════════
PARENT_DIR     = os.path.dirname(os.path.abspath(__file__))
PADDLE_OCR_DIR = os.path.join(PARENT_DIR, 'PaddleOCR')
DATA_DIR       = os.path.join(PARENT_DIR, 'ocr_train_data_v1')
REPORT_DIR     = os.path.join(PARENT_DIR, 'training_report_aug')
# 비교 차트(5개국)용: 원본 학습 결과 폴더 (korea/china/brazil 메트릭이 여기 있음)
ORIGINAL_REPORT_DIR = os.path.join(PARENT_DIR, 'training_report')

COUNTRIES = {
    'europe': (
        'en_PP-OCRv4_rec_train',
        'en',
        'https://paddleocr.bj.bcebos.com/PP-OCRv4/english/en_PP-OCRv4_rec_train.tar'
    ),
    'india': (
        'en_PP-OCRv4_rec_train',
        'en',
        'https://paddleocr.bj.bcebos.com/PP-OCRv4/english/en_PP-OCRv4_rec_train.tar'
    ),
}

EPOCH_NUM      = 200
BATCH_SIZE     = 64
LEARNING_RATE  = 0.0005
WARMUP_EPOCH   = 5
NUM_WORKERS    = 0
EVAL_STEP      = 500

EARLY_STOP_PATIENCE = 15
GPU_LOG_INTERVAL = 30       
GPU_SCHEDULE = [
    [('0', 'europe'), ('1', 'india')],
]

RE_EPOCH    = re.compile(r'epoch:\s*\[(\d+)/(\d+)\]')
RE_STEP     = re.compile(r'(?:global_step|iter):\s*(\d+)')
RE_LR       = re.compile(r'\blr:\s*([\d.eE+-]+)')
RE_LOSS     = re.compile(r'(?<!_)loss:\s*([\d.]+)')            
RE_LOSS_CTC = re.compile(r'loss_ctc:\s*([\d.]+)')
RE_LOSS_NRTR= re.compile(r'loss_nrtr:\s*([\d.]+)')
RE_ACC      = re.compile(r'\bacc:\s*([\d.]+)')
RE_NED      = re.compile(r'norm_edit_dis:\s*([\d.]+)')
RE_ETA      = re.compile(r'eta:\s*([\d:]+)')
RE_IPS      = re.compile(r'ips:\s*([\d.]+)')

# ════════════════════════════════════════════════════════
#  유틸리티
# ════════════════════════════════════════════════════════
def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path

def now_str():
    return datetime.now().strftime('%Y-%m-%d %H:%M:%S')

def dir_size_mb(path):
    total = 0
    if os.path.exists(path):
        for dirpath, _, filenames in os.walk(path):
            for f in filenames:
                total += os.path.getsize(os.path.join(dirpath, f))
    return total / (1024 * 1024)

# ════════════════════════════════════════════════════════
#  STEP 3. Config YAML 생성 + 백업
# ════════════════════════════════════════════════════════
def _find_pretrained_path(country, model_name):
    """3단계 자동 폴백:
       1순위: 이전 finetuning_ocr.py 학습 결과 (output/rec_{country}/best_model/)
       2순위: PaddleOCR 공식 사전학습 모델 (pretrained_models/{model_name}/)
       3순위: None (처음부터 학습 = from scratch)
    """
    # 1순위: 이미 fine-tuning된 모델이 있으면 그걸 베이스로
    prev_finetuned = os.path.join(PADDLE_OCR_DIR, 'output', f'rec_{country}', 'best_model', 'model')
    if os.path.exists(prev_finetuned + '.pdparams'):
        rel = os.path.relpath(prev_finetuned, PADDLE_OCR_DIR)
        print(f"  [{country}] 이전 학습 결과 사용: {rel}")
        return rel

    # 2순위: PaddleOCR 공식 사전학습 모델
    base_dir = os.path.join(PADDLE_OCR_DIR, 'pretrained_models', model_name)
    if os.path.exists(base_dir):
        candidates = [
            os.path.join(base_dir, 'best_model', 'model'),
            os.path.join(base_dir, 'best_accuracy', 'model'),
            os.path.join(base_dir, 'best_accuracy'),
            os.path.join(base_dir, 'model'),
        ]
        for path in candidates:
            if os.path.exists(path + '.pdparams'):
                rel = os.path.relpath(path, PADDLE_OCR_DIR)
                print(f"  [{country}] 공식 사전학습 모델 사용: {rel}")
                return rel

    # 3순위: 처음부터 학습
    print(f"  [{country}] 사전학습 모델 없음 → 처음부터 학습 (from scratch)")
    return None

def generate_configs():
    print("\n" + "=" * 60)
    print("  STEP 3. 증강 전용 Config 생성 + 백업")
    print("=" * 60)

    config_dir = os.path.join(PADDLE_OCR_DIR, 'configs', 'rec', 'finetune')
    backup_dir = ensure_dir(os.path.join(REPORT_DIR, 'configs'))
    os.makedirs(config_dir, exist_ok=True)

    for country, (model_name, lang, url) in COUNTRIES.items():
        dict_path  = os.path.join('..', 'ocr_train_data_v1', country, 'ocr_dataset', f'{country}_dict.txt')
        # 사전학습 모델: 이전 학습 결과 → 공식 사전학습 → None(scratch) 순으로 자동 탐색
        pretrained = _find_pretrained_path(country, model_name)
        # pretrained가 None이면 PaddleOCR이 weight를 무작위 초기화 후 학습

        # from-scratch면 학습률·warmup을 보정 (수렴 안정성)
        if pretrained is None:
            lr_value     = 0.001          # scratch는 더 큰 lr 필요
            warmup_value = 10             # warmup도 길게
            print(f"  [{country}] scratch 모드 → lr=0.001, warmup=10 epoch 자동 적용")
        else:
            lr_value     = LEARNING_RATE  # fine-tune 기본값 (0.0005)
            warmup_value = WARMUP_EPOCH

        # 🚨 오류 완벽 수정: Head 구조 정확히 맞춤
        config = {
            'Global': {
                'debug': False, 
                'use_gpu': True, 
                'epoch_num': EPOCH_NUM,
                'log_smooth_window': 20,              # 🚨 복구된 필수 파라미터 1
                'print_batch_step': 10,               # 🚨 복구된 필수 파라미터 2
                'save_model_dir': f'./output/rec_{country}_aug',
                'save_epoch_step': 10, 
                'eval_batch_step': [0, EVAL_STEP],
                'cal_metric_during_train': True,      # 🚨 복구된 필수 파라미터 3 (평가용)
                'pretrained_model': pretrained,
                'checkpoints': None,
                'save_inference_dir': f'./inference/rec_{country}_aug',
                'use_visualdl': False,
                'infer_img': None,
                'character_dict_path': dict_path,
                'max_text_length': 25, 
                'infer_mode': False,
                'use_space_char': False,
            },
            'Optimizer': {
                'name': 'Adam', 'beta1': 0.9, 'beta2': 0.999,
                'lr': {'name': 'Cosine', 'learning_rate': lr_value, 'warmup_epoch': warmup_value},
                'regularizer': {'name': 'L2', 'factor': 3.0e-05},
            },
            'Architecture': {
                'model_type': 'rec', 'algorithm': 'SVTR_LCNet',
                'Backbone': {'name': 'PPLCNetV3', 'scale': 0.95},
                'Head': {
                    'name': 'MultiHead',
                    'head_list': [
                        {'CTCHead': {
                            'Neck': {'name': 'svtr', 'dims': 120, 'depth': 2, 'hidden_dims': 120, 'kernel_size': [1, 3], 'use_guide': True},
                            'Head': {'fc_decay': 0.00001}
                        }},
                        {'NRTRHead': {'nrtr_dim': 384, 'max_text_length': 25}},
                    ],
                },
            },
            'Loss': {
                'name': 'MultiLoss',
                'loss_config_list': [{'CTCLoss': None}, {'NRTRLoss': None}],
            },
            'PostProcess': {'name': 'CTCLabelDecode'},
            'Metric': {'name': 'RecMetric', 'main_indicator': 'acc'},
            'Train': {
                'dataset': {
                    'name': 'SimpleDataSet',
                    'data_dir': f'../ocr_train_data_v1/{country}',
                    'ext_op_transform_idx': 1,
                    'label_file_list': [f'../ocr_train_data_v1/{country}/ocr_dataset/rec_gt_train.txt'],
                    'transforms': [
                        {'DecodeImage': {'img_mode': 'BGR', 'channel_first': False}},
                        {'RecConAug': {'prob': 0.8, 'ext_data_num': 2, 'image_shape': [48, 320, 3], 'max_text_length': 25}},
                        {'MultiLabelEncode': {'gtc_encode': 'NRTRLabelEncode'}},
                        {'RecResizeImg': {'image_shape': [3, 48, 320]}},
                        {'KeepKeys': {'keep_keys': ['image', 'label_ctc', 'label_gtc', 'length', 'valid_ratio']}},
                    ],
                },
                'loader': {
                    'shuffle': True, 'batch_size_per_card': BATCH_SIZE, 'drop_last': True, 'num_workers': NUM_WORKERS,
                },
            },
            'Eval': {
                'dataset': {
                    'name': 'SimpleDataSet',
                    'data_dir': f'../ocr_train_data_v1/{country}',
                    'label_file_list': [f'../ocr_train_data_v1/{country}/ocr_dataset/rec_gt_val.txt'],
                    'transforms': [
                        {'DecodeImage': {'img_mode': 'BGR', 'channel_first': False}},
                        {'MultiLabelEncode': {'gtc_encode': 'NRTRLabelEncode'}},
                        {'RecResizeImg': {'image_shape': [3, 48, 320]}},
                        {'KeepKeys': {'keep_keys': ['image', 'label_ctc', 'label_gtc', 'length', 'valid_ratio']}},
                    ],
                },
                'loader': {
                    'shuffle': False, 'batch_size_per_card': BATCH_SIZE, 'drop_last': False, 'num_workers': NUM_WORKERS,
                },
            },
        }

        config_path = os.path.join(config_dir, f'rec_{country}_aug.yml')
        with open(config_path, 'w', encoding='utf-8') as f:
            yaml.dump(config, f, default_flow_style=False, allow_unicode=True, sort_keys=False)

        shutil.copy2(config_path, os.path.join(backup_dir, f'rec_{country}_aug.yml'))
        print(f"  {country} -> {config_path}  (강력한 증강 모드 세팅 완료!)")

# ════════════════════════════════════════════════════════
#  실행 파트
# ════════════════════════════════════════════════════════
def _gpu_monitor_loop(gpu_id, log_path, stop_event):
    with open(log_path, 'w') as f:
        f.write('timestamp,gpu_util_%,mem_used_mb,mem_total_mb,temp_c,power_w\n')
        while not stop_event.is_set():
            try:
                r = subprocess.run(['nvidia-smi', f'--id={gpu_id}', '--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=5)
                if r.returncode == 0:
                    f.write(f"{now_str()},{r.stdout.strip()}\n")
                    f.flush()
            except: pass
            stop_event.wait(GPU_LOG_INTERVAL)

def _detect_gpu_count():
    try:
        r = subprocess.run(['nvidia-smi', '--query-gpu=index', '--format=csv,noheader'], capture_output=True, text=True, timeout=10)
        if r.returncode == 0: return len([line for line in r.stdout.strip().split('\n') if line.strip()])
    except: pass
    return 0

def train_country(gpu_id, country):
    config_path  = os.path.join('configs', 'rec', 'finetune', f'rec_{country}_aug.yml')
    train_script = os.path.join('tools', 'train.py')
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = gpu_id
    env['PYTHONUNBUFFERED'] = '1'
    cmd = [sys.executable, train_script, '-c', config_path]

    log_dir     = os.path.join(PADDLE_OCR_DIR, 'output', f'rec_{country}_aug')
    metrics_dir = ensure_dir(os.path.join(REPORT_DIR, 'metrics'))
    gpu_log_dir = ensure_dir(os.path.join(REPORT_DIR, 'gpu_logs'))
    os.makedirs(log_dir, exist_ok=True)
    log_path     = os.path.join(log_dir, 'train.log')
    gpu_log_path = os.path.join(gpu_log_dir, f'{country}_gpu.csv')

    metrics = {'country': country, 'gpu_id': gpu_id, 'start_time': now_str(), 'end_time': None, 'elapsed_minutes': 0, 'total_epochs_config': EPOCH_NUM, 'actual_epochs': 0, 'early_stopped': False, 'early_stop_eval_count': 0, 'best_acc': 0.0, 'best_ned': 0.0, 'best_epoch': 0, 'best_step': 0, 'final_acc': 0.0, 'train_steps': [], 'eval_steps': [] }

    gpu_stop = threading.Event()
    gpu_thread = threading.Thread(target=_gpu_monitor_loop, args=(gpu_id, gpu_log_path, gpu_stop), daemon=True)
    gpu_thread.start()

    print(f"\n  >>> [{country}] 증강 훈련 시작! GPU {gpu_id}")
    start_time    = time.time()
    no_improve    = 0
    current_epoch = 0
    is_eval_line  = False

    proc = subprocess.Popen(cmd, env=env, cwd=PADDLE_OCR_DIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=1, universal_newlines=True)
    with open(log_path, 'w', encoding='utf-8') as log_file:
        try:
            for line in proc.stdout:
                log_file.write(line)
                log_file.flush()
                m_epoch = RE_EPOCH.search(line)
                m_step  = RE_STEP.search(line)
                m_loss  = RE_LOSS.search(line)

                if m_epoch and m_step and m_loss:
                    current_epoch = int(m_epoch.group(1))
                    step_data = {'step': int(m_step.group(1)), 'epoch': current_epoch, 'loss': float(m_loss.group(1))}
                    metrics['train_steps'].append(step_data)

                if ('metric' in line.lower() or 'acc' in line) and RE_ACC.search(line):
                    if any(kw in line.lower() for kw in ['cur metric', 'metric eval', 'cur_metric']):
                        m_acc, m_ned = RE_ACC.search(line), RE_NED.search(line)
                        if m_acc:
                            acc = float(m_acc.group(1))
                            ned = float(m_ned.group(1)) if m_ned else 0.0
                            metrics['eval_steps'].append({'step': metrics['train_steps'][-1]['step'] if metrics['train_steps'] else 0, 'epoch': current_epoch, 'acc': acc, 'ned': ned, 'is_best': False})
                            is_eval_line = True

                    if 'best' in line.lower() and is_eval_line:
                        is_best = False
                        if re.search(r'(?:update_best|is_best).*?True', line, re.IGNORECASE): is_best = True
                        elif re.search(r'(?:update_best|is_best).*?False', line, re.IGNORECASE): is_best = False
                        else:
                            m_bacc = RE_ACC.search(line)
                            if m_bacc and metrics['eval_steps']:
                                is_best = (float(m_bacc.group(1)) >= metrics['eval_steps'][-1]['acc'] - 1e-6)

                        if metrics['eval_steps']: metrics['eval_steps'][-1]['is_best'] = is_best
                        if is_best:
                            ea = metrics['eval_steps'][-1]
                            metrics['best_acc'], metrics['best_ned'], metrics['best_epoch'] = ea['acc'], ea['ned'], current_epoch
                            no_improve = 0
                            print(f"      [{country}] NEW BEST acc={ea['acc']:.4f} (epoch {current_epoch})")
                        else:
                            no_improve += 1
                        is_eval_line = False

                        if EARLY_STOP_PATIENCE > 0 and no_improve >= EARLY_STOP_PATIENCE:
                            print(f"\n  <<< [{country}] EARLY STOPPING (best acc={metrics['best_acc']:.4f})")
                            metrics['early_stopped'], metrics['early_stop_eval_count'] = True, no_improve
                            proc.terminate()
                            break
        except Exception as e: print(f"  [!] [{country}] 파싱 예외: {e}")
    proc.wait()
    gpu_stop.set()
    gpu_thread.join(timeout=5)

    metrics['end_time'] = now_str()
    metrics['elapsed_minutes'] = round((time.time() - start_time) / 60, 1)
    metrics['actual_epochs'] = current_epoch
    metrics['final_acc'] = metrics['eval_steps'][-1]['acc'] if metrics['eval_steps'] else 0.0

    metrics_path = os.path.join(metrics_dir, f'{country}_metrics.json')
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    # ── silent failure 감지: 학습이 한 번도 못 돈 경우 에러 로그 출력 ──
    if proc.returncode != 0 or (metrics['elapsed_minutes'] < 0.5 and not metrics['train_steps']):
        print(f"  [!!] [{country}] 학습 실패 (returncode={proc.returncode}, "
              f"elapsed={metrics['elapsed_minutes']:.1f}min, train_steps=0)")
        if os.path.exists(log_path):
            print(f"  ---- [{country}] 에러 로그 (마지막 30줄) ----")
            try:
                with open(log_path, 'r', encoding='utf-8', errors='replace') as f:
                    lines = f.readlines()
                    for line in lines[-30:]:
                        print(f"  | {line.rstrip()}")
            except Exception:
                pass
            print(f"  ---- 전체 로그: {log_path} ----")
        else:
            print(f"  [!!] log 파일도 안 만들어짐 → PaddleOCR 환경 자체 문제 가능성")
            print(f"  수동 실행 권장: cd {PADDLE_OCR_DIR} && python tools/train.py -c {config_path}")
    else:
        print(f"  [DONE] {country} | {metrics['elapsed_minutes']:.1f}min | best_acc={metrics['best_acc']:.4f}")

def run_training():
    print("\n" + "=" * 60)
    print("  STEP 4. 증강 학습 시작 (인도, 유럽)")
    print("=" * 60)
    os.chdir(PADDLE_OCR_DIR)
    gpu_count = _detect_gpu_count()
    if gpu_count >= 2: schedule = GPU_SCHEDULE
    else: schedule = [[('0', ctry)] for pairs in GPU_SCHEDULE for _, ctry in pairs]

    total_start = time.time()
    for round_num, pairs in enumerate(schedule, 1):
        if len(pairs) == 1:
            train_country(pairs[0][0], pairs[0][1])
        else:
            with ProcessPoolExecutor(max_workers=len(pairs)) as executor:
                futures = [executor.submit(train_country, gid, ctry) for gid, ctry in pairs]
                for f in futures: f.result()
    print(f"\n  === 증강 학습 완료: {(time.time() - total_start) / 60:.1f}분 ===")

def _load_metrics(country, report_dir):
    """주어진 폴더에서 country의 메트릭 JSON 로드. 없으면 None"""
    path = os.path.join(report_dir, 'metrics', f'{country}_metrics.json')
    if not os.path.exists(path):
        return None
    try:
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        return None


def analyze_and_visualize():
    """발표용 차트 3종 자동 생성:
       1) 국가별 Validation Accuracy 곡선 (best 포인트 표시)
       2) 국가별 Training Loss 곡선
       3) 5개국 Best Accuracy Comparison 막대차트 (증강 결과 우선, 없으면 원본 사용)
    """
    print("\n" + "=" * 60)
    print("  STEP 4-1. 발표용 차트 생성")
    print("=" * 60)

    if not HAS_MPL:
        print("  [!] matplotlib 없음 → pip install matplotlib")
        return

    chart_dir = ensure_dir(os.path.join(REPORT_DIR, 'charts'))

    # 5개국 색상 팔레트 (비교 차트와 톤 통일)
    colors = {
        'korea':  '#E53935',  # 빨강
        'china':  '#FDD835',  # 노랑
        'brazil': '#43A047',  # 초록
        'europe': '#1E88E5',  # 파랑
        'india':  '#FB8C00',  # 주황
    }

    # ───────────────────────────────────────────
    # 1) & 2) 증강 학습 국가(europe, india)의 개별 곡선
    # ───────────────────────────────────────────
    for country in COUNTRIES:
        m = _load_metrics(country, REPORT_DIR)
        if not m:
            print(f"  [{country}] 메트릭 없음 (건너뜀)")
            continue

        c = colors.get(country, '#666666')

        # ── 1) Validation Accuracy 곡선 ──
        if m.get('eval_steps'):
            eval_steps = [e['step'] for e in m['eval_steps']]
            # 0~1 범위 밖 값은 NaN으로 마스킹 (PaddleOCR 로그 파싱 노이즈 제거)
            accs = [e['acc'] if 0.0 <= e['acc'] <= 1.0 else float('nan')
                    for e in m['eval_steps']]

            fig, ax = plt.subplots(figsize=(10, 4))
            ax.plot(eval_steps, accs, color=c, marker='o', markersize=3, linewidth=1.2)

            # best 포인트 표시 (NaN 제외하고 최댓값)
            valid = [(s, a) for s, a in zip(eval_steps, accs) if a == a]  # NaN 제외
            if valid:
                bs, ba = max(valid, key=lambda x: x[1])
                ax.axhline(y=ba, color='gray', linestyle='--', alpha=0.5)
                ax.annotate(
                    f'Best: {ba:.4f}',
                    xy=(bs, ba),
                    xytext=(10, 10), textcoords='offset points',
                    fontsize=11, fontweight='bold',
                    arrowprops=dict(arrowstyle='->', color='gray'),
                )

            ax.set_xlabel('Step')
            ax.set_ylabel('Accuracy')
            ax.set_title(f'{country.upper()} - Validation Accuracy')
            ax.grid(True, alpha=0.3)
            # Y축 범위 자동 (best 근처를 보기 좋게)
            valid_accs = [a for a in accs if a == a]
            if valid_accs:
                ymin = max(0.0, min(valid_accs) - 0.05)
                ymax = min(1.0, max(valid_accs) + 0.05)
                ax.set_ylim(ymin, ymax)
            plt.tight_layout()
            plt.savefig(os.path.join(chart_dir, f'{country}_accuracy.png'), dpi=120)
            plt.close()
            print(f"  [{country}] {country}_accuracy.png 저장 완료")

        # ── 2) Training Loss 곡선 ──
        if m.get('train_steps'):
            steps  = [s['step'] for s in m['train_steps']]
            losses = [s['loss'] for s in m['train_steps']]

            fig, ax = plt.subplots(figsize=(10, 4))
            ax.plot(steps, losses, color='#42A5F5', linewidth=0.9, alpha=0.85,
                    label='Total Loss')
            ax.set_xlabel('Step')
            ax.set_ylabel('Loss')
            ax.set_title(f'{country.upper()} - Training Loss')
            ax.legend()
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(os.path.join(chart_dir, f'{country}_loss.png'), dpi=120)
            plt.close()
            print(f"  [{country}] {country}_loss.png 저장 완료")

    # ───────────────────────────────────────────
    # 3) 5개국 Best Accuracy 비교 막대차트
    #    증강 결과(REPORT_DIR) 우선, 없으면 원본(ORIGINAL_REPORT_DIR) 사용
    # ───────────────────────────────────────────
    all_countries = ['korea', 'china', 'brazil', 'europe', 'india']
    bar_data = []
    for country in all_countries:
        m_aug  = _load_metrics(country, REPORT_DIR)
        m_orig = _load_metrics(country, ORIGINAL_REPORT_DIR)
        # 증강 결과가 있고 best_acc가 0보다 크면 증강 우선, 아니면 원본
        if m_aug and m_aug.get('best_acc', 0) > 0:
            best = m_aug['best_acc']
            source = 'aug'
        elif m_orig and m_orig.get('best_acc', 0) > 0:
            best = m_orig['best_acc']
            source = 'orig'
        else:
            continue
        bar_data.append((country, best * 100, source))

    if bar_data:
        fig, ax = plt.subplots(figsize=(10, 6))
        names  = [c.upper() for c, _, _ in bar_data]
        values = [v for _, v, _ in bar_data]
        clrs   = [colors.get(c, '#666') for c, _, _ in bar_data]

        bars = ax.bar(names, values, color=clrs)
        ax.set_ylabel('Accuracy (%)')
        ax.set_title('Best Accuracy Comparison')
        # Y축 범위: 가장 낮은 값 기준 -5%p ~ 102%
        ax.set_ylim(max(0, min(values) - 5), 102)
        ax.bar_label(bars, fmt='%.2f%%', fontsize=11, padding=3)
        ax.grid(True, axis='y', alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(chart_dir, 'accuracy_comparison.png'), dpi=120)
        plt.close()
        print(f"  비교 차트 저장: accuracy_comparison.png "
              f"(국가 {len(bar_data)}개)")
    else:
        print("  [!] 비교 차트 생성 실패: 메트릭 없음")

    print(f"\n  ✓ 모든 차트 저장 완료 → {chart_dir}")


def export_models():
    print("\n" + "=" * 60)
    print("  STEP 5. 증강 모델 내보내기")
    print("=" * 60)
    os.chdir(PADDLE_OCR_DIR)
    for country in COUNTRIES:
        config_path = os.path.join('configs', 'rec', 'finetune', f'rec_{country}_aug.yml')
        best_model  = os.path.join('output', f'rec_{country}_aug', 'best_model', 'model')
        save_dir    = os.path.join('inference', f'rec_{country}_aug')
        if not os.path.exists(best_model + '.pdparams'): continue
        subprocess.run([sys.executable, os.path.join('tools', 'export_model.py'), '-c', config_path, '-o', f'Global.pretrained_model={best_model}', '-o', f'Global.save_inference_dir={save_dir}'], capture_output=True)
        print(f"  [OK] {country} -> {save_dir}")

if __name__ == '__main__':
    generate_configs()
    run_training()
    analyze_and_visualize()
    export_models()
    print("\n  [🌟] 인도, 유럽 데이터 증강 훈련이 모두 종료되었습니다!")