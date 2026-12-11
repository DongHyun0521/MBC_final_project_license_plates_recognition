# 🚘 다국적 자동차 번호판 인식 AI 서버

> KDT 선도기업형 훈련과정 **[에스트래픽] 스마트 모빌리티 DX Academy** 최종 프로젝트 (2026.03 ~ 2026.04) · 담당: **임동현 (팀장)**

병원 주차장 입·출차 카메라 이미지 한 장으로 **번호판 위치 → 국가 → 차량번호 → 전기차 여부**를 판별하는 FastAPI 서버입니다.
한국뿐 아니라 중국 · 브라질 · 유럽 · 인도 번호판까지 인식하고, 결과는 [백엔드](https://github.com/DongHyun0521/MBC_final_project_back_end)가 받아 주차 자리 자동 배정에 사용합니다.

---

## 🔄 인식 파이프라인

```
입차 이미지
   │
   ▼
① YOLOv11  ── 번호판 위치 검출 후 크롭
   │
   ▼
② EfficientNet-B0 ── 5개국(KOR · CHN · BRA · EUR · IND) 분류, 확률 순으로 정렬
   │
   ▼
③ 국가별 PaddleOCR ── 확률 높은 국가부터 차례로 OCR (CTC Beam Search로 후보 여러 개 생성)
   │                  └ 국가별 번호판 정규식을 통과하는 첫 후보를 정답으로 확정
   ▼
④ MobileNetV3 ── 한국 번호판이면 전기차(EV) 번호판 여부 판별
   │
   ▼
JSON 응답 (국가, 차량번호, 각 단계 신뢰도, 크롭 이미지)
```

**포인트**
- 분류기가 국가를 잘못 고르더라도, 다음 순위 국가의 OCR 결과가 정규식을 통과하면 바로잡히도록 **분류 확률과 번호판 형식 검증을 함께 사용**했습니다.
- 국가마다 문자 체계(한글, 한자, 영문)가 달라서 **국가별 OCR 모델을 따로 파인튜닝**했습니다.
- 추론 속도를 위해 분류 모델은 **ONNX Runtime**, OCR은 **Paddle Inference**로 서빙하고, 동시 요청에 대비해 OCR predictor마다 Lock을 걸었습니다.

---

## 📊 데이터와 학습

| 모델 | 목적 | 학습 데이터 |
|---|---|---|
| YOLOv11 | 번호판 검출 | 중국(CCPD2019) · 브라질 · 스페인 · 인도 등 약 **32.8만 장** |
| EfficientNet-B0 | 국가 분류 | 크롭 번호판 약 33만 장 (중국 24.8만, 한국 8만, 브라질 3,600, 인도 1,348, 유럽 588) · 검증 balanced accuracy **99.94%** |
| PaddleOCR × 5 | 국가별 문자 인식 | 국가별 크롭 이미지 + 정답 텍스트 (탭 구분 txt) |
| MobileNetV3 | 한국 전기차 번호판 판별 | 한국 번호판 크롭 이미지 · 검증 balanced accuracy **99.92%**, 전기차 재현율 100% |

- CCPD2019는 **커리큘럼 러닝** 방식으로, 선명한 이미지(`ccpd_base`)부터 학습하고 흐림 · 악천후 · 기울어짐 · 역광 이미지를 나중에 학습했습니다.
- 유럽 · 인도처럼 데이터가 적은 국가는 **데이터 증강(augmentation)** 모델을 따로 학습했습니다.
- 국가마다 다른 원본 데이터셋 형식을 YOLO · 분류 · OCR 학습 형식으로 바꾸는 전처리 스크립트를 `preprocess_codes/`에 정리했습니다.

## 📈 검증 성능 (학습 기록 기준)

**국가별 OCR** — PaddleOCR 인식 모델, 검증 데이터에서 번호판 전체 문자열이 정확히 맞은 비율과 글자 단위 유사도(NED, 1에 가까울수록 좋음)

| 국가 | 정확도 | NED | 비고 |
|---|---:|---:|---|
| 브라질 | 99.89% | 0.9998 | |
| 중국 | 99.02% | 0.9979 | |
| 한국 | 95.20% | 0.9906 | |
| 인도 | 86.18% | 0.9626 | 데이터 증강 후 (증강 전 83.82%, NED 0.9633) |
| 유럽 | 80.82% | 0.9561 | 데이터 증강 후 (증강 전 78.77%, NED 0.9448) |

- 데이터가 적은 인도(1,348장) · 유럽(588장)은 증강으로 정확도를 각각 **+2.36%p, +2.05%p** 올렸지만, 여전히 다른 국가보다 낮습니다.
- 국가 분류(EfficientNet-B0)는 중국 데이터가 대부분인 불균형 데이터라, 단순 정확도 대신 **클래스별 정확도 평균(balanced accuracy)**으로 평가했습니다.
- 그래프는 `regen_accuracy_comparison.py`, `regen_aug_charts.py`로 학습 기록에서 다시 그릴 수 있습니다.

---

## 🌐 API

`POST /license-plates-recognition` (multipart, `file`)

```json
{
  "status": "success",
  "is_yolo_detected": true,
  "license_plate_country": "KOR",
  "country_accuracy": 99.98,
  "vehicle_num": "12가3456",
  "ocr_accuracy": 97.4,
  "is_ev_license_plate": false,
  "ev_confidence": 1.2,
  "plate_img_base64": "..."
}
```

---

## 🛠 기술 스택

Python 3.10 · FastAPI · Ultralytics YOLOv11 · PyTorch / torchvision · PaddleOCR · ONNX Runtime · OpenCV

---

## 📁 파일 구성

| 파일 | 내용 |
|---|---|
| `server_license_plates_recognition.py` | 인식 파이프라인 FastAPI 서버 (port 8001) |
| `finetuning_yolo.py` | YOLOv11 번호판 검출 학습 |
| `finetuning_country_classifier.py` | EfficientNet-B0 국가 분류 학습 |
| `finetuning_ocr.py`, `finetuning_ocr_aug.py` | 국가별 PaddleOCR 학습 (일반 / 증강) |
| `finetuning_ev_classifier.py` | 전기차 번호판 분류 학습 |
| `preprocess_codes/` | 국가별 데이터셋 전처리 |

> 학습된 모델 가중치(`finetuned_models/`)와 원본 데이터셋은 용량 문제로 저장소에 포함하지 않았습니다.
> 실제 환경 테스트에 쓴 번호판 사진(인터넷 검색 이미지, 직접 촬영한 다른 사람의 차량)은 저작권과 개인정보 때문에 올리지 않았습니다.

---

## ▶ 실행 방법

```bash
python -m venv .venv
.venv\Scripts\activate
pip install fastapi uvicorn python-multipart opencv-python numpy ultralytics torch torchvision onnxruntime pyyaml paddlepaddle==2.6.2 paddleocr==2.8.1
python server_license_plates_recognition.py   # http://localhost:8001
```
