# 시연: 저장된 실험 재생

> **표기: "저장된 실험 재생"** — 실시간 수집이 아니다. linux-v1 실험(2026-10)에서 기록한 원본 지표·trace·로그로
> 실시간 서버와 같은 특징 코드를 미리 계산해 둔 파일을 모델 서버가 읽는다. 판정·원인 후보 계산은 실제 서버 코드 그대로다.

## 구성

| 파일 | 내용 |
|---|---|
| `calibration.json` | 경보 기준값. 고정 v2 탐지기 점수의 RE2-OB 학습 정상 window 95번째 백분위 (`calibrate.py`) |
| `replay/1/<windowEnd UTC epoch 초>.json` | 30초 구간 특징 파일 115개 (FEATURE_DIR 형식, namespace `sentrix`, 환경 ID 1) |
| `replay-cases.json` | 사례별 onset·removal·정상 기준 구간·생성/누락 구간과 누락 사유 |
| `export_replay.py` | 위 특징 파일 생성기 |

대시보드의 sentrix 환경 ID가 1이 아니면 `replay/1` 폴더 이름만 그 ID로 바꾼다.

## 사례

선택 규칙(결과를 보기 전에 정함): 적격 장애 run, onset 오프셋 600초 이상 중 오프셋이 가장 큰 run.

| | 장애 | 원인 | case_id | onset (KST) | removal (KST) | 장애 중 시각 = 대시보드 "발생 시각" (KST) | 장애 전 비교 시각 (KST) |
|---|---|---|---|---|---|---|---|
| a | network_delay | frontend → productcatalogservice | lv1_linux-v1-delay-front-product-r02 | 2026-10-24 01:26:12 | 01:31:10 | 2026-10-24 01:28:10 | 2026-10-24 01:25:10 |
| b | pod_failure | paymentservice | lv1_linux-v1-pod-paymentservice-r02 | 2026-10-27 21:24:57 | 21:29:46 | 2026-10-27 21:26:50 | 2026-10-27 21:23:50 |
| c | cpu_saturation | recommendationservice | lv1_linux-v1-cpu-recommendationservice-r03 | 2026-10-29 12:01:41 | 12:06:40 | 2026-10-29 12:03:40 | 2026-10-29 12:00:40 |
| d | packet_loss | recommendationservice → productcatalogservice | lv1_linux-v1-loss-recommendation-product-r02 | 2026-10-31 07:18:22 | 07:23:19 | 2026-10-31 07:20:20 | 2026-10-31 07:17:20 |

- 장애 중 시각 = onset+120초를 10초로 내림한 시각, 장애 전 = onset−60초를 10초로 내림. 분석 구간은 그 시각부터 30초
  (`windowStart` = 표의 시각, `windowEnd` = +30초).
- 원본 데이터 시각이 2026-10이므로 대시보드에서 그 날짜·시각을 직접 입력한다.

## 실행

```sh
cd sentrix-model-server
export SENTRIX_FEATURE_DIR=demo/replay
export SENTRIX_CALIBRATION_FILE=demo/calibration.json
.venv/bin/uvicorn app:app --host 127.0.0.1 --port 8000
curl -s 127.0.0.1:8000/health   # automaticDetection = CALIBRATED_TWO_WINDOW
```

`/v1/analyses`는 `<windowEnd>.json`과 `<windowEnd−10>.json`을 읽어 두 구간 모두 문턱 초과면 ANOMALY다.
파일이 없으면 `ABSTAIN / FEATURE_INPUT_UNAVAILABLE`, 앞 구간 파일만 없으면 `ABSTAIN / PREVIOUS_WINDOW_UNAVAILABLE`.

## 특징 파일 생성 방법 (`export_replay.py`)

dataset 저장소(wt-dataset) venv에서 실행한다. sentrix-features는 `pip install --no-deps -e ../sentrix-features`로 넣었다.

```sh
../wt-dataset/.venv/bin/python demo/export_replay.py --dataset-repo ../wt-dataset --out demo/replay
```

- 입력: run의 canonical metrics/traces/logs를 `features/adapters/linux_v1.py` 로더로 읽음. 11개 후보 서비스만 사용.
- 계산: `sentrix_features.prepare_metric_window` + `finish_window(return_edges=True)` (실시간 서버와 같은 코드).
  패키지의 frozen compute.py는 import 경로를 빼면 학습 compute.py(sha256 1661a9f1…cb34)와 내용이 같다.
- 정상 기준 구간: `[ceil10(run_start+180), E0−30)`, E0 = ceil10(onset−120). 요청한 `[run_start+180, onset−120)`보다
  30초 일찍 끝난다. `prepare_metric_window`가 기준 구간 끝 ≤ 분석 구간 시작을 요구해서, 첫 구간 [E0−30, E0)에 맞췄다.
  기준 구간 길이 340~400초.
- 생성 구간: windowEnd E = E0 … floor10(removal+60), 10초 간격, 각 [E−30, E).
- 지표 5초 격자는 UTC 5초 배수에 맞췄다(실시간 Prometheus 조회와 같음). 결측 허용 지점(NaN)은 표본에서 뺐다.
- 특징 코드가 거부한 구간은 파일을 만들지 않았다(`replay-cases.json`의 `skipped`). 생성 115 / 누락 75이며
  누락 사유는 모두 `INSUFFICIENT_METRIC_SAMPLES`(대상 30초 안에 표본 1~3개인 신호). 대부분 `net_drop_pkts` 3개,
  사례 b는 Pod 중단 중 paymentservice CPU 표본 부족이 더해진다. 실시간 서버도 같은 경우 판정을 보류한다.

## 알려진 사항

- 기준값 입력 표(RE2-OB detection.parquet, sha256 f41ae001…459e)는 Linux에서 재생성한 표로, 고정 기록의 해시
  (c9b9ca43…ffe)와 다르다. 실수 표현 수준의 차이이며 재현 확인(하이퍼파라미터·내부 점수 일치)을 통과했다
  (sentrix-collection `docs/LINUX-V1-EVAL.md` 1·3절).
- 기준값 8.27e-6은 RE2-OB 정상 구간 기준이다. linux-v1 재생에서는 장애 전 구간도 이 값보다 높게 나와 ANOMALY가 나온다
  (아래 검증). 고정 규칙이므로 바꾸지 않았다.
- 실시간 30초 구간 판정이며 논문의 case 단위 평가(장애 후 60~300초 평균)와 같은 성능을 보장하지 않는다.

## 검증 결과 (2026-11-23, 결과를 보고 규칙·문턱을 바꾸지 않음)

| | 시각 | decision | score | 원인 후보 상위 3 |
|---|---|---|---|---|
| a | 장애 중 01:28:10 | ANOMALY | 1.000 | EDGE frontend→productcatalogservice (1.00), EDGE frontend→recommendationservice (0.88), NODE recommendationservice (0.83) |
| a | 장애 전 01:25:10 | ANOMALY | 3.1e-4 | NODE adservice, cartservice, checkoutservice (모두 0.0002) |
| b | 장애 중 21:26:50 | ABSTAIN (FEATURE_INPUT_UNAVAILABLE) | – | – |
| b | 장애 전 21:23:50 | ANOMALY | 4.5e-4 | EDGE frontend→checkoutservice (1.00), EDGE checkoutservice→paymentservice (0.88), NODE redis-cart (0.20) |
| c | 장애 중 12:03:40 | ANOMALY | 1.000 | EDGE recommendationservice→productcatalogservice (1.00), EDGE frontend→recommendationservice (0.88), NODE recommendationservice (1.00) |
| c | 장애 전 12:00:40 | ABSTAIN (FEATURE_INPUT_UNAVAILABLE) | – | – |
| d | 장애 중 07:20:20 | ABSTAIN (PREVIOUS_WINDOW_UNAVAILABLE) | 0.997 | – |
| d | 장애 전 07:17:20 | ABSTAIN (PREVIOUS_WINDOW_UNAVAILABLE) | 0.903 | – |

## 보완 계획 (2026-11-23, 결과를 보기 전에 기록 · 사후·시연용)

원인: RE2-OB 기준값(8.27e-06)이 linux-v1 평소 점수(약 3e-4)보다 훨씬 낮아 장애 전에도 ANOMALY.
모델·특징·2개 연속 규칙·95번째 백분위는 그대로 두고 **문턱만** 시연 환경(linux-v1) 정상 데이터로 다시 정한다.
이 문턱은 보고하는 결과가 아니며 B 방식 결과와 별개다. 아래 규칙은 이 결과를 보고 바꾸지 않는다.

### 환경 보정 기준값 (`calibrate_env.py` → `calibration-linuxv1.json`)
- 입력: linux-v1-v0 `detection.parquet` 중 대조(control) run의 행만. 장애 run은 장애 전 구간을 포함해 전부 제외.
- 대조 run 식별: `meta_kind == 'control'`, cases.parquet의 `kind == 'control'` run 목록과 일치해야 함.
- 대조 run의 모든 행(normal·sham_active·recovered)의 탐지 점수 95번째 백분위. run 목록과 그 sha256을 기록.
- `calibrate.py`의 기본 동작과 `calibration.json`은 바꾸지 않는다.

### 시연 시각 규칙 (`select_times.py`, 특징 파일 존재 여부만 사용)
- 장애 중: onset+60 ≤ windowEnd ≤ removal에서 그 구간과 10초 앞 구간 파일이 모두 있는 **첫** windowEnd.
- 장애 전: windowEnd ≤ onset−30에서 두 파일이 모두 있는 **마지막** windowEnd.
- 대시보드 "발생 시각" = windowStart = windowEnd−30 (KST).
- (b) paymentservice Pod run에 장애 중 시각이 없으면 적격 pod_failure checkoutservice run 중 onset 오프셋이 가장 큰 run
  (lv1_linux-v1-pod-checkoutservice-r03)으로 교체하고 `export_replay.py`로 파일을 만든다.
- 검증: `SENTRIX_FEATURE_DIR=demo/replay`, `SENTRIX_CALIBRATION_FILE=demo/calibration-linuxv1.json`으로 두 시각과
  전체 시간대(windowEnd onset−120 ~ removal+60)의 decision을 기록한다. 장애 전이 ANOMALY여도 그대로 보고한다.
