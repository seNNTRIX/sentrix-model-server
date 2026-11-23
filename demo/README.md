# 시연: 저장된 실험 재생

> **표기: "저장된 실험 재생"** — 실시간 수집이 아니다. linux-v1 실험(2026-10)에서 기록한 원본 지표·trace·로그로
> 실시간 서버와 같은 특징 코드를 미리 계산해 둔 파일을 모델 서버가 읽는다. 판정·원인 후보 계산은 실제 서버 코드 그대로다.

## 실시간 시연 (로컬 k3d, Windows WSL2 / Mac)

> **표기: "실시간 수집 · 시연용 환경 보정 문턱"** — 로컬 클러스터에서 지금 수집되는 지표·trace·로그로 판정한다.
> 모델은 B 방식 fold 2 모델(`demo/model-b-fold2`) 그대로다. 학습 환경과 다른 클러스터는 평소 상태부터 점수가 달라서,
> 문턱만 **그 클러스터의 정상 구간**으로 다시 정한다(`demo/calibrate_live.py`, 95번째 백분위 · 2개 연속 규칙은 같음).
> 이 문턱은 사후·시연용이며 보고하는 결과가 아니다.

순서 (부하는 계속 켜 둔다. 장애는 마지막 단계에서만 넣는다):

| 단계 | 시간 | 할 일 |
|---|---|---|
| 1 | 3분 | 부하 시작 후 안정화 대기 |
| 2 | 10분 | **정상 기준 구간**: `telemetry.json`의 `baselineStart/End`(5~10분)로 승인(`baselineApproved: true`) → `prepare_baseline.py telemetry.json 1 baseline.json` → `baselineFile` 지정 |
| 3 | 10분 | **문턱 구간**: 기준 구간이 끝난 뒤의 정상 10분. 끝나면 `demo/calibrate_live.py telemetry.json 1 demo/model-b-fold2 <시작Z> <끝Z> demo/calibration-live.json` (30구간 이상 계산돼야 함) |
| 4 | – | 모델 서버 재시작: `SENTRIX_MODEL_DIR=demo/model-b-fold2`, `SENTRIX_TELEMETRY_CONFIG=telemetry.json`, `SENTRIX_CALIBRATION_FILE=demo/calibration-live.json` (`SENTRIX_FEATURE_DIR`는 설정하지 않음) |
| 5 | – | core: `SENTRIX_ANALYSIS_MODEL_VERSION=linuxv1-b-fold2`, `SENTRIX_ANALYSIS_TIMEOUT_SECONDS=60` |
| 6 | – | 시연: 대시보드 장애 기록 → "최근 30초 분석"(정상) → Chaos Mesh로 CPU 과부하 또는 Pod 장애 주입 → 60~90초 뒤 "최근 30초 분석"(이상 + 원인 후보) → 장애 제거 |

- 노트북을 재부팅하거나 클러스터를 다시 띄우면 2~3단계를 다시 한다(약 25분). 졸전 당일 아침에 한다.
- `telemetry.json`, `baseline.json`, `calibration-live.json`은 로컬 주소·실시간 데이터라 저장소에 올리지 않는다.
- 결과를 보고 문턱·규칙을 바꾸지 않는다. 시간 초과나 표본 부족이면 판정 보류(ABSTAIN)가 정상 동작이다.
  실시간이 불안정하면 위 "주 시연"(저장된 실험 재생)으로 바꾼다.

## 주 시연: B 방식 fold 2 모델 (2026-11-23)

> **표기: "B 방식 fold 2 모델 · 반복 2 사례는 학습에 쓰지 않음 · 저장된 실험 재생"**
> 모델은 linux-v1 평가의 주 결과(Method B)에서 반복 2를 평가할 때 쓴 모델 그대로다(학습 = RE2-OB 90 + linux-v1 반복 1·3).
> 시연 사례 4개는 모두 반복 2 run이라 학습에 들어가지 않았다. 방법·하이퍼파라미터는 바꾸지 않았다.
> 규칙은 결과를 보기 전에 기록했다(아래 "B fold 2 시연 계획"). 결과를 보고 규칙을 바꾸지 않았다.

| 파일 | 내용 |
|---|---|
| `model-b-fold2/frozen.json` · `models/` | Method B fold 2 모델 (modelVersion `linuxv1-b-fold2`). RF 순위 모델(학습 64,537행, sha256 df66f070…) · LightGBM 탐지 모델(학습 17,414행, sha256 418aa26e…). wt-dataset `evaluation/export_b_fold_model.py --fold 2`로 저장, checks 3개(threshold, fold_avg5_rf18 = 0.975, saved_detector_matches) 모두 통과. scikit-learn 1.5.2 · lightgbm 4.5.0 |
| `model-b-fold2/calibration.json` | 문턱 **0.0033313** = 그 fold 학습 정상 구간 11,081개 점수의 95번째 백분위 (B 규칙). 정상 점수 중앙값 5.6e-05 / p90 1.2e-03 / p99 1.5e-02 |
| `demo-times-b-fold2.json` | 시연 시각 (`select_times.py … 30`, 30초 경계 windowEnd만 후보) |
| `replay/1/` | 특징 파일 150개 = 기존 115 + (c) currencyservice-r02-a2 35 (기준 구간 `[run_start+150 올림, E0−30)` = 300초, 누락 13구간 모두 `INSUFFICIENT_METRIC_SAMPLES`) |

### 사례와 결과 (문턱 0.0033313, 대시보드 입력 시각 KST, ★ = 실제 원인)

입력 시각은 30초 경계라 core가 분석하는 구간(입력 시각 ~ +30초)과 같다. "onset 기준"은 그 구간 시작 − onset.

| | 장애 · 실제 원인 | case_id | 시각 | 입력할 발생 시각 (KST) | onset 기준 | decision | score | 원인 후보 상위 3 |
|---|---|---|---|---|---|---|---|---|
| a | network_delay · frontend→productcatalogservice | lv1_linux-v1-delay-front-product-r02 | 장애 중 | 2026-10-24 01:27:00 | +47초 | **ANOMALY** | 0.99981 | ★EDGE frontend→productcatalogservice (1.00), EDGE frontend→recommendationservice (0.81), NODE productcatalogservice (0.16) |
| a | | | 장애 전 | 2026-10-24 01:25:00 | −73초 | NORMAL | 1.1e-04 | – |
| b | pod_failure · paymentservice | lv1_linux-v1-pod-paymentservice-r02 | 장애 중 | 2026-10-27 21:25:30 | +33초 | **ANOMALY** | 0.99336 | EDGE frontend→checkoutservice (1.00), EDGE checkoutservice→productcatalogservice (0.83), ★NODE paymentservice (0.24) |
| b | | | 장애 전 | 없음 | – | – | – | 규칙상 후보 없음 (onset−30 이전 30초 경계 windowEnd 중 앞 구간 파일까지 있는 구간 없음) |
| c | cpu_saturation · currencyservice | lv1_linux-v1-cpu-currencyservice-r02-a2 | 장애 중 | 2026-10-28 14:22:30 | +93초 | **ANOMALY** | 0.99990 | EDGE frontend→currencyservice (1.00), EDGE frontend→checkoutservice (0.88), ★NODE currencyservice (0.49) |
| c | | | 장애 전 | 2026-10-28 14:19:30 | −87초 | NORMAL | 1.6e-04 | – |
| d | packet_loss · recommendationservice→productcatalogservice | lv1_linux-v1-loss-recommendation-product-r02 | 장애 중 | 2026-10-31 07:20:30 | +127초 | NORMAL | 2.0e-03 | 문턱 미만, 탐지되지 않은 사례 |
| d | | | 장애 전 | 2026-10-31 07:17:00 | −83초 | NORMAL | 7.4e-05 | – |

(b)(c)의 화면 순서는 서버 표시 규칙(호출 경로 변화가 뚜렷하면 경로 후보 먼저)에 따른다. (b)의 장애 전 비교는
같은 run에서 규칙에 맞는 시각이 없어 보여 주지 않는다(규칙을 바꾸지 않음).

전체 시간대 (windowEnd = 30초 경계, ceil30(onset−120) ~ floor30(removal+60); N = NORMAL, A = ANOMALY, - = 보류):

| | onset 전 (windowEnd ≤ onset) | onset 후 |
|---|---|---|
| a | `N-N-` | `--A-A--A---N` |
| b | `----` | `-AAAA-------` |
| c | `-NN-` | `-A--A--AA-AN` |
| d | `-NNN` | `-----N-N--N-` |

장애 전 구간은 모두 NORMAL 또는 보류(ANOMALY 0회). (d)는 장애 중에도 ANOMALY가 없다. 보류는 그 구간이나 10초 앞 구간의
특징 파일이 없는 경우(`FEATURE_INPUT_UNAVAILABLE` / `PREVIOUS_WINDOW_UNAVAILABLE`)다. 실시간 30초 구간 판정이며
논문의 case 단위 평가(장애 후 60~300초 평균)와 같은 성능을 보장하지 않는다.

### 실행 (주 시연)

```sh
cd sentrix-model-server
export SENTRIX_MODEL_DIR=demo/model-b-fold2
export SENTRIX_FEATURE_DIR=demo/replay
export SENTRIX_CALIBRATION_FILE=demo/model-b-fold2/calibration.json
.venv/bin/uvicorn app:app --host 127.0.0.1 --port 8000
curl -s 127.0.0.1:8000/health   # modelVersion = linuxv1-b-fold2, threshold = 0.0033313...
```

core는 `SENTRIX_ANALYSIS_MODEL_VERSION=linuxv1-b-fold2`로 실행한다(요청 modelVersion이 다르면 모델 서버가 409를 준다).
노트북 시간대는 KST여야 한다. 모델 서버의 scikit-learn·lightgbm 버전이 frozen.json과 다르면 로드를 거부한다.

다시 만들 때 (wt-dataset 폴더, wt-dataset venv):

```sh
python -m evaluation.export_b_fold_model --fold 2 --re2ob data/features/re2ob-v0 --features data/features/linux-v1-v0 \
  --results experiments/20261123-linux-v1-eval-b/results.json --out ../sentrix-model-server/demo/model-b-fold2
cd ../sentrix-model-server
../wt-dataset/.venv/bin/python demo/export_replay.py --dataset-repo ../wt-dataset --out demo/replay \
  --model-dir demo/model-b-fold2 --manifest c-new.json lv1_linux-v1-cpu-currencyservice-r02-a2   # 나온 사례를 replay-cases.json에 병합
python3 demo/select_times.py demo/replay-cases.json demo/replay/1 demo/demo-times-b-fold2.json 30 \
  lv1_linux-v1-delay-front-product-r02,lv1_linux-v1-pod-paymentservice-r02,lv1_linux-v1-cpu-currencyservice-r02-a2,lv1_linux-v1-loss-recommendation-product-r02
```

`replay-cases.json`에는 대안 시연의 (c) cpu-recommendationservice-r03도 남아 있다(B fold 2 시연에서는 쓰지 않음, 반복 3이라 학습에 포함).

---

# 대안: 동결 모델 + 시연용 기준값 (`calibration-linuxv1.json`)

아래는 이전 시연 구성이다. 동결 v2 모델(RE2-OB 학습)에 linux-v1 대조 run으로 사후 보정한 문턱을 쓴다. 지우지 않고 대안으로 남긴다.
특징 파일 수(115)와 사례 표는 그 당시 기준이다.

## 구성

| 파일 | 내용 |
|---|---|
| `calibration-linuxv1.json` | **시연용 경보 기준값** (사후·시연용). linux-v1 대조 run 69개 6,399구간 점수의 95번째 백분위 (`calibrate_env.py`) |
| `calibration.json` | 동결 기준값. RE2-OB 학습 정상 구간 3,600개의 95번째 백분위 (`calibrate.py`, 변경 없음) |
| `replay/1/<windowEnd UTC epoch 초>.json` | 30초 구간 특징 파일 115개 (FEATURE_DIR 형식, namespace `sentrix`, 환경 ID 1) |
| `replay-cases.json` | 사례별 onset·removal·정상 기준 구간·생성/누락 구간과 누락 사유 |
| `demo-times.json` | 시연 시각 (`select_times.py`, 아래 규칙) |
| `export_replay.py` · `calibrate_env.py` · `select_times.py` | 특징 파일 생성 · 환경 기준값 · 시각 선택 |

대시보드의 sentrix 환경 ID가 1이 아니면 `replay/1` 폴더 이름만 그 ID로 바꾼다.

## 두 기준값

| | 동결 (`calibration.json`) | 시연용 (`calibration-linuxv1.json`) |
|---|---|---|
| 정상 구간 | RE2-OB 학습 정상 3,600 | linux-v1 대조 run 69개 전체 6,399 (normal 620 · sham_active 1,452 · recovered 4,327) |
| 문턱 (95번째 백분위) | 8.27e-06 | 0.99968 |
| 정상 점수 중앙값 / p90 / p99 | 3.3e-07 / 3.1e-06 / 4.4e-05 | 4.3e-04 / 0.994 / 0.99999 |

동결 모델은 RE2-OB 환경에서 학습했으므로 새 환경에서는 정상 데이터로 문턱을 다시 정했다. **사후·시연용이며 보고하는
결과가 아니고 B 방식 결과와 별개다.** 모델·특징·95번째 백분위·2개 연속 규칙은 같고 문턱만 다르다.
대조 run 목록과 sha256(48565fc4…3842)은 `calibration-linuxv1.json`에 있다.
대조 run 구간의 10% 이상이 0.99 이상 점수를 받아 문턱이 1에 가깝다. 그래서 점수가 매우 높은 장애만 경보가 된다.

## 사례와 대시보드 입력 시각 (KST)

사례 선택 규칙(결과를 보기 전에 정함): 적격 장애 run, onset 오프셋 600초 이상 중 오프셋이 가장 큰 run.
시각은 아래 "시연 시각 규칙"으로 정했고, 대시보드 "발생 시각" = 분석 구간 시작(windowStart), 구간은 30초.

| | 장애 | 실제 원인 | case_id | onset | removal | **장애 중 발생 시각** | **장애 전 비교 시각** |
|---|---|---|---|---|---|---|---|
| a | network_delay | frontend → productcatalogservice | lv1_linux-v1-delay-front-product-r02 | 2026-10-24 01:26:12 | 01:31:10 | 2026-10-24 01:27:00 | 2026-10-24 01:25:10 |
| b | pod_failure | paymentservice | lv1_linux-v1-pod-paymentservice-r02 | 2026-10-27 21:24:57 | 21:29:46 | 2026-10-27 21:25:30 | 2026-10-27 21:23:50 |
| c | cpu_saturation | recommendationservice | lv1_linux-v1-cpu-recommendationservice-r03 | 2026-10-29 12:01:41 | 12:06:40 | 2026-10-29 12:02:20 | 2026-10-29 12:00:30 |
| d | packet_loss | recommendationservice → productcatalogservice | lv1_linux-v1-loss-recommendation-product-r02 | 2026-10-31 07:18:22 | 07:23:19 | 2026-10-31 07:19:40 | 2026-10-31 07:17:00 |

(b)는 장애 중 시각이 있어 checkoutservice run으로 교체하지 않았다.

### 대시보드에 실제로 입력할 시각 (30초 정렬, 2026-11-23 추가)

core의 "발생 시점 분석"은 장애 기록의 발생 시각을 UTC 30초 경계로 내림한다(`AnalysisJobs.java`:
windowEnd = floor(occurredAt/30)·30 + 30). 그래서 위 표의 10초 단위 시각(01:25:10, 12:02:20)을 넣으면 core는
그 시각이 속한 30초 구간을 분석한다. 아래는 그 규칙으로 실제 분석되는 구간을 동일한 서버 코드
(`FrozenModels.decide`, 시연용 기준값)로 다시 계산한 결과다. 판정 규칙·문턱·시각 규칙은 바꾸지 않았고,
입력 시각을 core가 분석하는 30초 경계로 맞춘 것뿐이다. 노트북 시간대는 KST여야 한다.

| | 입력할 발생 시각 (KST) | core가 분석하는 구간 | decision | 원인 후보 상위 3 |
|---|---|---|---|---|
| a 장애 중 | 2026-10-24 01:27:00 | 01:27:00–01:27:30 (onset+77초) | ANOMALY | ★frontend→productcatalogservice, frontend→recommendationservice, recommendationservice |
| a 장애 전 | 2026-10-24 01:25:00 | 01:25:00–01:25:30 (onset−43초) | NORMAL (5.0e-4) | – |
| c 장애 중 | 2026-10-29 12:02:00 | 12:02:00–12:02:30 (onset+48초) | ANOMALY | recommendationservice→productcatalogservice, frontend→recommendationservice, ★recommendationservice |
| c 장애 전 | 2026-10-29 12:00:30 | 12:00:30–12:01:00 (onset−42초) | NORMAL (3.0e-4) | – |
| b 장애 중 | 2026-10-27 21:25:30 | 21:25:30–21:26:00 | NORMAL (3.0e-3) | 탐지되지 않은 사례 |
| d 장애 중 | 2026-10-31 07:21:30 | 07:21:30–07:22:00 | NORMAL (0.998, 문턱 0.99968 미만) | 탐지되지 않은 사례 |

같은 구간 안의 다른 시각(예: 01:27:12)은 같은 결과를 낸다. 구간 경계 바로 앞이나 파일이 없는 구간을 넣으면
`ABSTAIN`(FEATURE_INPUT_UNAVAILABLE / PREVIOUS_WINDOW_UNAVAILABLE)이 나온다.

## 실행

```sh
cd sentrix-model-server
export SENTRIX_FEATURE_DIR=demo/replay
export SENTRIX_CALIBRATION_FILE=demo/calibration-linuxv1.json   # 시연용 (동결 기준값은 demo/calibration.json)
.venv/bin/uvicorn app:app --host 127.0.0.1 --port 8000
curl -s 127.0.0.1:8000/health   # automaticDetection = CALIBRATED_TWO_WINDOW, threshold = 0.99968...
```

기준값과 시각을 다시 만들 때:

```sh
D=../wt-dataset/data/features/linux-v1-v0
.venv/bin/python demo/calibrate_env.py $D/detection.parquet $D/cases.parquet demo/calibration-linuxv1.json
python3 demo/select_times.py demo/replay-cases.json demo/replay/1 demo/demo-times.json
```

`/v1/analyses`는 `<windowEnd>.json`과 `<windowEnd−10>.json`을 읽어 두 구간 모두 문턱 초과면 ANOMALY다.
파일이 없으면 `ABSTAIN / FEATURE_INPUT_UNAVAILABLE`, 앞 구간 파일만 없으면 `ABSTAIN / PREVIOUS_WINDOW_UNAVAILABLE`.

## 검증 결과 (시연용 기준값 0.99968, 결과를 보고 문턱·규칙·시각 규칙을 바꾸지 않음)

| | 시각 | decision | score | 원인 후보 상위 3 (★ = 실제 원인) |
|---|---|---|---|---|
| a | 장애 중 01:27:00 | **ANOMALY** | 1.000 | ★EDGE frontend→productcatalogservice (1.00), EDGE frontend→recommendationservice (0.81), NODE recommendationservice (0.83) |
| a | 장애 전 01:25:10 | NORMAL | 3.1e-4 | – |
| b | 장애 중 21:25:30 | NORMAL | 3.0e-3 | – |
| b | 장애 전 21:23:50 | NORMAL | 4.5e-4 | – |
| c | 장애 중 12:02:20 | **ANOMALY** | 1.000 | EDGE recommendationservice→productcatalogservice (1.00), EDGE frontend→recommendationservice (0.88), ★NODE recommendationservice (1.00) |
| c | 장애 전 12:00:30 | NORMAL | 3.0e-4 | – |
| d | 장애 중 07:19:40 | NORMAL | 4.5e-4 | – |
| d | 장애 전 07:17:00 | NORMAL | 3.3e-4 | – |

전체 시간대 (windowEnd onset−120 ~ removal+60, 10초 간격; N = NORMAL, A = ANOMALY, - = 보류):

| | onset 전 | onset 후 |
|---|---|---|
| a | `-NN----NNN--` | `-------A---AAAAA------AAA----AA---NN` |
| b | `--N----NN---` | `-NNNNNN--NNNN------------N------N--` |
| c | `---NNNNN----` | `N--AAAAAA----AAAAAAA---------AAAAA--` |
| d | `-NNN--N--NN-` | `----------NN---N---NNN------NNNN---` |

(c)의 화면 순서는 서버 표시 규칙(호출 경로 변화가 뚜렷하면 경로 후보 먼저)에 따른다. 실시간 30초 구간 판정이며
논문의 case 단위 평가(장애 후 60~300초 평균)와 같은 성능을 보장하지 않는다.

## 특징 파일 생성 방법 (`export_replay.py`)

dataset 저장소(wt-dataset) venv에서 실행한다. sentrix-features는 `pip install --no-deps -e ../sentrix-features`로 넣었다.

```sh
../wt-dataset/.venv/bin/python demo/export_replay.py --dataset-repo ../wt-dataset --out demo/replay
```

- 입력: run의 canonical metrics/traces/logs를 `features/adapters/linux_v1.py` 로더로 읽음. 11개 후보 서비스만 사용.
- 계산: `sentrix_features.prepare_metric_window` + `finish_window(return_edges=True)` (실시간 서버와 같은 코드).
  패키지의 frozen compute.py는 import 경로를 빼면 학습 compute.py(sha256 1661a9f1…cb34)와 내용이 같다.
- 정상 기준 구간: `[ceil10(run_start+180), E0−30)`, E0 = ceil10(onset−120). `prepare_metric_window`가 기준 구간 끝 ≤
  분석 구간 시작을 요구해서 첫 구간 [E0−30, E0)에 맞췄다. 기준 구간 길이 340~400초.
- 생성 구간: windowEnd E = E0 … floor10(removal+60), 10초 간격, 각 [E−30, E).
- 지표 5초 격자는 UTC 5초 배수에 맞췄다(실시간 Prometheus 조회와 같음). 결측 허용 지점(NaN)은 표본에서 뺐다.
- 특징 코드가 거부한 구간은 파일을 만들지 않았다(`replay-cases.json`의 `skipped`). 생성 115 / 누락 75, 사유는 모두
  `INSUFFICIENT_METRIC_SAMPLES`(대상 30초 안에 표본 1~3개인 신호). 대부분 `net_drop_pkts` 3개, (b)는 Pod 중단 중
  paymentservice CPU 표본 부족이 더해진다. 실시간 서버도 같은 경우 판정을 보류한다.

## 알려진 사항

- 동결 기준값 입력 표(RE2-OB detection.parquet, sha256 f41ae001…459e)는 Linux에서 재생성한 표로 고정 기록 해시
  (c9b9ca43…ffe)와 다르다. 실수 표현 수준의 차이이며 재현 확인을 통과했다 (sentrix-collection `docs/LINUX-V1-EVAL.md` 1·3절).
- 동결 기준값(8.27e-06)으로 재생하면 모든 판정 구간이 ANOMALY였다(장애 전 포함, NORMAL 0회). 이것이 시연용 기준값을 만든 이유다.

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

# B fold 2 시연 계획 기록
## B fold 2 시연 계획 (2026-11-23, 결과를 보기 전에 기록)

졸업 전시 시연을 **B 방식(주 결과) fold 2 모델**로 바꾼다. 방법·하이퍼파라미터는 바꾸지 않는다.
아래 규칙은 결과를 보고 바꾸지 않는다.

### 모델
- Method B fold 2 모델: 학습 = RE2-OB 90 + linux-v1 반복 1·3 (반복 2는 학습에 쓰지 않음).
  wt-dataset `evaluation/export_b_fold_model.py --fold 2`로 저장 → `demo/model-b-fold2/` (modelVersion `linuxv1-b-fold2`).
- 문턱 = 그 fold 학습 정상 구간 점수의 95번째 백분위 (B 규칙 그대로, `demo/model-b-fold2/calibration.json`).
- 저장 시 checks 3개(threshold, fold_avg5_rf18, saved_detector_matches)가 모두 true이고
  versions가 scikit-learn 1.5.2 · lightgbm 4.5.0이어야 한다. 아니면 중단.

### 사례 (반복 2 run만)
| | 장애 | case_id | 비고 |
|---|---|---|---|
| a | network_delay | lv1_linux-v1-delay-front-product-r02 | 유지 |
| b | pod_failure | lv1_linux-v1-pod-paymentservice-r02 | 유지 |
| c | cpu_saturation | lv1_linux-v1-cpu-currencyservice-r02-a2 | 교체 (기존 r03은 학습 포함) |
| d | packet_loss | lv1_linux-v1-loss-recommendation-product-r02 | 유지 |

(c) 교체 규칙: 적격 cpu_saturation 반복 2 run 중 onset 오프셋 600초 이상에서 오프셋이 가장 큰 run.
후보는 currencyservice-r02-a2 (605.0초), recommendationservice-r02 (600.9초) → currencyservice-r02-a2.
특징 파일은 `export_replay.py`로 `demo/replay/1/`에 추가한다.

### 시각 규칙
기존 `select_times.py` 규칙(장애 중: onset+60 ≤ E ≤ removal의 첫 E, 장애 전: E ≤ onset−30의 마지막 E,
E와 E−10 파일이 모두 있어야 함)과 같되, core가 발생 시각을 30초 경계로 내림하므로
**windowEnd E가 30의 배수(UTC epoch 초)인 구간만** 후보로 한다. 대시보드 "발생 시각" = E−30 (KST).

### 기준 구간 규칙 보완 (2026-11-23, 결과를 보기 전에 기록)
(c) currencyservice-r02-a2는 onset 오프셋이 605초라 기존 규칙(기준 구간 `[ceil10(run_start+180), E0−30)`,
E0 = ceil10(onset−120))으로는 기준 구간이 270초다. `sentrix_features.prepare_metric_window`는 기준 구간 300초 이상을
요구하므로(실시간 서버와 같은 조건) 특징 파일을 만들 수 없다. recommendationservice-r02(600.9초)도 같다.
그래서 `export_replay.py`의 규칙을 다음과 같이 바꾼다 (이 run만의 예외가 아니라 규칙):

- 기준 구간 시작 = ceil10(run_start+180). 이렇게 해서 기준 구간이 300초 미만이면 ceil10(run_start+150)으로 당긴다.
  그래도 300초 미만이면 그 사례는 제외한다.
- 대가: run 시작 후 대기 시간이 180초에서 150초로 30초 줄어든다. 분석 구간·시각 규칙은 그대로다.
- (a)(b)(d)의 기존 파일은 기준 구간이 이미 300초 이상이라 규칙 변경의 영향이 없고 그대로 둔다.
  (c)는 이 규칙으로 기준 구간 `[ceil10(run_start+150), E0−30)` = 300초.

### 검증·보고
- 모델 서버: `SENTRIX_MODEL_DIR=demo/model-b-fold2`, `SENTRIX_FEATURE_DIR=demo/replay`,
  `SENTRIX_CALIBRATION_FILE=demo/model-b-fold2/calibration.json`, 요청 modelVersion `linuxv1-b-fold2`.
- 사례별 장애 중·장애 전 decision, score, 문턱, 원인 후보 상위 3과 전체 시간대 30초 경계 decision 줄.
- 결과가 NORMAL이거나 장애 전이 ANOMALY여도 그대로 보고하고 규칙을 바꾸지 않는다.
