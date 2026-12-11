# SentriX Model Server

[SentriX 전체 소개](https://github.com/seNNTRIX) · [시스템 아키텍처](https://github.com/seNNTRIX/.github/blob/main/docs/architecture.md) · [검증 결과](https://github.com/seNNTRIX/.github/blob/main/docs/validation.md)

관측 저장소에서 데이터를 읽어 이상 여부와 원인 후보를 계산하는 FastAPI 서버입니다. 고정한 LightGBM·Random Forest를 로드하고, 데이터 품질과 운영 증상을 확인한 뒤 Core에 판정·후보·근거를 반환합니다.

## 온라인 분석 구조

```mermaid
flowchart LR
  C[Core 분석 작업] --> A[FastAPI]
  A --> T[Telemetry 조회]
  P[Prometheus / Loki / Tempo] --> T
  T --> F[sentrix-features]
  B[정상 기준선] --> F
  F --> D[LightGBM 탐지]
  D --> R[운영 증상과 후보 유형 선택]
  R --> N[RF 서비스 후보]
  R --> E[규칙 기반 경로 후보]
  N & E --> O[판정·근거 응답]
  O --> C
```

`observed-path-v2` 운영 분기는 가용성 상실과 CPU 포화를 먼저 확인합니다. 다음으로 같은 호출의 수신 처리 외 지연을 검사해 경로 분석 여부를 정합니다. 프론트가 아니라 이 서버가 선택한 유형의 후보를 반환합니다. 기존 고정 모델과 과거 버전용 분기도 코드에 보존되어 있습니다.

## 실행

Python 3.11과 형제 경로의 `sentrix-ml`, `sentrix-features`가 필요합니다.

```sh
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn app:app --host 127.0.0.1 --port 8000
```

macOS에서는 LightGBM 실행에 `libomp`가 필요합니다. 기본 모델 위치는 `../sentrix-ml/experiments/20261028-re2ob-v2-freeze`이며 `SENTRIX_MODEL_DIR`로 바꿀 수 있습니다. 모델 디렉터리에는 `frozen.json`이 있어야 합니다. 서버는 해시·패키지 버전·특징 순서를 검사하고 불일치하면 기동을 거부합니다.

위 명령은 모델 로드까지의 최소 실행입니다. 자동 탐지에는 정상 기준선, 임계값, 관측 저장소 설정을 추가해야 합니다.

## 실시간 연결

1. [`telemetry.example.json`](telemetry.example.json)을 복사해 환경·namespace·저장소 주소를 설정합니다.
2. 실제 정상 요청과 서비스 가용성을 확인한 과거 구간을 기준선으로 지정합니다. 예제 시각을 그대로 승인하지 않습니다.
3. 정상 구간 점수로 임계값 파일을 준비합니다. `calibrate.py`는 학습 정상 창의 점수 95번째 백분위로 기본 모델의 기준값을 생성합니다. 운영 환경용 보정 도구는 `demo/`에 있으며 별도 정상·장애 실행으로 검증해야 합니다.
4. 다음 설정으로 실행하고 `/health`에서 모델 버전과 `automaticDetection`을 확인합니다.

```sh
export SENTRIX_TELEMETRY_CONFIG=/absolute/path/telemetry.json
export SENTRIX_CALIBRATION_FILE=/absolute/path/calibration.json
.venv/bin/uvicorn app:app --host 127.0.0.1 --port 8000
```

정상 기준선은 특징 계산에, 보정 임계값은 탐지기 출력에 사용합니다. 서로 바꿔 쓰지 않습니다. Core의 분석 제한 시간은 온라인 조회 예산을 고려해 60초로 설정합니다.

## API

| 경로 | 역할 |
|---|---|
| `GET /health` | 모델 로드·보정 상태, 환경별 유효 버전 |
| `GET /v1/schema` | 순서가 고정된 ranking 18개·detection 58개 특징 |
| `POST /v1/score` | 계산 완료한 특징으로 추론. 단독 요청은 운영 이상 판정을 확정하지 않음 |
| `POST /v1/analyses` | 원본 조회·연속 창 분석·후보와 근거 반환 |

전체 요청 형식은 실행 후 `/docs`에서 확인합니다. 화면용 RED 지표를 모델 입력 특징 대신 넣으면 안 됩니다. 서비스명은 결과 연결용 메타데이터이며 RF 입력 열이 아닙니다.

| 결과 | 의미 |
|---|---|
| `ANOMALY` | 해당 버전의 연속 점수·운영 조건을 만족한 이상 |
| `NORMAL` | 유효한 관측에서 이상 조건을 충족하지 않음 |
| `ABSTAIN` | 표본 부족, 조회 실패, 기준선·보정 미준비 등으로 판단 불가 |

분석은 10초 간격으로 겹치는 30초 창 두 개를 사용합니다. 원본 조회 상한이나 부분 검색을 감추고 정상으로 처리하지 않습니다. `SENTRIX_FEATURE_DIR`가 설정되면 준비된 특징 파일 입력이 온라인 조회보다 우선하므로 실시간 실행 시 확인해야 합니다.

## 점수와 순위

서비스 후보의 RF 점수와 호출 경로의 규칙 점수는 의미가 다릅니다. 가용 Pod 상실 등 직접 근거가 있으면 낮은 RF 점수의 서비스가 먼저 표시될 수 있으며 그 이유를 응답에 포함합니다. 경로는 수신 처리 외 지연 증가와 통계 점수로 순서를 정합니다. 상세 구현은 [`rca.py`](rca.py), [`operational.py`](operational.py), [`telemetry.py`](telemetry.py)를 참고합니다.

## 로그 의미 분석

[`log_semantics.py`](log_semantics.py)는 변동값을 정리한 문장과 정상 로그의 MiniLM 임베딩을 비교합니다. 추가 의존성은 `requirements-logs.txt`, 모델 검증·준비는 `minilm_snapshot.py`를 사용합니다. 로컬 모델 위치는 `SENTRIX_MINILM_PATH`로 지정합니다. 미설치·로딩·조회 실패를 정상 분포로 대체하지 않습니다.

이 기능은 운영자의 원문 확인을 돕는 별도 분석입니다. 임베딩 좌표만으로 자동 RCA를 수행하거나 탐지 정확도가 개선됐다고 주장하지 않습니다.

## 검증과 범위

```sh
.venv/bin/python -m unittest discover -s tests
```

테스트는 실제 고정 estimator와의 추론값 일치, 입력 품질, 후보 분기, 가용성·경로 근거, 로그 의미 분석을 검사합니다. 단위 테스트의 합성 입력과 실제 장애 주입 평가는 구분합니다. 모델 원본 manifest와 실행 환경의 NumPy 버전 차이는 기존 재현 기록에 남아 있으며 estimator 버전과 입력별 결과를 따로 검증합니다.

인증 없는 내부 분석 서버입니다. 신뢰하는 모델 파일만 로드하고, 모델 API와 관측 저장소를 공개 인터넷에 직접 노출하지 않습니다. 정상 기준선과 모델의 적용 범위를 벗어난 환경은 재검증이 필요합니다.

세부 실행 설정과 단계별 변경 기록은 [이전 구현 기록](docs/IMPLEMENTATION-HISTORY.md)에 보존했습니다.
