# 이전 구현·실행 기록

이 문서는 README를 정리하기 전의 개발 기록을 보존한 자료입니다. 초기 미구현 설명과 이후 구현 기록이 함께 있으므로 현재 상태는 [README](../README.md)를 먼저 확인하세요. 과거 시점의 주소·포트·모델 버전은 현재 운영 설정을 의미하지 않습니다.

---

# SentriX 모델 서버

`sentrix-ml`에 고정된 실제 v2 Random Forest·LightGBM 아티팩트를 읽는 FastAPI 서버다.
모델 파일은 복제하지 않고 운영자가 지정한 로컬 모델 디렉터리에서 읽는다.
SHA-256, sklearn/LightGBM 버전, 모델과 manifest의 특징 순서를 검사하며 불일치하면 기동을 거부한다.

## 실행

Python 3.11을 사용한다. 먼저 `sentrix-ml`을 이 저장소의 형제 폴더에 clone한다.
macOS에서는 LightGBM 실행에 `brew install libomp`가 필요하다.

```sh
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn app:app --host 127.0.0.1 --port 8000
```

선택 설정 `SENTRIX_MODEL_DIR`은 `frozen.json`이 있는 폴더다.
기본값은 `../sentrix-ml/experiments/20261028-re2ob-v2-freeze`다.
신뢰하는 조직 모델만 로드한다. joblib은 실행 가능한 직렬화 파일이다.

| API | 기능 |
|---|---|
| GET /health | 실제 모델 로드 상태·버전과 온라인 기능 범위 |
| GET /v1/schema | 실제 모델에 필요한 순서 있는 ranking 18개·detection 58개 이름 |
| POST /v1/score | 계산 완료한 특징값으로 실제 두 모델 추론. 점수와 서비스 후보 반환 |
| POST /v1/analyses | Java 작업 계약 수신. 요청 구간과 10초 앞 구간 두 개를 계산해 경보 기준(2개 연속 초과)으로 ANOMALY/NORMAL 판정, ANOMALY면 원인 후보(서비스·호출 경로)와 근거 반환. 입력·기준값이 없으면 ABSTAIN |

## 입력과 출력 범위

모델 버전 `re2ob-v2-freeze`, 서빙 특징 식별자 `re2ob-v0-rel18-all58`.
특징 식별자는 이 서버에서 부여했으며 학습 코드의 원래 FEATURE_VERSION은 v0이다.
스키마 키는 `/v1/schema`가 제공하는 이름 집합과 정확히 일치해야 한다.
서비스명은 결과를 연결하기 위한 메타데이터이며 모델 입력 열에 넣지 않는다.
`/v1/score` 입력은 다음 구조다. 생략한 특징은 허용하지 않는다.

```json
{
  "featureSchemaVersion": "re2ob-v0-rel18-all58",
  "detection": {"실제 58개 특징명": 0.0},
  "nodes": {"frontend": {"실제 18개 특징명": 0.0}}
}
```

이는 형식 설명이며 실행 가능한 전체 입력 예제가 아니다. 특징값은 학습과 동일한
`sentrix-ml/features/compute.py` 계산 결과를 사용해야 한다. 화면 RED API 값은 호환 입력이 아니다.
Ranking의 명시적 null은 고정 모델의 `nan_fill=0.0`을 적용한다. detection의 null은 LightGBM 결측으로 전달한다.
특징 전체가 null인 입력은 거부한다. 숫자는 유한해야 하며 서비스명·절대시각은 특징으로 사용하지 않는다.

`/v1/score`는 실제 원인 서비스 점수와 탐지 점수를 반환하지만 `decision=UNDETERMINED`다.
운영 탐지는 정상 구간 점수의 95번째 백분위와 2개 연속 조건을 사용하므로 임의 0.5 임계값을 넣지 않는다.
장애 유형은 학습하지 않았고 Edge 규칙 점수도 이 서버 변경에 포함하지 않는다.
원인 후보 점수는 window 단위이며 논문의 case 단위 평가 지표와 다르다.

## Java 연결

Java의 `sentrix-analysis-v1-draft` 요청 8개 필드를 그대로 반환한다.
모델·특징 버전이 다르면409, 잘못된 UTC30초 구간은422다.
기본 메타데이터 요청에는 특징값이 없으므로
`ABSTAIN / FEATURE_INPUT_UNAVAILABLE / score=null / candidates=[]`를 반환한다.
Java는 이를 성공적으로 처리된 **판정 보류**로 저장하며 자동 장애로 만들지 않는다.

선택적으로 `SENTRIX_FEATURE_DIR`을 지정하면 다음 파일에서 준비된 특징을 읽는다.
`<dir>/<environmentId>/<windowEnd의 UTC epoch 초>.json`
파일은 최대1MiB이며 namespace·구간을 검증한다.

```json
{
  "namespace": "sentrix",
  "windowStart": "2026-11-22T06:00:00Z",
  "windowEnd": "2026-11-22T06:00:30Z",
  "features": {"featureSchemaVersion": "re2ob-v0-rel18-all58", "detection": {}, "nodes": {}}
}
```

빈 features는 실행 예시가 아니며 위 스키마대로 채워야 한다.
파일 생성기/실시간 관측 저장소 어댑터는 아직 없다. 특징 파일이 있으면 실제 탐지 점수는 계산하지만
운영 기준점·연속 구간 판정 구현 전까지 `ABSTAIN / CALIBRATION_AND_CONSECUTIVE_WINDOWS_REQUIRED`다.
원본 데이터·모델 점수·사례를 만들어 채우지 않는다.

## 검증과 남은 작업

`.venv/bin/python -m unittest discover -s tests`.
실제 frozen 아티팩트로 추론값을 직접 estimator 결과와 비교한다. 테스트의 합성 특징값은
서빙 계산 검증 전용이며 실제 장애 데이터 평가·RCA 정확도·실시간 수집 검증이 아니다.
고정 manifest의 numpy 버전2.5.4는 현재 설치 조합과 재현되지 않아 Python3.11/numpy1.26.4로 실행했다.
sklearn1.5.2·LightGBM4.5.0은 아티팩트와 일치하며 입력별 추론 결과 비교를 수행한다.

다음 작업은 정상 기준선 선정·온라인 원본조회·학습 feature 동등성·정상 구간 경보 기준값·연속 구간 상태 관리다.
인증 없는 로컬 개발 서버이므로 loopback으로 실행한다.


## 온라인 전용 조회 연결

공통 특징 패키지 구현을 추가했다. `sentrix-features`를 형제 경로에 clone한 뒤 requirements를 설치한다.
학습 특징 함수의 보존 사본으로 계산하며 ML 원본과 모든 특징값을 비교하는 테스트를 제공한다.
기존 FILE 입력과 함께 지원하되, FEATURE_DIR를 설정하면 파일 입력이 우선한다.

```sh
export SENTRIX_TELEMETRY_CONFIG=/absolute/path/telemetry.json
.venv/bin/uvicorn app:app --host 127.0.0.1 --port 8000
```

`telemetry.example.json`을 복사해 실제 환경·namespace·저장소 주소와 정상 기준 구간을 설정한다.
기준 구간은 운영자가 확인한 과거5~10분이며 baselineApproved=true가 필요하다.
예시 구간을 그대로 승인하면 안 된다. 분석 시각보다 뒤인 기준선은 거부한다.
같은 기준선을 재사용하려면 `.venv/bin/python prepare_baseline.py telemetry.json 1 /absolute/path/reference.json`으로 원본을 캡처한 뒤 환경 설정의 `baselineFile`에 그 절대 경로를 넣고 서버를 시작한다. 파일에는 관측 자료가 있으므로 접근이 제한된 위치에 보관한다. 서버가 환경·저장소·기준 시간과 행 시각을 확인한다. 대상 30초는 매 요청마다 세 저장소에서 조회한다.
설정은 서버 운영자 파일에서만 읽고 API 요청으로 저장소 URL을 받지 않는다.

- Prometheus 전용 query_range:5초 격자, 원본 최근5초 시각 조건,60초 counter rate,
  CPU/limit·memory/limit와 수신·송신·drop 패킷 rate. Pod→ReplicaSet→Deployment 소유 관계로 서비스 식별.
- 기준·대상 구간의 지표 품질을 먼저 검사한다. 표본 부족이 확인되면 Tempo와 Loki에 조회를 보내기 전에 분석을 보류한다.
- Tempo:namespace TraceQL 검색 후 실제 trace상세를 조회해 부모를 trace내 ID로 연결한다.
  환경 설정에 선택 항목 `httpEntryService`를 지정하면 해당 서비스의 HTTP 서버 span이 있는 trace를 검색하고, 그 trace의 전체 서비스 호출을 읽는다. HTTP 상태 점검 요청도 포함된다. 생략하면 namespace 전체를 검색한다. 부모가 없는 비root span·부분검색·검색 상한 도달은 판정 보류한다. duration을 초로 변환한다.
- Loki:baseline·현재 구간의 원본 로그를 조회하고 학습과 같은 level/error 규칙을 사용한다.
  구조화된 level 또는 Loki detected_level을 확인한다. 심각도를 모르는 줄도 발생 건수에 포함하고 해당 서비스·창의 오류율은 결측으로 전달한다. 5000건 상한 도달은 판정 보류한다.
- HTTP redirect 금지, 응답4MiB/요청8초, 분석 조회 budget45초, trace검색당200개·전체500개trace·상세당5000span·분석당50000span,
  동시상세조회4개. 검색 상한 또는 부분검색이면 최소15초 구간까지 분할 조회하며 검색 요청은 최대16회다. 최대45초 부근에 이미 진행 중인 조회는8초 이내 추가 대기할 수 있다.
  Java timeout을60초로 설정한다. 상한 도달 시 부분 데이터를 정상 특징으로 사용하지 않는다.
- 조회 실패 시 서버 로그에서 분석 작업 ID(job)로 저장소(provider), 요청 종류(operation), HTTP 상태 또는 전송 오류 종류를 확인할 수 있다. 검색식·주소·trace ID·원문 응답은 기록하지 않는다.
  HTTP 실패 시 기존 API 사유는 `TELEMETRY_UPSTREAM_ERROR`다. 4MiB 초과는 `TELEMETRY_QUERY_LIMIT`, 전체 시간 초과를 확인한 경우는 `TELEMETRY_BUDGET_EXCEEDED`로 구분한다. 전송 시간 초과·일시적인 연결 오류는 8초 이상 예산이 남았을 때 동일한 GET을 한 번 재시도한다. 트레이스 상세 요청 하나가 실패하면 아직 시작하지 않은 상세 조회를 취소한다.
- 대상 지표 표본 부족 시 서버 로그에 작업 ID·구간 종료와 서비스별 해당 신호의 표본 수를 남긴다. 예를 들어 `frontend/cpu_cores=2`에 해당하는 기록은 이 구간의 CPU 표본이 2개였다는 뜻이다. 대상 지표 전체가 비면 `no_target_samples`로 남긴다. 결과 API 사유는 `INSUFFICIENT_METRIC_SAMPLES`다.
- 원본 저장소 쿼리 성공은 전체 계측 완전성의 보장이 아니다. 비계측 서비스·로그 누락 등은 결측으로 남는다.
- 온라인 준비가 성공하면 실제 모델 점수를 계산한다. 경보 기준값·2개 연속 구간 상태 관리가 남아
  decision은 여전히 ABSTAIN/CALIBRATION_AND_CONSECUTIVE_WINDOWS_REQUIRED다.
- query 오류·부족한 표본·미확인 기준선은 구체적 사유의 ABSTAIN이다. Java는 이 응답을 저장한다.

단위·계약 테스트는 실제 온라인 데이터의 RCA 정확도 평가를 대체하지 않는다.


## 경보 판정과 원인 후보 (2026-11-23 추가)

### 1. 경보 기준값 만들기 (한 번)

고정 문서(sentrix-ml `docs/METHOD-FREEZE.md` 6.3) 규칙: **학습 데이터 정상 구간 점수의 95번째 백분위**를 문턱으로 두고,
**문턱을 넘는 30초 구간이 2개 연속(10초 간격)**이면 경보다. 고정 v2 탐지기는 RE2-OB로 학습했으므로 RE2-OB 탐지 표로 계산한다.

```sh
.venv/bin/python calibrate.py /path/to/re2ob-v0/detection.parquet /path/to/calibration.json
```

`calibration.json`에는 문턱, 탐지기 sha256, 입력 표 sha256, 정상 구간 점수 요약이 기록된다.
서버는 탐지기 sha256이 다르면 기동을 거부한다.

### 2. 서버 실행

```sh
export SENTRIX_CALIBRATION_FILE=/path/to/calibration.json
export SENTRIX_TELEMETRY_CONFIG=/path/to/telemetry.json
.venv/bin/uvicorn app:app --host 127.0.0.1 --port 8000
```

`GET /health`의 `automaticDetection`이 `CALIBRATED_TWO_WINDOW`이면 판정이 켜진 것이다.

환경별 정상 기준 구간은 모델 입력을 계산하는 데 쓴다. 경보 문턱은 모델 출력 점수에 적용한다. 전시 환경 전용 문턱을 실험하려면 먼저 정상 요청과 서비스 가용성을 확인한 독립 실행으로 보정하고, 값을 고정한 뒤 별도 정상 실행과 장애 실행에서 검증한다. 공개 데이터 평가 결과는 원래 모델·평가 조건으로 보고한다.

Pod가 내려가 한 서비스의 특징 전체가 비어도 다른 서비스와 시스템 탐지 특징이 관측되면 연속 구간의 이상을 판정할 수 있다. 서비스 후보는 두 구간 모두 실제 특징이 있었던 서비스로 한정하고 근거에 순위의 범위를 표시한다. 서비스 관측이 불완전한 상태에서는 낮은 점수가 나와도 `INCOMPLETE_NODE_COVERAGE`로 보류해 기존 장애가 종료되는 것을 막는다. 구간의 표본 수 검사는 이 단계보다 먼저 실행한다.

### 3. 판정

| 상황 | decision | candidates | abstainReason |
|---|---|---|---|
| 기준값 파일 없음 | ABSTAIN | [] | CALIBRATION_REQUIRED (점수는 반환) |
| 입력·조회 문제 | ABSTAIN | [] | 기존 사유 (INSUFFICIENT_METRIC_SAMPLES 등) |
| 두 구간 중 하나라도 문턱 이하 | NORMAL | [] | null |
| 두 구간 모두 문턱 초과 | ANOMALY | 원인 후보 | null |

- 온라인 조회는 `[start−10, end)`를 한 번만 읽고 두 구간 특징을 만든다. 정상 기준 구간은 앞 구간 시작(start−10) 이전에 끝나야 한다.
- 파일 입력은 `<windowEnd>.json`과 `<windowEnd−10>.json`이 모두 있어야 판정한다. 앞 구간 파일이 없으면 `PREVIOUS_WINDOW_UNAVAILABLE`.

### 4. 원인 후보 (`rca.py`)

| kind | 점수 | 근거 |
|---|---|---|
| NODE (상위 3) | 고정 RF 원인 확률의 두 구간 평균 (오프라인 case 점수와 같은 평균 방식) | 그 서비스의 평소 대비 변화가 큰 특징 3개를 문장으로 |
| EDGE (상위 2) | 고정 통계 호출 경로 점수(sentrix-ml `evaluation/edge_rank.py`)의 두 구간 평균 | 호출 지연 p90·오류율의 평소 → 현재, 호출 수 |

- 모델은 장애 유형을 분류하지 않는다(METHOD-FREEZE-v2). `faultType`은 후보 범주(서비스 내부 / 호출 경로)만 적는다.
- 표시 순서(평가되지 않은 화면 규칙): 가장 강한 호출 경로가 뚜렷하게 변했고(p90 1.5배 이상 또는 오류율 +5%p) 받는 서비스 자체 처리 시간은 변하지 않았으면 호출 경로 후보를 먼저, 아니면 서비스 후보를 먼저 둔다.
- 실시간 30초 구간 판정이며, 오프라인 평가(장애 후 60~300초 평균)와 같은 성능을 보장하지 않는다.


## 로그 의미 공간 (`/v1/log-semantics`, 근거 표시용)

최근 로그 문장을 R8과 같은 규칙으로 가리고(mask) MiniLM(`all-MiniLM-L6-v2`, revision `1110a243…`)으로 임베딩해,
정상 기준 구간(telemetry.json의 `baselineStart/End`, 판정과 같은 구간)의 문장과 비교한다. **판정·원인 후보에는 쓰지 않는다**
(sentrix-collection R8: 로그 의미 거리를 순위 모델에 더해도 22개 사례에서 차이 없음).

- Linux CPU 설치는 같은 Python 버전의 준비용 가상환경에서 `pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1`과 `pip install -r requirements.txt -r requirements-logs.txt`를 차례로 실행한다.
  운영 환경에 넣기 전에 `python minilm_snapshot.py /원하는/경로/minilm-1110a24`로 공식 파일과 체크섬을 확인하고 `SENTRIX_MINILM_PATH`를 그 경로로 지정한다. 서버는 요청 중 파일을 다운로드하지 않는다. 경로를 지정하지 않은 경우에도 지정된 리비전이 이미 로컬 Hugging Face 캐시에 있어야 한다.
  설치하지 않아도 서버는 동작하고 이 API만 `UNAVAILABLE / LOG_SEMANTICS_NOT_INSTALLED`를 준다.
- 환경 변수: `SENTRIX_TELEMETRY_CONFIG`(필수), `SENTRIX_LOG_SEMANTICS_WARMUP=1`(시작할 때 모델과 정상 기준 지도를 미리 준비, 권장),
  `SENTRIX_MINILM_PATH`(인터넷 없는 서버에서 미리 받아 둔 모델 폴더).
- 요청: `POST /v1/log-semantics` `{"environmentId":1,"namespace":"sentrix","windowEnd":"…Z","windowSeconds":30}`
  (windowEnd는 10초 격자, windowSeconds 30~300).
- 응답: `status`(OK/UNAVAILABLE), `reason`, `baseline`(구간, 줄 수, 문장 수, 지도 방식), `lines`, `novel`(평소에 없던 문장 수·줄 수),
  `services[]`(서비스별 정상/현재 초당 로그 수, 로그 중단 여부 `stopped`, 전체 신규 문장 수 `novelSentences`와 해당 줄 수 `novelLines`), `points[]`(서비스, 정제 문장, 줄 수, 오류 줄 수, `novel`, `distance`, `x`, `y`),
  `baselinePoints[]`(정상 기준 문장의 지도 위치). 점은 각각 최대 400개이며 현재 창의 점이 많으면 새 문장을 먼저 보존한다. 집계는 표시 가능한 점 수와 무관하게 전체를 센다.
- 평소에 없던 문장 = 그 서비스가 정상 기준 구간에 한 번도 남기지 않은 정제 문장. 거리 = 그 서비스 정상 문장과의 최소 코사인 거리.
- 저장된 linux-v1 Pod 장애(paymentservice r02, 장애 100초 전까지 10분을 정상 기준)로 확인: 장애 후 30초에
  frontend `request error | failed to complete the order: … failed to charge card`가 평소에 없던 문장(거리 0.62, 72줄),
  paymentservice·emailservice는 로그 중단. 첫 호출(모델 로드·UMAP 컴파일) 약 95초, 이후 0.1초 안팎 → warm-up 권장.
- 서버 사양 예: m6i.2xlarge(8 vCPU, 32 GB)에서 MiniLM CPU 추론과 UMAP은 메모리 1 GB 안팎.

### 실시간 환경의 경보 확인

환경별 telemetry 설정에서 `requireOperationalEvidence: true`와 `httpEntryService`를 지정하면 운영 경보를 추가 확인한다. 모델과 저장하는 원시 점수는 동일하다. 장애 주입 요청, 실험 시각, 선택한 정답 서비스는 판정에 사용하지 않는다.

- 모델 점수가 연속 두 구간 모두 기준을 넘고 다음 운영 신호 중 하나가 해당 구간 중 하나에서 확인되면 이상을 반환한다. CPU 한도 대비 평균 사용률 80% 이상, 메모리 한도 대비 평균 사용률 90% 이상, 기준 대비 p90이 1.5배 이상이면서 20ms 이상 증가, 호출 또는 진입 오류율 2%p 이상 증가, 진입 요청 수가 기준의 두 배 이상인 경우다.
- 소수의 호출만 느려질 때는 경로별 호출자 p99도 확인한다. 경로마다 호출이 100개 이상인 정상 30초 구간이 네 개 이상 있어야 기준 중앙값을 계산한다. 현재 구간도 호출 100개 이상일 때 같은 지연 기준(1.5배 및 +20ms)을 적용한다.
- 진입 요청 기준은 승인된 구간을 겹치지 않는 30초로 나눈 중앙값이다. 충분한 요청·자원 표본이 있어야 정상 판정을 낸다. 점수가 높아도 실제 변화가 확인되지 않으면 정상일 수 있다. 확인에 쓸 수 없는 구간은 판정 보류로 처리한다.
- 이 설정은 운영 경보에 대한 선택이다. 공개 데이터 평가와 파일 재생은 기존 모델 규칙을 사용한다. 언급한 물리 기준은 작은 지연이나 저빈도 오류에 덜 민감하므로 운영 환경의 목적에 맞게 검증해야 한다.
- 정상 상태의 점수는 프로세스 기동 직후와 한동안 운영한 뒤에 달라질 수 있다. 안정된 부하에서 장애 미주입, 구매 성공 및 서비스 가용성을 독립적으로 확인한 구간으로 `demo/calibrate_live.py`를 실행한다. 별도 정상 구간과 이후 장애 실험에는 동일 기준을 유지한다.

### 실시간 경로 순위의 p99 보완

전시 환경은 `requireOperationalEvidence`와 `rankCallTails`를 함께 켠다. 같은 호출에서 호출자 소요 시간과 수신 span 처리 시간의 차이를 구한 뒤 그 차이의 p99를 집계한다. 이 차이에는 네트워크 외의 대기 시간도 포함된다. 호출자 p99와 처리 시간 차이 p99가 각각 정상 구간 중앙값의 1.5배 이상이면서 20ms 이상 증가한 경로만 우선 표시한다. 현재 구간은 경로별 호출 100건 이상, 기준은 같은 조건을 만족하는 30초 구간 네 개 이상이다. 수신 서비스의 p90도 크게 증가했거나 자원 압력이 확인된 구간은 추가 승격 대상에서 제외한다.

승격된 경로끼리는 처리 시간 차이 p99의 절대 증가량을 비교한다. 나머지 후보의 순서, 기존 모델 점수, 이상 탐지 기준은 유지한다. 화면의 점수는 기존 점수이며 p99는 후보 순서와 근거에 반영된다. 두 방식의 비교에는 동일한 텔레메트리 구간을 사용했다. 실측 결과는 수집 저장소 `exhibition/README.md`에 있다.

실시간 경보 환경에서는 분석 창의 마지막 30초 동안 같은 Deployment의 가용 replica가 계속 0이고 목표 replica가 양수이면 가용성 저하를 관측 증상으로 인정한다. 두 계열에 각각 실제 표본 두 개 이상이 필요하다. 그 Deployment가 사라지며 1~3개만 남은 cAdvisor 신호는 해당 구간에서 결측으로 처리한다. 다른 서비스의 표본 부족은 기존처럼 보류한다. 이 확인에는 주입 대상이나 실험 시각이 필요하지 않다. 이상 경보에는 기존과 같이 연속 두 구간의 모델 점수가 필요하다.

이상으로 판정된 최신 구간에 가용 복제본을 모두 잃은 Deployment가 모델 대상 중 하나이면, 운영 RCA는 해당 서비스를 1순위로 표시하고 가용성 관측 근거를 함께 반환한다. 이전 구간에만 가용 수가 0이거나 여러 서비스가 동시에 조건에 해당하면 이 우선순위는 적용하지 않는다. 노드별 RF 입력이 두 구간 모두 확보됐으면 기존 RF 점수를 표시한다. 가용 중단으로 RF 입력이 사라졌으면 해당 후보의 점수로 관측된 복제본 손실률 1.0을 사용하고 모델 점수 결측과 점수의 출처를 후보 근거에 명시한다. 환경 전체의 이상 점수는 동결된 탐지기가 계산한다.

#### 시드니 Pod 중단 사례 확인 (2026-11-24, KST)

| 주입 대상 | 주입 시각 | 기존 첫 완전한 장애 구간의 1순위 | 수정 후 같은 구간의 1순위 |
| --- | --- | --- | --- |
| paymentservice | 07:05:44 | 07:06:30 frontend | paymentservice |
| emailservice | 07:12:48 | 07:13:30 paymentservice | emailservice |

두 실험 모두 주입 전 정상, 희망 복제본 1개를 확인했다. 원래 결과에서는 첫 완전한 구간의 후보 5개에 주입 대상이 없었다. 같은 관측값을 다시 분석했을 때 각 실험의 완전한 장애 구간 5개에서 대상 서비스가 모두 1위였고 환경 이상 점수는 원본과 같았다. 결제의 07:06:00 구간은 주입 전후에 걸쳐 있어 새 규칙의 가용성 근거가 충분하지 않았고 frontend 1위, 결제 2위였다.

배포 후 07:17:43에 이메일 Pod 하나를 다시 중단했다. 07:18:30에 끝난 실시간 분석에서 공개 홈과 장애 상세가 모두 emailservice 1위를 표시했고, 상세에는 가용 복제본 0개라는 관측 근거가 표시됐다. 주입은 07:20:43에 해제됐고, 07:21:30 정상 판정과 함께 장애 기록이 자동으로 종료됐다. 이 결과는 전시 환경에서 수행한 세 번의 실험에 해당한다.

### 전시 환경의 원인 분석 방식 선택

`SENTRIX_TELEMETRY_CONFIG`에서 전시 환경 항목에 `"causeRouting": "observed-path-v2"`을 지정한다. `requireOperationalEvidence`, `rankCallTails`는 모두 true로 설정한다. 모델 서버를 재시작한 뒤 `/health.environmentModelVersions["1"]`이 `linuxv1-b-fold2-route2`인지 확인하고 Java의 `SENTRIX_ANALYSIS_MODEL_VERSION`을 이 값으로 설정한다. `-route1` 요청은 기존 서비스·경로 분기를 사용한다. 접미사가 없는 기본 버전은 종전 혼합 순위를 반환한다. 파일 재현 모드와 `/v1/score`는 기존 규약을 사용한다. 모델 가중치, 특징 스키마, 환경 이상 점수 및 경보 임계값은 공통이다.

환경 이상 경보가 발생한 경우에만 원인 후보를 산정한다.

- **서비스 내부** — 희망 복제본이 있는데 가용 복제본이 0이거나, CPU가 한도의 80% 이상이면서 정상 구간보다 20%p 이상 상승하면 서비스 지표로 분석한다. CPU가 급증한 초기에는 60초 평균에 변화가 늦게 반영된다. `-route2`는 분석 종료 직전 5초 간격 두 표본에서 단기 CPU 사용량이 각각 한도의 80% 이상이고, 두 표본 모두 CPU 할당 주기의 20% 이상에서 실제 제한됐는지 확인한다. 초당 할당 주기는 2개 이상이어야 하고 4개 이상의 정상 기준 구간 중앙값보다 CPU 사용률이 20%p 이상 높아야 한다. 이 관측은 원인 후보를 정할 때 사용한다. 한 곳의 Pod 중단 또는 CPU 포화를 관측하면 그 서비스를 우선한다. 두 구간의 서비스별 Random Forest 점수를 평균한다. 단일 서비스의 모든 복제본 중단이 확인됐지만 해당 서비스의 RF 입력이 부족하면 기존 규칙대로 복제본 손실률을 점수와 근거에 명시한다.
- **호출 경로** — 동일 호출의 호출자 소요 시간과 수신 처리 외 시간(호출자 시간에서 수신 처리 시간을 뺀 값)이 모두 정상의 1.5배 이상이고 20ms 이상 늘어야 한다. 수신 처리 시간 증가가 5ms 또는 기준값의 50% 중 큰 쪽 이내이고, 수신 처리 외 시간 증가가 호출자 시간 증가의 절반 이상인 경로만 포함한다. p90은 30초에 짝지은 호출 30건 이상, p99는 100건 이상이 필요하다. 정상 기준에서도 같은 최소 호출 수를 만족한 30초 구간이 4개 이상 있어야 한다. 후보 간 순위는 수신 처리 외 시간 증가량과 두 구간의 기존 경로 백분위 점수 순이다. 이때 RF 추론은 실행하지 않는다.
- 경로 근거가 부족하거나 수신 서비스 자체가 느려진 경우 서비스별 RF를 사용한다. 높은 상대 백분위나 실험실의 입력 대상은 경로 선택의 근거로 사용하지 않는다. 각 후보의 첫 `evidence` 문장이 해당 구간에서 분석 방식을 선택한 이유다.

예전 장애를 다시 검증할 때는 장애 이력의 `windowEnd`를 지정한다. 각 시각의 관측을 한 번 읽어 두 방식의 결과를 출력한다. 관측 보존 기간이 지나면 조회 실패를 기록한다.

```sh
.venv/bin/python demo/recheck_causes.py --model demo/model-b-fold2 \
  --calibration "$SENTRIX_CALIBRATION_FILE" --telemetry "$SENTRIX_TELEMETRY_CONFIG" \
  --environment 1 2026-11-23T18:41:00Z 2026-11-23T18:47:00Z
```
