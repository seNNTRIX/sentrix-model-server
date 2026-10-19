# sentrix-model-server

SentriX 모델 서빙 (FastAPI).

> 프로젝트 기준 문서: `sentrix-collection` 저장소의 `sentrix-project-context.md`, 진행 상황: `docs/MILESTONES.md` (2026-10-20 Transfer 예정).

`sentrix-ml`에서 학습한 모델을 불러와 진단 요청에 응답한다.

## 범위

- FastAPI 서버, 모델·feature 버전 확인 후 로드
- 입력: window별 node/edge feature + mask + topology
- 출력(개념): 탐지 상태·점수, 원인 후보 Top-k(서비스 또는 연결, fault type, 점수), 사용한 모델·feature 버전

```json
{
  "detection": {"status": "ANOMALY", "score": 0.87},
  "rca": {"top_k": [{"entity": "frontend -> productcatalogservice", "kind": "edge", "fault_type": "network_delay", "score": 0.84}]},
  "versions": {"model": "...", "features": "..."}
}
```

위 schema는 개념 예시이며, 모델 구조가 확정된 뒤 정식 schema를 정한다.
