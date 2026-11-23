"""Operating threshold for a live demo environment (post-hoc demo calibration, not a reported result).

A model trained elsewhere (RE2-OB, linux-v1) sees a new cluster's normal state as unusual, so the live demo
needs a threshold from that cluster's own healthy data. The rule is the same as the frozen method
(95th percentile of normal-window detector scores; the server alarms on 2 consecutive windows above it);
only the normal data differ.

Calibration period: a healthy period (load running, no fault) AFTER the approved baseline in the telemetry
configuration, at least 5 minutes. Every 30 s window ending on the 10 s grid inside it is computed with the
same live code as /v1/analyses (Telemetry.prepare_windows) and scored by the detector.

  .venv/bin/python demo/calibrate_live.py telemetry.json 1 demo/model-b-fold2 \
      2026-11-24T01:10:00Z 2026-11-24T01:20:00Z demo/calibration-live.json
"""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
from uuid import uuid4

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import FeatureInput, FrozenModels  # noqa: E402

QUANTILE = 0.95
MIN_WINDOWS = 30   # 5 minutes of 10 s steps


def parse(text):
    value = datetime.fromisoformat(text.replace('Z', '+00:00'))
    if value.utcoffset() is None:
        raise SystemExit('times need a timezone, e.g. 2026-11-24T01:10:00Z')
    return value.astimezone(timezone.utc)


def window_ends(start, end, stride=10):
    first = math.ceil((start.timestamp() + 30) / stride) * stride
    return list(range(int(first), int(end.timestamp()) + 1, stride))


def calibrate(telemetry, models, environment_id, start, end, stride=10, log=print):
    item = telemetry.config[str(environment_id)]
    baseline_end = parse(item['baselineEnd'])
    if start < baseline_end:
        raise SystemExit('calibration period must start after the telemetry baseline ends')
    scores, failures = [], {}
    from sentrix_features import FeatureUnavailable
    for e in window_ends(start, end, stride):
        we = datetime.fromtimestamp(e, timezone.utc)
        ws = datetime.fromtimestamp(e - 30, timezone.utc)
        request = SimpleNamespace(environmentId=environment_id, namespace=item['namespace'],
                                  windowStart=ws, windowEnd=we, jobId=f'calibration-{uuid4()}')
        try:
            bundle = telemetry.prepare_windows(request, (0,))[0]
            out = models.score(FeatureInput.model_validate({k: v for k, v in bundle.items() if k != 'edges'}))
            scores.append(out['detectionScore'])
            log(f'{we.isoformat()} score={out["detectionScore"]:.6g}')
        except FeatureUnavailable as failure:
            failures[str(failure)] = failures.get(str(failure), 0) + 1
            log(f'{we.isoformat()} skipped {failure}')
    return np.array(scores, dtype=float), failures


def result(scores, failures, models, environment_id, start, end, item):
    if len(scores) < MIN_WINDOWS:
        raise SystemExit(f'only {len(scores)} windows scored (need {MIN_WINDOWS}); failures: {failures}')
    threshold = float(np.quantile(scores, QUANTILE))
    if not 0 < threshold < 1:
        raise SystemExit(f'threshold {threshold} outside (0, 1)')
    return {
        'threshold': threshold, 'quantile': QUANTILE,
        'rule': 'run alarm when 2 consecutive 30 s windows (10 s apart) score above the threshold',
        'detector_sha256': models.manifest['detection']['model_sha256'], 'model_version': models.model_version,
        'purpose': 'post-hoc live demo environment calibration (not a reported result)',
        'source': {'environment_id': environment_id, 'namespace': item['namespace'],
                   'calibration_start': start.isoformat(), 'calibration_end': end.isoformat(),
                   'baseline_start': item['baselineStart'], 'baseline_end': item['baselineEnd'],
                   'n_windows': int(len(scores)), 'skipped': failures},
        'normal_score_summary': {'median': float(np.median(scores)), 'p90': float(np.quantile(scores, 0.9)),
                                 'p99': float(np.quantile(scores, 0.99)), 'max': float(scores.max())},
        'created_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('config', type=Path)
    ap.add_argument('environment_id', type=int)
    ap.add_argument('model_dir', type=Path)
    ap.add_argument('start')
    ap.add_argument('end')
    ap.add_argument('out', type=Path)
    a = ap.parse_args()
    start, end = parse(a.start), parse(a.end)
    if (end - start).total_seconds() < 300 + 30:
        raise SystemExit('calibration period must be at least 5.5 minutes')
    from telemetry import Telemetry
    models = FrozenModels(a.model_dir)
    telemetry = Telemetry(a.config, models)
    scores, failures = calibrate(telemetry, models, a.environment_id, start, end)
    data = result(scores, failures, models, a.environment_id, start, end, telemetry.config[str(a.environment_id)])
    a.out.write_text(json.dumps(data, indent=1))
    print(json.dumps(data, indent=1))


if __name__ == '__main__':
    main()
