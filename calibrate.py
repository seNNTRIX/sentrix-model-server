"""Operating threshold for the frozen detector (sentrix-ml docs/METHOD-FREEZE.md 6.3: 95th percentile of the
detector scores on the TRAINING normal windows, run alarm = 2 consecutive windows above it).

The frozen v2 detector was trained on RE2-OB, so the threshold is computed on the RE2-OB detection table
(target == 0 windows) built by sentrix-ml features/build_re2ob.py.

  .venv/bin/python calibrate.py /path/to/re2ob-v0/detection.parquet /path/to/calibration.json
"""
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

QUANTILE = 0.95


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(detection_path, out_path, model_dir=None):
    model_dir = Path(model_dir or os.environ.get('SENTRIX_MODEL_DIR', '../sentrix-ml/experiments/20261028-re2ob-v2-freeze'))
    manifest = json.loads((model_dir/'frozen.json').read_text())
    spec = manifest['detection']
    model_path = model_dir/spec['model_file']
    if sha256(model_path) != spec['model_sha256']:
        raise SystemExit('detector sha256 does not match frozen.json')
    detector = lgb.Booster(model_file=str(model_path))
    table = pd.read_parquet(detection_path)
    normal = table[table['target'] == 0]
    if normal.empty:
        raise SystemExit('no normal (target == 0) windows')
    scores = detector.predict(normal[spec['features']], num_threads=1)
    result = {
        'threshold': float(np.quantile(scores, QUANTILE)),
        'quantile': QUANTILE,
        'rule': 'run alarm when 2 consecutive 30 s windows (10 s apart) score above the threshold',
        'detector_sha256': spec['model_sha256'],
        'model_version': 're2ob-v2-freeze',
        'source': {'detection_table': str(detection_path), 'detection_sha256': sha256(detection_path),
                   'frozen_detection_sha256': manifest['data']['detection_sha256'],
                   'n_windows': int(len(table)), 'n_normal_windows': int(len(normal)),
                   'n_cases': int(table['meta_case_id'].nunique()) if 'meta_case_id' in table else None},
        'normal_score_summary': {'median': float(np.median(scores)), 'p90': float(np.quantile(scores, 0.9)),
                                 'p99': float(np.quantile(scores, 0.99)), 'max': float(scores.max())},
        'versions': {p: importlib.metadata.version(p) for p in ('lightgbm', 'numpy', 'pandas')},
        'created_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
    }
    Path(out_path).write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == '__main__':
    if len(sys.argv) not in (3, 4):
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
