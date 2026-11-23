"""Post-hoc demo environment calibration (not a reported result).

Same detector, same rule as calibrate.py (95th percentile of normal-window scores, 2 consecutive windows), but the
normal windows come from the demo environment: the linux-v1 detection table, CONTROL runs only (fault runs are
excluded entirely, including their pre-fault windows). Control runs are identified by meta_kind == 'control' and
cross-checked against cases.parquet (kind == 'control'). calibrate.py and demo/calibration.json are unchanged.

  .venv/bin/python demo/calibrate_env.py <linux-v1-v0/detection.parquet> <linux-v1-v0/cases.parquet> demo/calibration-linuxv1.json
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


def main(detection_path, cases_path, out_path, model_dir=None):
    model_dir = Path(model_dir or os.environ.get('SENTRIX_MODEL_DIR', '../sentrix-ml/experiments/20261028-re2ob-v2-freeze'))
    manifest = json.loads((model_dir/'frozen.json').read_text())
    spec = manifest['detection']
    model_path = model_dir/spec['model_file']
    if sha256(model_path) != spec['model_sha256']:
        raise SystemExit('detector sha256 does not match frozen.json')
    detector = lgb.Booster(model_file=str(model_path))
    table = pd.read_parquet(detection_path)
    cases = pd.read_parquet(cases_path)
    control_runs = sorted(table.loc[table['meta_kind'] == 'control', 'meta_run_id'].unique())
    if control_runs != sorted(cases.loc[cases['kind'] == 'control', 'run_id']):
        raise SystemExit('control runs in detection table differ from cases.parquet')
    normal = table[table['meta_run_id'].isin(control_runs)]
    if (normal['meta_kind'] != 'control').any() or (normal['target'] != 0).any():
        raise SystemExit('control rows must all be control, target == 0')
    scores = detector.predict(normal[spec['features']], num_threads=1)
    run_list = '\n'.join(control_runs) + '\n'
    result = {
        'threshold': float(np.quantile(scores, QUANTILE)),
        'quantile': QUANTILE,
        'rule': 'run alarm when 2 consecutive 30 s windows (10 s apart) score above the threshold',
        'purpose': 'post-hoc demo environment calibration (not a reported result)',
        'detector_sha256': spec['model_sha256'],
        'model_version': 're2ob-v2-freeze',
        'source': {'detection_table': 'wt-dataset/data/features/linux-v1-v0/detection.parquet',
                   'detection_sha256': sha256(detection_path), 'cases_sha256': sha256(cases_path),
                   'row_selection': "meta_kind == 'control' (all labels of control runs; fault runs excluded)",
                   'n_windows': int(len(table)), 'n_normal_windows': int(len(normal)),
                   'n_control_runs': len(control_runs),
                   'normal_labels': {k: int(v) for k, v in normal['meta_label'].value_counts().items()},
                   'control_runs_sha256': hashlib.sha256(run_list.encode()).hexdigest(),
                   'control_runs_sha256_of': 'sorted run IDs, one per line, UTF-8, trailing newline',
                   'control_runs': control_runs},
        'normal_score_summary': {'median': float(np.median(scores)), 'p90': float(np.quantile(scores, 0.9)),
                                 'p99': float(np.quantile(scores, 0.99)), 'max': float(scores.max())},
        'versions': {p: importlib.metadata.version(p) for p in ('lightgbm', 'numpy', 'pandas')},
        'created_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
    }
    Path(out_path).write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != 'source'} | {'source': {k: v for k, v in result['source'].items() if k != 'control_runs'}}, indent=1))


if __name__ == '__main__':
    if len(sys.argv) not in (4, 5):
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
