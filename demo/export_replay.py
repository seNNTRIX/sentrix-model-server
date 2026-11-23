"""Replay feature files for the demo ("저장된 실험 재생") from recorded linux-v1 runs.

Reads the canonical metrics/traces/logs of a recorded run with the linux-v1 loaders of the dataset repository
(features/adapters/linux_v1.py) and computes each 30 s window with the same code as the live server
(sentrix_features.prepare_metric_window + finish_window(return_edges=True)). Output files follow the
SENTRIX_FEATURE_DIR format: <out>/<environment id>/<windowEnd UTC epoch s>.json.

Run with the dataset repository's venv (sentrix-features installed there with pip install --no-deps -e):

  ../wt-dataset/.venv/bin/python demo/export_replay.py --dataset-repo ../wt-dataset --out demo/replay

Per case (all times Unix seconds, 10 s grid):
  baseline   [ceil10(run_start+180), E0-30)   E0 = ceil10(onset-120); must be >= 300 s
             (if shorter: start at ceil10(run_start+150); still < 300 s -> case excluded)
             (ends at the start of the first exported window: prepare_metric_window requires
              baseline_end <= window start)
  windows    windowEnd E = E0, E0+10, ..., floor10(removal+60); features of [E-30, E)
  metrics    5 s grid aligned to UTC multiples of 5 s (as the live Prometheus query), service in the 11 candidates
  spans/logs service in the 11 candidates (as the live server); NaN metric points (tolerated gaps) are dropped
Windows the feature code rejects (e.g. too few metric samples while a Pod is down) are not written and are
listed in the manifest with the reason.
"""
import argparse
from dataclasses import replace
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys

import pandas as pd

DEFAULT_CASES = (
    'lv1_linux-v1-delay-front-product-r02',            # (a) network_delay frontend->productcatalogservice
    'lv1_linux-v1-pod-paymentservice-r02',             # (b) pod_failure paymentservice
    'lv1_linux-v1-cpu-recommendationservice-r03',      # (c) cpu_saturation
    'lv1_linux-v1-loss-recommendation-product-r02',    # (d) packet_loss
)
NAMESPACE = 'sentrix'


def ceil10(t):
    return int(math.ceil(t / 10) * 10)


def floor10(t):
    return int(math.floor(t / 10) * 10)


def iso(t):
    return datetime.fromtimestamp(t, timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--dataset-repo', default='../wt-dataset')
    p.add_argument('--roots', default=None, help='dataset-roots.yaml (default <dataset-repo>/campaigns/linux-v1/)')
    p.add_argument('--cases-table', default=None, help='cases.parquet (default <dataset-repo>/data/features/linux-v1-v0/)')
    p.add_argument('--model-dir', default='../sentrix-ml/experiments/20261028-re2ob-v2-freeze')
    p.add_argument('--out', default='demo/replay')
    p.add_argument('--environment-id', type=int, default=1)
    p.add_argument('--manifest', default='demo/replay-cases.json')
    p.add_argument('cases', nargs='*', default=list(DEFAULT_CASES))
    a = p.parse_args(argv)

    repo = Path(a.dataset_repo).resolve()
    sys.path.insert(0, str(repo))
    from features.adapters import linux_v1
    from sentrix_features import FeatureUnavailable, finish_window, prepare_metric_window
    from sentrix_features.frozen.schema import CANDIDATES

    manifest = json.loads((Path(a.model_dir) / 'frozen.json').read_text())
    rank_cols, det_cols = manifest['ranking']['features'], manifest['detection']['features']
    table = pd.read_parquet(a.cases_table or repo / 'data/features/linux-v1-v0/cases.parquet').set_index('case_id')
    cases = {c.case_id: c for c in linux_v1.list_cases(a.roots or repo / 'campaigns/linux-v1/dataset-roots.yaml')}
    out = Path(a.out) / str(a.environment_id)
    out.mkdir(parents=True, exist_ok=True)

    records, written = [], {}
    for case_id in a.cases:
        case, row = cases[case_id], table.loc[case_id]
        if not (row['kind'] == 'fault' and bool(row['eligible'])):
            raise SystemExit(f'{case_id}: not an eligible fault case')
        if abs(case.onset - row['onset']) > 1e-6 or abs(case.removal - row['removal']) > 1e-6:
            raise SystemExit(f'{case_id}: loader onset/removal differ from cases.parquet')
        e0 = ceil10(case.onset - 120)
        b_start, b_end = ceil10(case.run_start + 180), e0 - 30
        if b_end - b_start < 300:   # sentrix_features needs >= 300 s: pull the start in by 30 s (warm-up 150 s)
            b_start = ceil10(case.run_start + 150)
        if b_end - b_start < 300:
            raise SystemExit(f'{case_id}: baseline {b_end - b_start} s < 300 s even from run_start+150; case excluded')
        e_last = floor10(case.removal + 60)

        grid_case = replace(case, onset=math.floor(case.onset / 5) * 5)   # UTC-aligned 5 s grid
        metrics = linux_v1.load_metrics(grid_case)
        metrics = metrics[metrics['service'].isin(CANDIDATES) & metrics['value'].notna()].reset_index(drop=True)
        spans = linux_v1.load_spans(case)
        spans = spans[spans['service'].isin(CANDIDATES)].reset_index(drop=True)
        logs = linux_v1.load_logs(case, keep_text=False)
        logs = logs[logs['service'].isin(CANDIDATES)].reset_index(drop=True)

        skipped = []
        n = 0
        for end in range(e0, e_last + 1, 10):
            try:
                mw = prepare_metric_window(metrics, end - 30, end, b_start, b_end)
                feats = finish_window(mw, spans, logs, rank_cols, det_cols, return_edges=True)
            except FeatureUnavailable as err:
                skipped.append({'windowEnd': iso(end), 'reason': str(err),
                                **({'counts': err.counts} if getattr(err, 'counts', None) else {})})
                continue
            if end in written:
                raise SystemExit(f'{case_id}: windowEnd {end} already written by {written[end]}')
            written[end] = case_id
            bundle = {'namespace': NAMESPACE, 'windowStart': iso(end - 30), 'windowEnd': iso(end), 'features': feats}
            (out / f'{end}.json').write_text(json.dumps(bundle, separators=(',', ':')))
            n += 1
        records.append({'case_id': case_id, 'fault': row['fault'], 'root_cause': row['root_cause'],
                        'onset': iso(case.onset), 'onset_unix': float(case.onset),
                        'removal': iso(case.removal), 'removal_unix': float(case.removal),
                        'onset_offset_s': float(case.onset - case.run_start),
                        'baseline': [iso(b_start), iso(b_end)], 'first_window_end': iso(e0),
                        'last_window_end': iso(e_last), 'files_written': n, 'skipped': skipped})
        print(f'{case_id}: {n} files, {len(skipped)} skipped', flush=True)
    Path(a.manifest).write_text(json.dumps({'namespace': NAMESPACE, 'environment_id': a.environment_id,
                                            'cases': records}, indent=1, ensure_ascii=False, default=int))


if __name__ == '__main__':
    main()
