from datetime import datetime, timezone
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'demo'))
from calibrate_live import calibrate, parse, result, window_ends  # noqa: E402
from app import FrozenModels  # noqa: E402
from sentrix_features import FeatureUnavailable  # noqa: E402

MODEL_DIR = Path(__file__).resolve().parents[2]/'sentrix-ml/experiments/20261028-re2ob-v2-freeze'


class FakeTelemetry:
    def __init__(self, models, fail_every=0):
        self.models, self.fail_every, self.calls = models, fail_every, []
        self.config = {'1': {'namespace': 'sentrix', 'baselineStart': '2026-11-24T01:00:00Z',
                             'baselineEnd': '2026-11-24T01:05:00Z'}}

    def prepare_windows(self, request, offsets):
        self.calls.append(request)
        assert offsets == (0,) and (request.windowEnd - request.windowStart).total_seconds() == 30
        if self.fail_every and len(self.calls) % self.fail_every == 0:
            raise FeatureUnavailable('INSUFFICIENT_METRIC_SAMPLES')
        v = float(len(self.calls) % 7)
        return [{'featureSchemaVersion': 're2ob-v0-rel18-all58',
                 'detection': {k: v for k in self.models.det_features},
                 'nodes': {'frontend': {k: v for k in self.models.rank_features}}, 'edges': []}]


class CalibrateLiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = FrozenModels(MODEL_DIR)

    def test_window_grid(self):
        ends = window_ends(parse('2026-11-24T01:05:03Z'), parse('2026-11-24T01:06:00Z'))
        self.assertTrue(all(e % 10 == 0 for e in ends))
        self.assertGreaterEqual(ends[0] - 30, parse('2026-11-24T01:05:03Z').timestamp())

    def test_threshold_is_95th_percentile_of_scored_windows(self):
        t = FakeTelemetry(self.models, fail_every=5)
        s, e = parse('2026-11-24T01:05:00Z'), parse('2026-11-24T01:15:00Z')
        scores, failures = calibrate(t, self.models, 1, s, e, log=lambda *_: None)
        self.assertEqual(failures, {'INSUFFICIENT_METRIC_SAMPLES': len(t.calls) // 5})
        self.assertEqual(len(scores), len(t.calls) - len(t.calls) // 5)
        data = result(scores, failures, self.models, 1, s, e, t.config['1'])
        self.assertAlmostEqual(data['threshold'], float(np.quantile(scores, 0.95)))
        self.assertEqual(data['model_version'], 're2ob-v2-freeze')
        import json, tempfile
        with tempfile.NamedTemporaryFile('w', suffix='.json', delete=False) as f:
            json.dump(data, f)
        self.models.load_calibration(f.name)   # accepted by the server
        self.models.calibration = None

    def test_period_must_follow_baseline(self):
        t = FakeTelemetry(self.models)
        with self.assertRaises(SystemExit):
            calibrate(t, self.models, 1, parse('2026-11-24T01:04:00Z'), parse('2026-11-24T01:12:00Z'), log=lambda *_: None)

    def test_too_few_windows_refused(self):
        t = FakeTelemetry(self.models, fail_every=1)
        s, e = parse('2026-11-24T01:05:00Z'), parse('2026-11-24T01:12:00Z')
        scores, failures = calibrate(t, self.models, 1, s, e, log=lambda *_: None)
        with self.assertRaises(SystemExit):
            result(scores, failures, self.models, 1, s, e, t.config['1'])


if __name__ == '__main__':
    unittest.main()
