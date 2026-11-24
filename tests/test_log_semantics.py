from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import log_semantics as LS  # noqa: E402
from sentrix_features import FeatureUnavailable  # noqa: E402

B0, B1 = 1_800_000_000, 1_800_000_600          # baseline 10 min
W_END = 1_800_001_200


def vec(texts):
    """Deterministic character-trigram hashing vectors (stands in for MiniLM in tests)."""
    out = np.zeros((len(texts), 256))
    for i, t in enumerate(texts):
        for j in range(len(t) - 2):
            out[i, hash(t[j:j + 3]) % 256] += 1
    n = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.where(n == 0, 1, n)


class FakeTelemetry:
    def __init__(self, lines):
        self.lines = lines            # (t, service, raw line)
        self.calls = 0
        self.config = {'1': {'namespace': 'sentrix', 'baselineStart': '2027-01-15T08:00:00Z',
                             'baselineEnd': '2027-01-15T08:10:00Z'}}
        self.config['1']['baselineStart'] = datetime.fromtimestamp(B0, timezone.utc).isoformat()
        self.config['1']['baselineEnd'] = datetime.fromtimestamp(B1, timezone.utc).isoformat()

    @contextmanager
    def reader(self, item, job, budget):
        def get(provider, path, params):
            self.calls += 1
            lo, hi = params['start'] / 1e9, (params['end'] + 1) / 1e9
            rows = [r for r in self.lines if lo <= r[0] < hi][:params['limit']]
            streams = {}
            for t, svc, line in rows:
                streams.setdefault(svc, []).append([str(int(t * 1e9)), line])
            return {'status': 'success', 'data': {'resultType': 'streams', 'result': [
                {'stream': {'k8s_namespace_name': 'sentrix', 'k8s_deployment_name': s}, 'values': v} for s, v in streams.items()]}}
        yield get


def lines(start, end, step, svc, body, **extra):
    return [(t, svc, json.dumps({'message': body, **extra})) for t in np.arange(start, end, step)]


class MaskTests(unittest.TestCase):
    def test_r8_masking_rules(self):
        self.assertEqual(LS.mask('GetCartAsync called with userId=307767a1-c0f5-45fa-830a-d9c4d9753cf2'),
                         'GetCartAsync called with userId=<ID>')
        self.assertEqual(LS.mask('dial tcp 10.42.0.17:3550: connect: connection refused'),
                         'dial tcp <IP>: connect: connection refused')
        self.assertEqual(LS.mask('rpc error: code = Unavailable from checkoutservice'),
                         'rpc error: code = Unavailable from <SERVICE>')
        self.assertEqual(LS.mask('status 503 took 1532 ms'), 'status 503 took <NUM> ms')
        self.assertEqual(LS.extract_text(json.dumps({'message': 'request error', 'error': 'rpc error'})),
                         'request error | rpc error')


class LogSemanticsTests(unittest.TestCase):
    def make(self, window_lines):
        base = (lines(B0, B1, 0.5, 'frontend', 'request started')
                + lines(B0, B1, 1.0, 'frontend', 'request complete')
                + lines(B0, B1, 0.5, 'paymentservice', 'Transaction processed: visa ending 1234')
                + lines(B0, B1, 2.0, 'cartservice', 'GetCartAsync called with userId=307767a1-c0f5-45fa-830a-d9c4d9753cf2'))
        tel = FakeTelemetry(base + window_lines)
        return tel, LS.LogSemantics(tel, encoder_factory=lambda: vec)

    def test_new_error_sentence_and_stopped_service(self):
        w0 = W_END - 30
        window = (lines(w0, W_END, 0.5, 'frontend', 'request started')
                  + lines(w0, W_END, 1.0, 'frontend', 'request error', error='rpc error: code = Unavailable', severity='error')
                  + lines(w0, W_END, 2.0, 'cartservice', 'GetCartAsync called with userId=aaaaaaaa-c0f5-45fa-830a-d9c4d9753cf2'))
        tel, s = self.make(window)
        r = s.analyse(1, 'sentrix', datetime.fromtimestamp(W_END, timezone.utc), 30)
        self.assertEqual(r['status'], 'OK')
        by = {(p['service'], p['text']): p for p in r['points']}
        new = by[('frontend', 'request error | rpc error: code = Unavailable')]
        self.assertTrue(new['novel'])
        self.assertGreater(new['distance'], 0)
        self.assertEqual(new['count'], 30)
        self.assertEqual(new['errors'], 30)
        old = by[('frontend', 'request started')]
        self.assertFalse(old['novel'])
        self.assertEqual(old['distance'], 0.0)
        self.assertFalse(by[('cartservice', 'GetCartAsync called with userId=<ID>')]['novel'])   # masked ID
        self.assertEqual(r['novel'], {'sentences': 1, 'lines': 30})
        svc = {x['service']: x for x in r['services']}
        self.assertTrue(svc['paymentservice']['stopped'])
        self.assertAlmostEqual(svc['paymentservice']['baselineRate'], 2.0)
        self.assertFalse(svc['frontend']['stopped'])
        self.assertTrue(all(np.isfinite([p['x'], p['y']]).all() for p in r['points'] + r['baselinePoints']))

    def test_baseline_is_cached_and_split_on_loki_limit(self):
        tel, s = self.make(lines(W_END - 30, W_END, 1.0, 'frontend', 'request started'))
        old = LS.LOKI_LIMIT
        LS.LOKI_LIMIT = 500
        try:
            s.analyse(1, 'sentrix', datetime.fromtimestamp(W_END, timezone.utc), 30)
            first = tel.calls
            self.assertGreater(first, 4)            # baseline (3,300 lines) needed several split queries
            s.analyse(1, 'sentrix', datetime.fromtimestamp(W_END, timezone.utc), 30)
            self.assertEqual(tel.calls - first, 1)  # baseline cached; one window query
        finally:
            LS.LOKI_LIMIT = old

    def test_service_totals_include_sentences_beyond_the_point_limit(self):
        from unittest.mock import patch
        start = W_END - 30
        tel, model = self.make(
            lines(start, W_END, 1, 'frontend', 'request started') +
            lines(start, W_END, 3, 'frontend', 'previously unseen message') +
            lines(start, W_END, 6, 'frontend', 'another unseen message'))
        with patch.object(LS, 'MAX_POINTS', 1):
            first = model.analyse(1, 'sentrix', datetime.fromtimestamp(W_END, timezone.utc), 30)
        self.assertEqual(len(first['points']), 1)
        self.assertTrue(first['points'][0]['novel'])
        frontend = next(s for s in first['services'] if s['service'] == 'frontend')
        self.assertEqual((frontend['novelSentences'], frontend['novelLines']), (2,15))
        self.assertIn('previously unseen message', model.vectors)
        model.analyse(1, 'sentrix', datetime.fromtimestamp(W_END + 30, timezone.utc), 30)
        self.assertNotIn('previously unseen message', model.vectors)
        self.assertNotIn('previously unseen message', model.baselines['1']['coords'])

    def test_unavailable_cases(self):
        tel, s = self.make([])
        with self.assertRaises(FeatureUnavailable):
            s.analyse(1, 'other', datetime.fromtimestamp(W_END, timezone.utc), 30)
        with self.assertRaisesRegex(FeatureUnavailable, 'BASELINE_OVERLAPS_WINDOW'):
            s.analyse(1, 'sentrix', datetime.fromtimestamp(B1 + 10, timezone.utc), 30)
        empty = LS.LogSemantics(FakeTelemetry([]), encoder_factory=lambda: vec)
        with self.assertRaisesRegex(FeatureUnavailable, 'BASELINE_LOGS_INSUFFICIENT'):
            empty.analyse(1, 'sentrix', datetime.fromtimestamp(W_END, timezone.utc), 30)


class EndpointTests(unittest.TestCase):
    def test_endpoint_without_telemetry_and_validation(self):
        from fastapi.testclient import TestClient
        from app import create_app
        model_dir = Path(__file__).resolve().parents[2] / 'sentrix-ml/experiments/20261028-re2ob-v2-freeze'
        with TestClient(create_app(model_dir)) as c:
            body = {'environmentId': 1, 'namespace': 'sentrix', 'windowEnd': '2026-01-01T00:00:30Z'}
            r = c.post('/v1/log-semantics', json=body)
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json()['status'], 'UNAVAILABLE')
            self.assertEqual(r.json()['reason'], 'TELEMETRY_NOT_CONFIGURED')
            self.assertEqual(c.post('/v1/log-semantics', json={**body, 'windowEnd': '2026-01-01T00:00:35Z'}).status_code, 422)
            self.assertEqual(c.post('/v1/log-semantics', json={**body, 'windowSeconds': 900}).status_code, 422)


if __name__ == '__main__':
    unittest.main()
