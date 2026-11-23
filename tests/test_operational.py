import unittest

import pandas as pd

from operational import entry_baseline, symptom
from sentrix_features.frozen.schema import CANDIDATES


class LiveEvidenceTests(unittest.TestCase):
    def test_tiny_relative_changes_and_missing_observations(self):
        entry = pd.DataFrame({'t': range(150), 'dur_s': [.008] * 150, 'err': [0] * 150})
        reference = entry_baseline(entry, 0, 120)
        stats = {(4, service): {'cpu_limit_ratio_n': 6, 'cpu_limit_ratio_mean': .02,
                               'mem_limit_ratio_n': 6, 'mem_limit_ratio_mean': .20} for service in CANDIDATES}
        edge = dict(p90=.0006, base_p90=.0002, calls=2, err=0, base_err=0)
        def check():
            return symptom(entry, reference, 120, 150, (4, stats), [edge])
        self.assertIs(check(), False)
        edge['p90'] = .200
        self.assertEqual(check(), 'call_latency')
        edge['p90'] = .0006
        stats[(4, CANDIDATES[0])]['cpu_limit_ratio_mean'] = .96
        self.assertEqual(check(), 'resource_pressure')
        del stats[(4, CANDIDATES[0])]
        self.assertIsNone(check())
        entry = pd.concat([entry, entry[entry.t >= 120]])
        self.assertEqual(check(), 'entry_traffic')
