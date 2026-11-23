import unittest

import pandas as pd

from operational import entry_baseline, has_tail_delay, symptom, tail_reference
from sentrix_features.frozen.schema import CANDIDATES


class LiveEvidenceTests(unittest.TestCase):
    def test_empty_call_windows_do_not_supply_tail_evidence(self):
        calls = pd.DataFrame(columns=['t', 'parent_service', 'service', 'parent_dur_s'])
        self.assertFalse(tail_reference(calls, 0, 120))
        self.assertFalse(has_tail_delay(calls, {('web', 'catalog'): .001}, 120, 150))

    def test_tail_delay_requires_sufficient_baseline_and_live_calls(self):
        calls = pd.DataFrame({'t': [i / 4 for i in range(600)], 'parent_service': 'web',
                              'service': 'catalog', 'parent_dur_s': .001})
        reference = tail_reference(calls, 0, 120)
        self.assertFalse(has_tail_delay(calls, reference, 120, 150))
        calls.loc[calls.t >= 149, 'parent_dur_s'] = .2
        self.assertTrue(has_tail_delay(calls, reference, 120, 150))
        self.assertFalse(has_tail_delay(calls, reference, 130, 150))
        self.assertFalse(has_tail_delay(calls, tail_reference(calls, 0, 60), 120, 150))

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
