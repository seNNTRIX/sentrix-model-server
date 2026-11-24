import unittest

import pandas as pd

from operational import entry_baseline, call_tails, symptom, tail_reference, measured_paths, route_reference, high_cpu
from sentrix_features.frozen.schema import CANDIDATES


class LiveEvidenceTests(unittest.TestCase):
    def test_matched_path_signal_requires_volume_and_stable_receiver(self):
        calls = pd.DataFrame({'t':[i/4 for i in range(600)], 'parent_service':'web',
                              'service':'catalog', 'dur_s':.001, 'parent_dur_s':.003})
        ref = route_reference(calls, 0, 120)
        measure = lambda: measured_paths(calls, ref, 120, 150)
        self.assertEqual(measure(), {})
        calls.loc[calls.t >= 149, 'parent_dur_s'] = .203
        self.assertEqual(measure()[('web','catalog')]['percentile'], 99)
        calls.loc[calls.t >= 120, ['parent_dur_s', 'dur_s']] = [.240, .035]
        self.assertEqual(measure(), {})
        calls.loc[calls.t >= 120, 'dur_s'] = .001
        self.assertEqual(measure()[('web','catalog')]['percentile'], 90)
        self.assertEqual(measured_paths(calls, ref, 145, 150), {})
        self.assertEqual(measured_paths(calls, route_reference(calls, 0, 60), 120, 150), {})

    def test_cpu_pressure_requires_measured_rise_above_limit_fraction(self):
        stats = {(i,'paymentservice'):{'cpu_limit_ratio_n':6, 'cpu_limit_ratio_mean':.03} for i in range(5)}
        stats[(4,'paymentservice')]['cpu_limit_ratio_mean'] = .94
        self.assertEqual(high_cpu(stats,4), {'paymentservice':(.03,.94)})
        stats[(4,'paymentservice')]['cpu_limit_ratio_n'] = 2
        self.assertEqual(high_cpu(stats,4), {})

    def test_throttling_requires_two_fresh_samples_and_a_baseline_rise(self):
        from telemetry import Telemetry
        def get(provider, path, params):
            self.assertEqual((params['start'], params['end'], params['step']), (134, 149, 5))
            self.assertIn('irate(container_cpu_usage_seconds_total', params['query'])
            self.assertIn('container_cpu_cfs_throttled_periods_total', params['query'])
            self.assertIn('container_cpu_cfs_periods_total', params['query'])
            self.assertIn('>= 0.2', params['query'])
            return {'status':'success', 'data':{'result':[
                {'metric':{'deployment':'productcatalogservice'}, 'values':[[144,'.995'],[149,'1.007']]},
                {'metric':{'deployment':'frontend'}, 'values':[[139,'.95'], [149,'.99']]},
                {'metric':{'deployment':'paymentservice'}, 'values':[[144,'NaN'], [149,'.99']]}]}}
        short = Telemetry.throttled_windows(get, 'sentrix', 150, (10,0))
        self.assertEqual(short, {0:{'productcatalogservice':.995}})
        service = 'productcatalogservice'
        stats = {(i,service):{'cpu_limit_ratio_n':6, 'cpu_limit_ratio_mean':.0099} for i in range(5)}
        stats[(4,service)]['cpu_limit_ratio_mean'] = .0237
        self.assertEqual(high_cpu(stats,4), {})
        self.assertEqual(high_cpu(stats,4,short[0]), {service:(.0099,.995)})
        for i in range(4):
            stats[(i,service)]['cpu_limit_ratio_mean'] = .92
        self.assertEqual(high_cpu(stats,4,short[0]), {})

    def test_unavailable_window_requires_observed_zero_and_exact_timestamp(self):
        from telemetry import Telemetry
        def get(provider, path, params):
            self.assertIn('min_over_time(kube_deployment_spec_replicas', params['query'])
            self.assertIn('count_over_time', params['query'])
            return {'status': 'success', 'data': {'result': [{'metric': {'deployment':'recommendationservice'}, 'values': [
                [139, '0'], [149, '1'], [159, '0']]}]}}
        self.assertEqual(Telemetry.unavailable_windows(get, 'sentrix', 150, (10, 0)), {10:{'recommendationservice'}})

    def test_empty_call_windows_do_not_supply_tail_evidence(self):
        calls = pd.DataFrame(columns=['t', 'parent_service', 'service', 'parent_dur_s'])
        self.assertFalse(tail_reference(calls, 0, 120))
        self.assertFalse(call_tails(calls, {('web', 'catalog'): .001}, 120, 150))

    def test_tail_delay_requires_sufficient_baseline_and_live_calls(self):
        calls = pd.DataFrame({'t': [i / 4 for i in range(600)], 'parent_service': 'web',
                              'service': 'catalog', 'dur_s': .0005, 'parent_dur_s': .001})
        reference = tail_reference(calls, 0, 120)
        self.assertFalse(call_tails(calls, reference, 120, 150))
        calls.loc[calls.t >= 149, 'parent_dur_s'] = .2
        self.assertTrue(call_tails(calls, reference, 120, 150))
        self.assertFalse(call_tails(calls, reference, 130, 150))
        self.assertFalse(call_tails(calls, tail_reference(calls, 0, 60), 120, 150))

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
