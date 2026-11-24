import json
from datetime import datetime, timedelta
from pathlib import Path
import tempfile
import unittest
from uuid import uuid4

import numpy as np
from fastapi.testclient import TestClient
from app import create_app, MODEL_VERSION, FEATURE_VERSION

MODEL_DIR=Path(__file__).resolve().parents[2]/'sentrix-ml/experiments/20261028-re2ob-v2-freeze'

class ServingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.files=tempfile.TemporaryDirectory()
        cls.client=TestClient(create_app(MODEL_DIR,cls.files.name))
        cls.client.__enter__()
        cls.schema=cls.client.get('/v1/schema').json()

    @classmethod
    def tearDownClass(cls):
        cls.client.__exit__(None,None,None)
        cls.files.cleanup()

    def request(self):
        return dict(contractVersion='sentrix-analysis-v1-draft',jobId=str(uuid4()),environmentId=1,namespace='sentrix',windowStart='2026-01-01T00:00:00Z',windowEnd='2026-01-01T00:00:30Z',featureSchemaVersion=FEATURE_VERSION,modelVersion=MODEL_VERSION)

    def features(self):
        # Synthetic inputs verify execution only, never RCA accuracy or healthy-system meaning.
        return dict(featureSchemaVersion=FEATURE_VERSION,detection={k:0.0 for k in self.schema['detection']},nodes={s:{k:0.0 for k in self.schema['ranking']} for s in ('frontend','checkoutservice')})

    def test_loaded_model_hashes_and_schema(self):
        self.assertEqual(self.client.get('/health').json()['modelStatus'],'READY')
        self.assertEqual(len(self.schema['ranking']),18)
        self.assertEqual(len(self.schema['detection']),58)

    def test_actual_inference_matches_frozen_estimators(self):
        data=self.features()
        result=self.client.post('/v1/score',json=data)
        self.assertEqual(result.status_code,200,result.text)
        result=result.json()
        models=self.client.app.state.models
        expected=float(models.detector.predict(np.zeros((1,58)),num_threads=1)[0])
        self.assertAlmostEqual(result['detectionScore'],expected)
        p=float(models.ranker['model'].predict_proba(np.zeros((1,18)))[0,1])
        self.assertAlmostEqual(result['nodes'][0]['score'],p)
        self.assertEqual(result['decision'],'UNDETERMINED')

    def test_missing_or_extra_features_rejected(self):
        data=self.features();data['detection'].pop(next(iter(data['detection'])))
        self.assertEqual(self.client.post('/v1/score',json=data).status_code,422)
        data=self.features();data['nodes']['frontend']['service_id']=1.0
        self.assertEqual(self.client.post('/v1/score',json=data).status_code,422)
        data=self.features();data['detection']={k:None for k in data['detection']}
        self.assertEqual(self.client.post('/v1/score',json=data).status_code,422)

    def test_metadata_only_request_abstains_without_fabricated_score(self):
        request=self.request();response=self.client.post('/v1/analyses',json=request)
        self.assertEqual(response.status_code,200,response.text)
        result=response.json()
        self.assertEqual(result['decision'],'ABSTAIN')
        self.assertEqual(result['abstainReason'],'FEATURE_INPUT_UNAVAILABLE')
        self.assertIsNone(result['score']);self.assertEqual(result['candidates'],[])
        self.assertEqual(result['jobId'],request['jobId'])

    def test_versions_and_window_validated(self):
        r=self.request();r['modelVersion']='other'
        self.assertEqual(self.client.post('/v1/analyses',json=r).status_code,409)
        r=self.request();r['windowEnd']='2026-01-01T00:00:31Z'
        self.assertEqual(self.client.post('/v1/analyses',json=r).status_code,422)
        r=self.request();r['windowStart']='2026-01-01T00:00:00'
        self.assertEqual(self.client.post('/v1/analyses',json=r).status_code,422)

    def test_feature_bundle_scored_but_uncalibrated(self):
        r=self.request();folder=Path(self.files.name)/'1';folder.mkdir(exist_ok=True)
        path=folder/'1767225630.json'
        bundle={k:r[k] for k in ('namespace','windowStart','windowEnd')};bundle['features']=self.features()
        try:
            path.write_text(json.dumps(bundle))
            result=self.client.post('/v1/analyses',json=r).json()
            self.assertEqual(result['decision'],'ABSTAIN');self.assertIsInstance(result['score'],float)
            self.assertEqual(result['abstainReason'],'PREVIOUS_WINDOW_UNAVAILABLE')
            bundle['namespace']='other';path.write_text(json.dumps(bundle))
            self.assertEqual(self.client.post('/v1/analyses',json=r).status_code,422)
        finally:
            path.unlink(missing_ok=True)

    def test_online_quality_failure_is_persistable_abstention(self):
        from unittest.mock import patch
        from sentrix_features import FeatureUnavailable
        with tempfile.TemporaryDirectory() as folder:
            config=Path(folder)/'config.json'
            config.write_text(json.dumps({'1':dict(namespace='sentrix',prometheus='http://prom',tempo='http://tempo',loki='http://loki',baselineStart='2025-01-01T00:00:00Z',baselineEnd='2025-01-01T00:05:00Z',baselineApproved=True)}))
            with patch.dict('os.environ',{'SENTRIX_TELEMETRY_CONFIG':str(config)}):
                with TestClient(create_app(MODEL_DIR)) as client:
                    self.assertEqual(client.get('/health').json()['onlineFeatureStatus'],'QUERY_CONFIGURED')
                    with patch('telemetry.Telemetry.prepare_windows',side_effect=FeatureUnavailable('TRACE_SEARCH_INCOMPLETE')):
                        response=client.post('/v1/analyses',json=self.request())
                    self.assertEqual(response.status_code,200)
                    self.assertEqual(response.json()['decision'],'ABSTAIN')
                    self.assertEqual(response.json()['abstainReason'],'TRACE_SEARCH_INCOMPLETE')
                    self.assertIsNone(response.json()['score'])

    def write_pair(self, request, features_prev, features_cur):
        folder=Path(self.files.name)/'1';folder.mkdir(exist_ok=True)
        paths=[]
        for offset,features in ((10,features_prev),(0,features_cur)):
            start=datetime.fromisoformat(request['windowStart'].replace('Z','+00:00'))-timedelta(seconds=offset)
            end=start+timedelta(seconds=30)
            path=folder/f'{int(end.timestamp())}.json'
            path.write_text(json.dumps({'namespace':request['namespace'],'windowStart':start.isoformat().replace('+00:00','Z'),
                                        'windowEnd':end.isoformat().replace('+00:00','Z'),'features':features}))
            paths.append(path)
        return paths

    def calibrated_client(self, threshold, sha=None):
        folder=tempfile.mkdtemp()
        path=Path(folder)/'calibration.json'
        sha=sha or json.loads((MODEL_DIR/'frozen.json').read_text())['detection']['model_sha256']
        path.write_text(json.dumps({'threshold':threshold,'quantile':0.95,'detector_sha256':sha}))
        return TestClient(create_app(MODEL_DIR,self.files.name,path))

    def features_with_edges(self):
        f=self.features()
        f['edges']=[{'source':'frontend','target':'checkoutservice','calls':40.0,'err':0.0,'p90':0.2,'base_p90':0.02,'base_err':0.0},
                    {'source':'checkoutservice','target':'paymentservice','calls':40.0,'err':0.0,'p90':0.01,'base_p90':0.01,'base_err':0.0}]
        return f

    def test_only_tail_outside_the_callee_can_promote_an_individual_edge(self):
        from rca import candidates
        bundle = self.features_with_edges()
        for edge in bundle['edges']:
            edge['p90'] = edge['base_p90']
        windows = [{'features': bundle, 'probs': {'frontend': .8, 'checkoutservice': .2}}] * 2
        original = candidates(windows)
        edge = bundle['edges'][0]
        edge.update(p99=.2, base_p99=.002, outside_p99=.002, base_outside_p99=.001)
        self.assertEqual([c['kind'] for c in candidates(windows)], [c['kind'] for c in original])
        edge['outside_p99'] = .16
        promoted = candidates(windows)
        self.assertEqual([c['kind'] for c in promoted[:3]], ['EDGE', 'NODE', 'NODE'])
        self.assertIn('p99', promoted[0]['evidence'][0])
        bundle['nodes']['checkoutservice']['f_ct_in_p90_lr'] = 1.
        self.assertEqual(candidates(windows)[0]['kind'], 'NODE')

    def test_live_policy_keeps_raw_score_and_cannot_resolve_missing_data(self):
        pair = [self.features_with_edges(), self.features_with_edges()]
        with self.calibrated_client(1e-12) as client:
            models = client.app.state.models
            alarm = models.decide(pair, [False, 'call_latency'])
            normal = models.decide(pair, [False, False])
            unknown = models.decide(pair, [None, False])
        self.assertEqual((alarm['decision'], normal['decision'], unknown['decision']), ('ANOMALY', 'NORMAL', 'ABSTAIN'))
        self.assertEqual(alarm['score'], normal['score'])
        self.assertEqual(unknown['abstainReason'], 'INSUFFICIENT_OPERATIONAL_COVERAGE')

    def test_routed_alert_runs_at_most_one_ranking_family(self):
        from unittest.mock import patch
        pair = [self.features_with_edges(), self.features_with_edges()]
        current = pair[-1]
        edge = current['edges'][0]
        edge['pathEvidence'] = dict(percentile=90, growth=.18, before=.01, after=.19, calleeBefore=.001, calleeAfter=.001)
        with self.calibrated_client(1e-12) as client:
            models = client.app.state.models
            mixed = models.decide(pair, [False, 'call_latency'])
            with patch.object(models.ranker['model'], 'predict_proba', side_effect=AssertionError('RF on path/normal branch')):
                path = models.decide(pair, [False, 'call_latency'], route_causes=True)
                self.assertEqual([c['kind'] for c in path['candidates']], ['EDGE'])
                self.assertEqual(path['score'], mixed['score'])
                self.assertEqual(path['candidates'][0]['score'], next(c['score'] for c in mixed['candidates'] if c['kind']=='EDGE' and c['source']=='frontend'))
                self.assertIn('수신 처리 외 p90', path['candidates'][0]['evidence'][0])
                self.assertEqual(models.decide(pair, [False,False], route_causes=True)['decision'], 'NORMAL')
            current['unavailableDeployments'] = ['checkoutservice']
            nodes = models.decide(pair, [False, 'deployment_unavailable'], route_causes=True)['candidates']
            self.assertEqual({c['kind'] for c in nodes}, {'NODE'})
            self.assertEqual(nodes[0]['service'], 'checkoutservice')
            self.assertIn('가용 복제본', nodes[0]['evidence'][0])
            current['unavailableDeployments'] = []
            current['cpuPressure'] = {'checkoutservice':(.02,.97)}
            nodes = models.decide(pair, [False,'resource_pressure'], route_causes=True)['candidates']
            self.assertEqual((nodes[0]['service'], {c['kind'] for c in nodes}), ('checkoutservice', {'NODE'}))
            self.assertIn('97%',nodes[0]['evidence'][0])
            current['cpuPressure'] = {}
            del edge['pathEvidence']
            fallback = models.decide(pair,[False,'entry_traffic'],route_causes=True)
            self.assertEqual({c['kind'] for c in fallback['candidates']}, {'NODE'})
            self.assertIn('진입 요청량',fallback['candidates'][0]['evidence'][0])

    def test_versioned_cause_routing_is_environment_scoped(self):
        from unittest.mock import patch
        cfg = dict(namespace='sentrix', prometheus='http://prom', tempo='http://tempo', loki='http://loki',
                   baselineStart='2025-01-01T00:00:00Z', baselineEnd='2025-01-01T00:05:00Z', baselineApproved=True,
                   httpEntryService='frontend', requireOperationalEvidence=True, rankCallTails=True)
        route1, route2 = MODEL_VERSION + '-route1', MODEL_VERSION + '-route2'
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'sources.json'
            path.write_text(json.dumps({'1':dict(cfg, causeRouting='observed-path-v1'), '2':cfg,
                                        '3':dict(cfg, causeRouting='observed-path-v2')}))
            with patch.dict('os.environ',{'SENTRIX_TELEMETRY_CONFIG':str(path)}), TestClient(create_app(MODEL_DIR)) as client:
                self.assertEqual(client.get('/health').json()['environmentModelVersions'],{'1':route1, '3':route2})
                with patch('telemetry.Telemetry.prepare_windows', side_effect=lambda *a, **kw: [
                         dict(self.features_with_edges(),operationalSymptom=False) for _ in range(2)]) as prepare:
                    for env, version, policy in ((1, MODEL_VERSION, False), (2, MODEL_VERSION, False), (3, MODEL_VERSION, False),
                                                 (1, route1, 'observed-path-v1'), (3, route1, 'observed-path-v1'),
                                                 (3, route2, 'observed-path-v2')):
                        with self.subTest(env=env, version=version):
                            body={**self.request(),'environmentId':env,'modelVersion':version}
                            response=client.post('/v1/analyses',json=body)
                            self.assertEqual(response.status_code,200)
                            self.assertEqual(response.json()['modelVersion'],version)
                            self.assertEqual(prepare.call_args.kwargs['route_causes'],policy)
                    prepare.reset_mock()
                    for env, version in ((1,route2),(2,route1),(2,route2),(4,route2),(3,MODEL_VERSION+'-route3')):
                        self.assertEqual(client.post('/v1/analyses',json={**self.request(),'environmentId':env,'modelVersion':version}).status_code,409)
                    prepare.assert_not_called()
            with patch.dict('os.environ',{'SENTRIX_TELEMETRY_CONFIG':str(path)}), TestClient(create_app(MODEL_DIR, feature_dir=folder)) as client:
                self.assertEqual(client.get('/health').json()['environmentModelVersions'],{})
                for version in (route1, route2):
                    self.assertEqual(client.post('/v1/analyses',json={**self.request(),'environmentId':3,'modelVersion':version}).status_code,409)

    def test_confirmed_single_outage_precedes_statistical_candidates_even_outside_top_three(self):
        from rca import candidates
        bundle = self.features_with_edges()
        probabilities = {'frontend': .90, 'checkoutservice': .75, 'currencyservice': .70, 'paymentservice': .11}
        bundle['nodes'].update({name: dict(bundle['nodes']['frontend']) for name in probabilities})
        windows = [{'probs': probabilities, 'features': bundle}] * 2
        original = candidates(windows)
        self.assertNotIn('paymentservice', [c['service'] for c in original])
        result = candidates(windows, ['paymentservice'])
        self.assertEqual((result[0]['service'], result[0]['score']), ('paymentservice', .11))
        self.assertIn('가용 복제본은 0', result[0]['evidence'][0])
        self.assertEqual(len(result), len(original))
        ambiguous = candidates(windows, ['checkoutservice', 'paymentservice'])
        self.assertEqual([c['service'] for c in ambiguous], [c['service'] for c in original])

    def test_only_current_workload_evidence_can_rank_a_service_with_no_rf_score(self):
        pair = [self.features_with_edges(), self.features_with_edges()]
        for bundle in pair:
            bundle['nodes']['checkoutservice'] = {key: None for key in self.schema['ranking']}
        with self.calibrated_client(1e-12) as client:
            model = client.app.state.models
            pair[0]['unavailableDeployments'] = ['checkoutservice']
            recovered = model.decide(pair, ['deployment_unavailable', False])
            self.assertNotIn('checkoutservice', [c['service'] for c in recovered['candidates']])
            pair[-1]['unavailableDeployments'] = ['checkoutservice']
            result = model.decide(pair, ['deployment_unavailable'] * 2)
        cause = result['candidates'][0]
        self.assertEqual((cause['service'], cause['score']), ('checkoutservice', 1.0))
        self.assertTrue(any('복제본 손실률' in explanation for explanation in cause['evidence']))
        self.assertEqual(result['score'], recovered['score'])

    def test_uncalibrated_pair_abstains_with_score(self):
        r=self.request();paths=self.write_pair(r,self.features(),self.features())
        try:
            result=self.client.post('/v1/analyses',json=r).json()
            self.assertEqual((result['decision'],result['abstainReason']),('ABSTAIN','CALIBRATION_REQUIRED'))
            self.assertIsInstance(result['score'],float);self.assertEqual(result['candidates'],[])
        finally:
            for p in paths:p.unlink(missing_ok=True)

    def test_two_windows_above_threshold_give_anomaly_candidates_in_contract_shape(self):
        r=self.request();paths=self.write_pair(r,self.features_with_edges(),self.features_with_edges())
        try:
            with self.calibrated_client(1e-12) as client:
                self.assertEqual(client.get('/health').json()['automaticDetection'],'CALIBRATED_TWO_WINDOW')
                result=client.post('/v1/analyses',json=r).json()
            self.assertEqual(result['decision'],'ANOMALY');self.assertIsNone(result['abstainReason'])
            c=result['candidates']
            self.assertEqual([x['rank'] for x in c],list(range(1,len(c)+1)))
            self.assertLessEqual(len(c),20)
            nodes=[x for x in c if x['kind']=='NODE'];edges=[x for x in c if x['kind']=='EDGE']
            self.assertEqual(len(nodes),2)              # only two services in the synthetic bundle
            self.assertTrue(all(x['service'] and x['source'] is None and x['target'] is None for x in nodes))
            self.assertTrue(all(x['service'] is None and x['source']!=x['target'] for x in edges))
            self.assertEqual(edges[0]['source'],'frontend')
            self.assertIn('20 ms → 200 ms',edges[0]['evidence'][0])
            self.assertTrue(all(isinstance(x['faultType'],str) and x['faultType'] and isinstance(x['evidence'],list) for x in c))
        finally:
            for p in paths:p.unlink(missing_ok=True)

    def test_pod_disappears_without_inventing_a_rank_or_closing_an_incident(self):
        r = self.request()
        current = self.features()
        current['nodes']['checkoutservice'] = {key: None for key in self.schema['ranking']}
        self.assertEqual(self.client.post('/v1/score', json=current).status_code, 422)
        paths = self.write_pair(r, self.features(), current)
        try:
            with self.calibrated_client(1e-12) as client:
                result = client.post('/v1/analyses', json=r).json()
                self.assertEqual(result['decision'], 'ANOMALY')
                self.assertEqual([c['service'] for c in result['candidates']], ['frontend'])
                self.assertIn('checkoutservice', result['candidates'][0]['evidence'][-1])
            with self.calibrated_client(0.999999) as client:
                result = client.post('/v1/analyses', json=r).json()
                self.assertEqual((result['decision'], result['abstainReason']), ('ABSTAIN', 'INCOMPLETE_NODE_COVERAGE'))
                self.assertIsInstance(result['score'], float)
        finally:
            for path in paths:
                path.unlink(missing_ok=True)

    def test_one_window_below_threshold_is_normal_without_candidates(self):
        r=self.request();paths=self.write_pair(r,self.features(),self.features())
        try:
            with self.calibrated_client(0.999999) as client:
                result=client.post('/v1/analyses',json=r).json()
            self.assertEqual((result['decision'],result['abstainReason'],result['candidates']),('NORMAL',None,[]))
            self.assertIsInstance(result['score'],float)
        finally:
            for p in paths:p.unlink(missing_ok=True)

    def test_calibration_for_another_detector_rejected(self):
        with self.assertRaises(ValueError):
            with self.calibrated_client(0.5,sha='0'*64):
                pass

    def test_modified_artifact_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            manifest=json.loads((MODEL_DIR/'frozen.json').read_text())
            manifest['ranking']['model_sha256']='0'*64
            Path(folder,'frozen.json').write_text(json.dumps(manifest))
            import shutil
            shutil.copytree(MODEL_DIR/'models',Path(folder,'models'))
            with self.assertRaises(ValueError):
                with TestClient(create_app(folder)):
                    pass

if __name__=='__main__':
    unittest.main()


class NamedModelVersionTests(unittest.TestCase):
    """A manifest with its own model_version (demo Method B fold model) is served under that version only."""
    def test_manifest_model_version(self):
        import shutil
        with tempfile.TemporaryDirectory() as d:
            shutil.copytree(MODEL_DIR/'models', Path(d)/'models')
            manifest=json.loads((MODEL_DIR/'frozen.json').read_text()); manifest['model_version']='linuxv1-b-fold2'
            (Path(d)/'frozen.json').write_text(json.dumps(manifest))
            calib=Path(d)/'calibration.json'
            calib.write_text(json.dumps({'threshold':0.5,'detector_sha256':manifest['detection']['model_sha256'],'model_version':'linuxv1-b-fold2'}))
            with TestClient(create_app(d,d,str(calib))) as client:
                self.assertEqual(client.get('/health').json()['modelVersion'],'linuxv1-b-fold2')
                base=dict(contractVersion='sentrix-analysis-v1-draft',jobId=str(uuid4()),environmentId=1,namespace='sentrix',windowStart='2026-01-01T00:00:00Z',windowEnd='2026-01-01T00:00:30Z',featureSchemaVersion=FEATURE_VERSION)
                self.assertEqual(client.post('/v1/analyses',json={**base,'modelVersion':MODEL_VERSION}).status_code,409)
                self.assertEqual(client.post('/v1/analyses',json={**base,'modelVersion':'linuxv1-b-fold2'}).status_code,200)
            calib.write_text(json.dumps({'threshold':0.5,'detector_sha256':manifest['detection']['model_sha256'],'model_version':'re2ob-v2-freeze'}))
            with self.assertRaises(ValueError):
                with TestClient(create_app(d,d,str(calib))):
                    pass

class PriorityReasonTests(unittest.TestCase):
    """Rank 1 carries one '우선 확인 이유:' line explaining why its group comes first (display rule)."""

    def bundle(self):
        nodes = {s: {'f_ct_in_p90_lr': 0.0} for s in ('frontend', 'checkoutservice', 'paymentservice')}
        return {'nodes': nodes, 'edges': [
            {'source': 'frontend', 'target': 'checkoutservice', 'calls': 40.0, 'err': 0.0, 'p90': 0.02, 'base_p90': 0.02, 'base_err': 0.0},
            {'source': 'checkoutservice', 'target': 'paymentservice', 'calls': 40.0, 'err': 0.0, 'p90': 0.011, 'base_p90': 0.01, 'base_err': 0.0}]}

    def reasons(self, result):
        return [line for c in result for line in c['evidence'] if line.startswith('우선 확인 이유: ')]

    def test_exactly_one_reason_on_rank_one(self):
        from rca import candidates
        b = self.bundle()
        w = [{'features': b, 'probs': {'frontend': .6, 'checkoutservice': .2, 'paymentservice': .1}}] * 2
        r = candidates(w)
        self.assertEqual(len(self.reasons(r)), 1)
        self.assertTrue(r[0]['evidence'][-1].startswith('우선 확인 이유: '))
        self.assertEqual(r[0]['kind'], 'NODE')
        self.assertIn('기준에 못 미쳐', r[0]['evidence'][-1])

    def test_edge_first_and_outage_reasons(self):
        from rca import candidates
        b = self.bundle()
        b['edges'][0]['p90'] = 0.2                     # 10x on frontend -> checkout, callee unchanged
        w = [{'features': b, 'probs': {'frontend': .6, 'checkoutservice': .2, 'paymentservice': .1}}] * 2
        r = candidates(w)
        self.assertEqual(r[0]['kind'], 'EDGE')
        self.assertIn('서비스보다 경로를 먼저', r[0]['evidence'][-1])
        b['nodes']['checkoutservice']['f_ct_in_p90_lr'] = 1.0   # callee itself slowed
        r = candidates(w)
        self.assertEqual(r[0]['kind'], 'NODE')
        self.assertIn('서비스 내부를 먼저', r[0]['evidence'][-1])
        r = candidates(w, ['paymentservice'])
        self.assertEqual(r[0]['service'], 'paymentservice')
        self.assertIn('가용 Pod 0개', r[0]['evidence'][-1])
        self.assertIn('가용 복제본은 0', r[0]['evidence'][0])
        self.assertEqual(len(self.reasons(r)), 1)

    def test_no_edges(self):
        from rca import candidates
        b = self.bundle(); b['edges'] = []
        r = candidates([{'features': b, 'probs': {'frontend': .6, 'checkoutservice': .2, 'paymentservice': .1}}] * 2)
        self.assertIn('경로 후보가 없어', r[0]['evidence'][-1])

