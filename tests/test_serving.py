import json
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
            self.assertEqual(result['abstainReason'],'CALIBRATION_AND_CONSECUTIVE_WINDOWS_REQUIRED')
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
                    with patch('telemetry.Telemetry.prepare',side_effect=FeatureUnavailable('TRACE_SEARCH_INCOMPLETE')):
                        response=client.post('/v1/analyses',json=self.request())
                    self.assertEqual(response.status_code,200)
                    self.assertEqual(response.json()['decision'],'ABSTAIN')
                    self.assertEqual(response.json()['abstainReason'],'TRACE_SEARCH_INCOMPLETE')
                    self.assertIsNone(response.json()['score'])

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
