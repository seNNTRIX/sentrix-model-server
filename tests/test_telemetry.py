from datetime import datetime,timezone
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch
import httpx
from sentrix_features import FeatureUnavailable
from sentrix_features.frozen.schema import CANDIDATES
from app import Request
from telemetry import Telemetry,wire_id

ROOT=Path(__file__).resolve().parents[2]
manifest=json.loads((ROOT/'sentrix-ml/experiments/20261028-re2ob-v2-freeze/frozen.json').read_text())
models=SimpleNamespace(rank_features=manifest['ranking']['features'],det_features=manifest['detection']['features'])

class QueryTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.config=Path(self.temp.name)/'config.json'
        self.item=dict(namespace='sentrix',prometheus='http://prom',tempo='http://tempo',loki='http://loki',baselineStart='1970-01-01T00:16:40Z',baselineEnd='1970-01-01T00:21:40Z',baselineApproved=True)
        self.config.write_text(json.dumps({'1':self.item}))
        self.request=Request(contractVersion='sentrix-analysis-v1-draft',jobId='00000000-0000-0000-0000-000000000001',environmentId=1,namespace='sentrix',windowStart='1970-01-01T00:21:40Z',windowEnd='1970-01-01T00:22:10Z',featureSchemaVersion='re2ob-v0-rel18-all58',modelVersion='re2ob-v2-freeze')
        self.partial=False
        self.responses=[]
    def tearDown(self):self.temp.cleanup()
    def handler(self,r):
        self.responses.append(r)
        p=dict(r.url.params)
        if r.url.host=='prom':
            start,end=int(p['start']),int(p['end'])
            result=[{'metric':{'deployment':s},'values':[[t,'1'] for t in range(start,end+1,5)]} for s in CANDIDATES]
            return httpx.Response(200,json={'status':'success','data':{'resultType':'matrix','result':result}})
        if r.url.host=='loki':
            return httpx.Response(200,json={'status':'success','data':{'resultType':'streams','result':[]}})
        return httpx.Response(200,json={'metrics':{'totalJobs':2,'completedJobs':1 if self.partial else 2},'traces':[]})
    def test_full_queries_use_frozen_features_and_cannot_leak_names(self):
        result=Telemetry(self.config,models,httpx.MockTransport(self.handler)).prepare(self.request)
        self.assertEqual(len(result['nodes']),11)
        self.assertEqual(set(result['detection']),set(models.det_features))
        prom=[r for r in self.responses if r.url.host=='prom']
        self.assertEqual(len(prom),12)
        self.assertTrue(all('namespace="sentrix"' in r.url.params['query'] for r in prom))
        self.assertTrue(all(r.url.params['step']=='5' for r in prom))
    def test_two_windows_read_stores_once_and_match_single_window(self):
        request=self.request.model_copy(update={'windowStart':datetime(1970,1,1,0,21,50,tzinfo=timezone.utc),'windowEnd':datetime(1970,1,1,0,22,20,tzinfo=timezone.utc)})
        source=Telemetry(self.config,models,httpx.MockTransport(self.handler))
        previous,current=source.prepare_windows(request,(10,0),return_edges=True)
        single=Telemetry(self.config,models,httpx.MockTransport(self.handler)).prepare(request)
        with self.assertRaisesRegex(FeatureUnavailable,'BASELINE_OVERLAPS_ANALYSIS'):
            source.prepare_windows(self.request,(10,0))
        self.assertEqual({k:v for k,v in current.items() if k!='edges'},single)
        self.assertIn('edges',previous);self.assertEqual(set(previous['detection']),set(models.det_features))
        prom=[r for r in self.responses if r.url.host=='prom']
        self.assertEqual(len(prom),24)              # 12 queries per Telemetry: baseline + one target range
        self.assertTrue(any(r.url.params['start']=='1300' for r in prom))
    def test_reference_file_fetches_only_the_live_target_and_rejects_future_rows(self):
        source = Telemetry(self.config, models, httpx.MockTransport(self.handler))
        reference = source.capture_reference(1)
        log_queries = [r.url.params for r in self.responses if r.url.host == 'loki']
        self.assertEqual([(int(q['start']), int(q['end'])) for q in log_queries],
                         [(t * 10**9, (t + 30) * 10**9 - 1) for t in range(1000, 1300, 30)])
        expected = source.prepare(self.request)
        path = Path(self.temp.name) / 'baseline.json'
        path.write_text(json.dumps(reference))
        self.config.write_text(json.dumps({'1': self.item | {'baselineFile': str(path)}}))
        self.responses.clear()
        actual = Telemetry(self.config, models, httpx.MockTransport(self.handler)).prepare(self.request)
        self.assertEqual(actual, expected)
        prom = [r for r in self.responses if r.url.host == 'prom']
        self.assertEqual(len(prom), 6)
        self.assertTrue(all(r.url.params['start']=='1300' for r in prom))
        reference['metrics'][0]['t'] = 1300
        path.write_text(json.dumps(reference))
        with self.assertRaisesRegex(ValueError,'outside reference interval'):
            Telemetry(self.config, models)

    def test_sparse_metrics_stop_before_spans_or_logs(self):
        def sparse(request):
            self.assertEqual(request.url.host, 'prom')
            start = int(request.url.params['start'])
            result = [{'metric': {'deployment': 'frontend'}, 'values': [[start, '1']]}]
            return httpx.Response(200, json={'status': 'success', 'data': {'resultType': 'matrix', 'result': result}})

        with self.assertLogs('telemetry',level='WARNING') as logs, self.assertRaisesRegex(FeatureUnavailable, '^INSUFFICIENT_METRIC_SAMPLES$'):
            Telemetry(self.config, models, httpx.MockTransport(sparse)).prepare(self.request)

        self.assertIn("'cpu_cores': 1", logs.output[0])
        self.assertIn('frontend', logs.output[0])

    def test_partial_search_is_not_successful_features(self):
        self.partial=True
        with self.assertRaisesRegex(FeatureUnavailable,'TRACE_SEARCH_INCOMPLETE'):
            Telemetry(self.config,models,httpx.MockTransport(self.handler)).prepare(self.request)
    def test_truncated_search_subdivides_and_deduplicates(self):
        calls=[]
        def get(provider,path,params):
            calls.append(path)
            if path=='/api/search':
                if params['end']-params['start']>15:
                    return {'metrics':{'totalJobs':2,'completedJobs':1},'traces':[]}
                return {'metrics':{'totalJobs':1,'completedJobs':1},'traces':[{'traceID':'a'}]}
            return {'status':'COMPLETE','trace':{'resourceSpans':[]}}
        self.assertEqual(Telemetry(self.config,models).spans(get,'sentrix',1000,1030),[])
        self.assertEqual(calls.count('/api/search'),3)
        self.assertEqual(calls.count('/api/v2/traces/'+'a'.zfill(32)),1)

    def test_only_confirmed_unavailable_deployment_can_lose_partial_samples(self):
        self.config.write_text(json.dumps({'1': self.item | {
            'httpEntryService': 'frontend', 'requireOperationalEvidence': True}}))
        def partial_response(request):
            response = self.handler(request)
            if request.url.host != 'prom':
                return response
            params = request.url.params
            if int(params['start']) != 1300:
                return response
            data = response.json()
            for row in data['data']['result']:
                if row['metric']['deployment'] == 'recommendationservice':
                    row['values'] = row['values'][:1]
            return httpx.Response(200, json=data)
        adapter = Telemetry(self.config, models, httpx.MockTransport(partial_response))
        with patch.object(adapter, 'unavailable_windows', return_value={0:{'paymentservice'}}):
            with self.assertRaisesRegex(FeatureUnavailable,'INSUFFICIENT_METRIC_SAMPLES'):
                adapter.prepare_windows(self.request,(0,),return_edges=True)
        with patch.object(adapter, 'unavailable_windows', return_value={0:{'recommendationservice'}}):
            result = adapter.prepare_windows(self.request,(0,),return_edges=True)[0]
            self.assertEqual(result['operationalSymptom'],'resource_pressure')
            self.assertEqual(result['unavailableDeployments'], ['recommendationservice'])
            self.assertEqual(set(result['nodes']),set(CANDIDATES))

    def test_http_entry_limits_search_but_default_keeps_namespace_scope(self):
        queries = []
        def get(provider,path,params):
            queries.append(params['q'])
            return {'metrics':{'totalJobs':1,'completedJobs':1},'traces':[]}
        adapter = Telemetry(self.config, models)
        adapter.spans(get, 'sentrix', 1000, 1030, 'frontend')
        adapter.spans(get, 'sentrix', 1000, 1030)
        self.assertIn('resource.service.name = "frontend" && kind = server', queries[0])
        self.assertIn('span.http.request.method', queries[0])
        self.assertEqual(queries[1], '{ resource.service.namespace = "sentrix" }')

    def test_unknown_environment_does_not_query(self):
        request=self.request.model_copy(update={'environmentId':2})
        with self.assertRaisesRegex(FeatureUnavailable,'ENVIRONMENT_NOT_CONFIGURED'):
            Telemetry(self.config,models,httpx.MockTransport(self.handler)).prepare(request)
        self.assertEqual(self.responses,[])
    def test_unapproved_baseline_and_unsafe_endpoint_rejected(self):
        for change in ({'baselineApproved':False},{'baselineApproved':'false'},{'prometheus':'http://user:password@prom'},{'baselineEnd':'1970-01-01T00:17:40Z'}):
            self.config.write_text(json.dumps({'1':self.item|change}))
            with self.assertRaises(ValueError):Telemetry(self.config,models)
    def test_log_cap_unstructured_and_scope_are_not_silently_accepted(self):
        source=Telemetry(self.config,models)
        def response(line,labels=None,n=1):
            return lambda *args:{'status':'success','data':{'resultType':'streams','result':[{'stream':labels or {'k8s_namespace_name':'sentrix','k8s_deployment_name':'frontend'},'values':[['1000000000000',line]]*n}]}}
        self.assertIsNone(source.logs(response('plain text'),'sentrix',1000,1030)[0]['err'])
        labels = {'k8s_namespace_name':'sentrix','k8s_deployment_name':'frontend','detected_level':'warn'}
        self.assertEqual(source.logs(response('plain text', labels),'sentrix',1000,1030)[0]['err'], 1)
        with self.assertRaisesRegex(FeatureUnavailable,'LOG_SCOPE_MISMATCH'):source.logs(response('{}',{'k8s_namespace_name':'other'}),'sentrix',1000,1030)
        with self.assertRaisesRegex(FeatureUnavailable,'LOG_QUERY_LIMIT'):source.logs(response('{"level":"info"}',n=5000),'sentrix',1000,1030)
    def test_parent_join_uses_trace_local_ids_and_seconds(self):
        def get(provider,path,params):
            if path=='/api/search':return {'metrics':{'totalJobs':1,'completedJobs':1},'traces':[{'traceID':'a'*32}]}
            raw=[]
            for svc,spanid,parent in [('frontend','1'*16,''),('checkoutservice','2'*16,'1'*16)]:
                raw.append({'resource':{'attributes':[{'key':'service.namespace','value':{'stringValue':'sentrix'}},{'key':'service.name','value':{'stringValue':svc}}]},'scopeSpans':[{'spans':[{'traceId':'a'*32,'spanId':spanid,'parentSpanId':parent,'startTimeUnixNano':'1000000000000','endTimeUnixNano':'1000100000000','status':{'code':2}}]}]})
            return {'status':'COMPLETE','trace':{'resourceSpans':raw}}
        rows=Telemetry(self.config,models).spans(get,'sentrix',1000,1030)
        self.assertEqual(rows[1]['parent_service'],'frontend')
        self.assertAlmostEqual(rows[1]['parent_dur_s'],.1)
        self.assertEqual(rows[1]['err'],1)
    def test_unexported_parent_is_allowed_only_on_configured_http_entry(self):
        adapter = Telemetry(self.config, models)
        span = {'traceId':'a'*32, 'spanId':'1'*16, 'parentSpanId':'2'*16,
                'startTimeUnixNano':'1000000000000','endTimeUnixNano':'1000100000000',
                'kind':'SPAN_KIND_SERVER',
                'attributes':[{'key':'http.method','value':{'stringValue':'GET'}}]}
        def get(provider, path, params):
            if path == '/api/search':
                return {'metrics':{'totalJobs':1,'completedJobs':1},'traces':[{'traceID':'a'*32}]}
            attrs = [{'key':'service.namespace','value':{'stringValue':'sentrix'}},
                     {'key':'service.name','value':{'stringValue':'frontend'}}]
            return {'trace':{'resourceSpans':[{'resource':{'attributes':attrs},
                                               'scopeSpans':[{'spans':[span]}]}]}}
        rows = adapter.spans(get, 'sentrix', 1000, 1030, 'frontend')
        self.assertIsNone(rows[0]['parent_service'])
        self.assertIsNone(rows[0]['parent_dur_s'])
        with self.assertRaisesRegex(FeatureUnavailable, 'TRACE_PARENT_UNAVAILABLE'):
            adapter.spans(get, 'sentrix', 1000, 1030, 'checkoutservice')
        span['kind'] = 'SPAN_KIND_CLIENT'
        with self.assertRaisesRegex(FeatureUnavailable, 'TRACE_PARENT_UNAVAILABLE'):
            adapter.spans(get, 'sentrix', 1000, 1030, 'frontend')

    def test_http_error_and_redirect_are_not_followed(self):
        for status in (302,500):
            transport=httpx.MockTransport(lambda r:httpx.Response(status,headers={'Location':'http://other'}))
            with self.assertRaisesRegex(FeatureUnavailable,'TELEMETRY_UPSTREAM_ERROR'):
                Telemetry(self.config,models,transport).prepare(self.request)
    def test_payload_size_and_deadline_keep_distinct_abstention_reasons(self):
        transport = httpx.MockTransport(lambda request: httpx.Response(200, content=b'x' * (4*1024*1024+1)))
        with self.assertRaisesRegex(FeatureUnavailable, '^TELEMETRY_QUERY_LIMIT$'):
            Telemetry(self.config, models, transport).prepare(self.request)

        clock = SimpleNamespace(monotonic=Mock(side_effect=[0, 1, 46]))
        with patch('telemetry.time', clock), self.assertRaisesRegex(FeatureUnavailable, '^TELEMETRY_BUDGET_EXCEEDED$'):
            Telemetry(self.config, models, transport).prepare(self.request)

    def test_timeout_identifies_store_without_logging_target_or_response(self):
        def handle(request):
            if request.url.host == 'tempo':
                raise httpx.ReadTimeout('redacted-request-value')
            return self.handler(request)
        with self.assertLogs('telemetry', level='WARNING') as log:
            with self.assertRaisesRegex(FeatureUnavailable, '^TELEMETRY_UPSTREAM_ERROR$'):
                Telemetry(self.config, models, httpx.MockTransport(handle)).prepare(self.request)
        self.assertIn('provider=tempo operation=/api/search category=ReadTimeout', log.output[0])
        self.assertNotIn('redacted-request-value', log.output[0])

    def test_transient_timeout_retries_the_same_read(self):
        attempts = []
        def handle(request):
            attempts.append(str(request.url))
            if len(attempts) == 1:
                raise httpx.ReadTimeout('temporary')
            return self.handler(request)
        with self.assertLogs('telemetry', level='WARNING'):
            result = Telemetry(self.config, models, httpx.MockTransport(handle)).prepare(self.request)
        self.assertEqual(attempts[0], attempts[1])
        self.assertIn('detection', result)

    def test_invalid_json_reports_decode_stage(self):
        transport = httpx.MockTransport(lambda request: httpx.Response(200, content=b'invalid'))
        with self.assertLogs('telemetry', level='WARNING') as log:
            with self.assertRaisesRegex(FeatureUnavailable, '^TELEMETRY_UPSTREAM_ERROR$'):
                Telemetry(self.config, models, transport).prepare(self.request)
        self.assertIn('provider=prometheus operation=/api/v1/query_range category=invalid_json', log.output[0])

    def test_wire_ids(self):
        self.assertEqual(wire_id('ERERERERERE='),'1'*16)
        self.assertEqual(wire_id('0'*16),'')
        with self.assertRaises(FeatureUnavailable):wire_id('../path')

if __name__=='__main__':unittest.main()
