"""Bounded, analysis-only store queries; display APIs are deliberately not reused."""
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import base64
import json
import logging
import math
from pathlib import Path
import re
import time
from urllib.parse import urlsplit

import httpx
import pandas as pd
from sentrix_features import FeatureUnavailable, InsufficientMetricSamples, finish_window, prepare_metric_window
from sentrix_features.frozen.schema import CANDIDATES

CAUSE_ROUTING = ('observed-path-v1', 'observed-path-v2')

class Telemetry:
    def __init__(self, config_path, models, transport=None, *, load_references=True):
        self.config=json.loads(Path(config_path).read_text())
        self.references = {}
        self.models=models
        self.transport=transport
        if not isinstance(self.config,dict):
            raise ValueError('Invalid telemetry configuration')
        for key,item in self.config.items():
            if not key.isdigit() or not re.fullmatch(r'[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?',item['namespace']):
                raise ValueError('Invalid telemetry environment')
            if 'httpEntryService' in item and item['httpEntryService'] not in CANDIDATES:
                raise ValueError('Invalid HTTP entry service')
            if 'requireOperationalEvidence' in item and (type(item['requireOperationalEvidence']) is not bool
                    or (item['requireOperationalEvidence'] and not item.get('httpEntryService'))):
                raise ValueError('Live alert confirmation needs an HTTP entry service')
            if 'rankCallTails' in item and (type(item['rankCallTails']) is not bool
                    or (item['rankCallTails'] and not item.get('requireOperationalEvidence'))):
                raise ValueError('Tail ranking needs live operational evidence')
            if 'causeRouting' in item and (item['causeRouting'] not in CAUSE_ROUTING or not item.get('rankCallTails')):
                raise ValueError('Cause routing needs live evidence and measured call tails')
            for name in ('prometheus','tempo','loki'):
                u=urlsplit(item[name])
                if u.scheme not in ('http','https') or not u.hostname or u.username or u.password or u.query or u.fragment or '..' in u.path:
                    raise ValueError('Invalid telemetry endpoint')
            a,b=(datetime.fromisoformat(item[n].replace('Z','+00:00')) for n in ('baselineStart','baselineEnd'))
            if a.utcoffset() is None or b.utcoffset() is None or not 300<=(b-a).total_seconds()<=600 or item.get('baselineApproved') is not True:
                raise ValueError('A 5–10 minute operator-approved healthy baseline is required')

            if load_references and item.get('baselineFile'):
                with Path(item['baselineFile']).open('rb') as stream:
                    content = stream.read(16*1024*1024 + 1)
                if len(content) > 16*1024*1024:
                    raise ValueError('Baseline file is too large')
                data = json.loads(content)
                expected = self.reference_identity(int(key), item)
                if any(data.get(field) != value for field, value in expected.items()):
                    raise ValueError('Baseline does not match telemetry configuration')
                for kind in ('metrics', 'spans', 'logs'):
                    rows = data.get(kind)
                    if not isinstance(rows, list) or any(not a.timestamp() <= row['t'] < b.timestamp() for row in rows):
                        raise ValueError('Baseline rows outside reference interval')
                self.references[key] = data

    @staticmethod
    def reference_identity(environment_id, item):
        return {'environmentId': environment_id, 'namespace': item['namespace'],
                'baselineStart': item['baselineStart'], 'baselineEnd': item['baselineEnd'],
                'httpEntryService': item.get('httpEntryService'),
                'sources': {k: item[k] for k in ('prometheus', 'tempo', 'loki')}}

    @contextmanager
    def reader(self, item, job_id, budget):
        deadline=time.monotonic()+budget
        with httpx.Client(timeout=8,follow_redirects=False,transport=self.transport) as client:
            def read(provider,path,params):
                if time.monotonic()>deadline:
                    raise FeatureUnavailable('TELEMETRY_BUDGET_EXCEEDED')
                operation = 'trace_detail' if path.startswith('/api/v2/traces/') else path

                def upstream_error(category, status=None):
                    logging.getLogger(__name__).warning(
                        'Telemetry query failed provider=%s operation=%s category=%s status=%s job=%s',
                        provider, operation, category, status, job_id
                    )
                    return FeatureUnavailable('TELEMETRY_UPSTREAM_ERROR')

                try:
                    with client.stream('GET',item[provider].rstrip('/')+path,params=params) as response:
                        if response.status_code!=200:
                            raise upstream_error('http_status', response.status_code)
                        chunks=[];size=0
                        for chunk in response.iter_bytes():
                            size+=len(chunk)
                            if time.monotonic()>deadline:
                                raise FeatureUnavailable('TELEMETRY_BUDGET_EXCEEDED')
                            if size>4*1024*1024:
                                raise FeatureUnavailable('TELEMETRY_QUERY_LIMIT')
                            chunks.append(chunk)
                except httpx.HTTPError as error:
                    raise upstream_error(type(error).__name__) from error
                try:
                    return json.loads(b''.join(chunks))
                except ValueError:
                    raise upstream_error('invalid_json') from None
            def get(provider, path, params):
                try:
                    return read(provider, path, params)
                except FeatureUnavailable as error:
                    retryable = isinstance(error.__cause__, (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError))
                    if not retryable or deadline - time.monotonic() < 8:
                        raise
                return read(provider, path, params)
            yield get

    def capture_reference(self, environment_id):
        item = self.config[str(environment_id)]
        a, b = (datetime.fromisoformat(item[n].replace('Z','+00:00')).timestamp()
                for n in ('baselineStart', 'baselineEnd'))
        data = self.reference_identity(environment_id, item)
        with self.reader(item, 'baseline', 300) as get:
            data['metrics'] = self.metrics(get, item['namespace'], a, b)
            # Use analysis-sized queries so a healthy, busy reference does not
            # overflow Loki's response budget or Tempo's trace search limit.
            data['logs'], data['spans'] = [], []
            start = a
            while start < b:
                end = min(start + 30, b)
                data['logs'].extend(self.logs(get, item['namespace'], start, end))
                data['spans'].extend(self.spans(get, item['namespace'], start, end, item.get('httpEntryService')))
                start = end
        return data

    def prepare(self,request):
        return self.prepare_windows(request, (0,))[0]

    def prepare_windows(self, request, offsets, return_edges=False, route_causes=False):
        """Features for each window [start-o, end-o) for o in offsets (multiples of 10 s), reading the stores
        once for the union of the windows. Used with offsets (10, 0) for the two-consecutive-window alarm."""
        item=self.config.get(str(request.environmentId))
        if not item or item['namespace']!=request.namespace:
            raise FeatureUnavailable('TELEMETRY_ENVIRONMENT_NOT_CONFIGURED')
        a,b=(datetime.fromisoformat(item[n].replace('Z','+00:00')).timestamp() for n in ('baselineStart','baselineEnd'))
        start,end=request.windowStart.timestamp(),request.windowEnd.timestamp()
        lead=max(offsets)
        if b>start-lead:
            raise FeatureUnavailable('BASELINE_OVERLAPS_ANALYSIS')
        with self.reader(item, request.jobId, 45) as get:
            reference = self.references.get(str(request.environmentId))
            intervals = ((start-lead, end),) if reference is not None else ((a, b), (start-lead, end))
            metrics = list(reference['metrics']) if reference is not None else []
            for lo, hi in intervals:
                metrics.extend(self.metrics(get, item['namespace'], lo, hi))
            metric_frame = pd.DataFrame(metrics, columns=['t', 'service', 'signal', 'value'])
            unavailable = {}
            if return_edges and item.get('requireOperationalEvidence'):
                unavailable = self.unavailable_windows(get, item['namespace'], end, offsets)
            throttled = (self.throttled_windows(get, item['namespace'], end, offsets)
                         if return_edges and route_causes == 'observed-path-v2' else {})
            metric_windows = []
            for offset in offsets:
                window_end = end - offset
                try:
                    metric_windows.append(prepare_metric_window(metric_frame, start-offset, window_end, a, b))
                except InsufficientMetricSamples as error:
                    logging.getLogger(__name__).warning(
                        'Insufficient metric samples job=%s end=%s counts=%s', request.jobId,
                        datetime.fromtimestamp(window_end, timezone.utc).isoformat(), error.counts or 'no_target_samples'
                    )
                    absent = unavailable.get(offset, set())
                    if not error.counts or not set(error.counts).issubset(absent):
                        raise
                    # A confirmed unavailable deployment can lose cAdvisor mid-window.
                    # Treat only its undersampled signals as missing, as in training.
                    partial = metric_frame['t'].between(start-offset, window_end, inclusive='left')
                    pairs = {(service, signal) for service, signals in error.counts.items() for signal in signals}
                    keys = pd.MultiIndex.from_frame(metric_frame[['service','signal']])
                    usable = metric_frame.loc[~(partial & keys.isin(pairs))]
                    metric_windows.append(prepare_metric_window(usable, start-offset, window_end, a, b))
            spans = list(reference['spans']) if reference is not None else []
            logs = list(reference['logs']) if reference is not None else []
            for lo, hi in intervals:
                spans.extend(self.spans(get, item['namespace'], lo, hi, item.get('httpEntryService')))
                # Four 10-second pages cover the overlapping live decision windows even at peak load.
                for t in range(int(lo), int(hi), 10):
                    logs.extend(self.logs(get, item['namespace'], t, min(t + 10, hi)))
        span_frame = pd.DataFrame(spans, columns=['t','dur_s','service','parent_service','parent_dur_s','err','parent_err'])
        log_frame = pd.DataFrame(logs, columns=['t','service','err'])
        bundles = [finish_window(mw, span_frame, log_frame, self.models.rank_features, self.models.det_features,
                                 return_edges=return_edges) for mw in metric_windows]
        if return_edges and item.get('requireOperationalEvidence'):
            from operational import call_tails, entry_baseline, symptom, tail_reference
            entry = span_frame[(span_frame.service == item['httpEntryService']) & span_frame.parent_service.isna()]
            baseline = entry_baseline(entry, a, b)
            calls = span_frame[span_frame.parent_service.notna() & (span_frame.parent_service != span_frame.service)
                               & span_frame.parent_dur_s.notna()]
            reference_p99 = tail_reference(calls, a, b)
            if route_causes:
                from operational import high_cpu, measured_paths, route_reference
                reference_paths = route_reference(calls, a, b)
            for bundle, (windows, stats), offset in zip(bundles, metric_windows, offsets):
                evidence = symptom(entry, baseline, start-offset, end-offset, (len(windows)-1, stats), bundle['edges'])
                tails = call_tails(calls, reference_p99, start-offset, end-offset)
                if route_causes:
                    direct_cpu = throttled.get(offset, {})
                    bundle['cpuPressure'] = high_cpu(stats, len(windows)-1, direct_cpu)
                    if direct_cpu:
                        bundle['throttledServices'] = sorted(direct_cpu.keys() & bundle['cpuPressure'].keys())
                    paths = measured_paths(calls, reference_paths, start-offset, end-offset)
                    for edge in bundle['edges']:
                        proof = paths.get((edge['source'], edge['target']))
                        if proof:
                            edge['pathEvidence'] = proof
                if item.get('rankCallTails') and evidence != 'resource_pressure':
                    for edge in bundle['edges']:
                        edge.update(tails.get((edge['source'], edge['target']), {}))
                if not evidence and offset in unavailable:
                    evidence = 'deployment_unavailable'
                if not evidence and tails:
                    evidence = 'call_tail_latency'
                bundle['operationalSymptom'] = evidence
                bundle['unavailableDeployments'] = sorted(unavailable.get(offset, ()))
        return bundles

    @staticmethod
    def unavailable_windows(get, namespace, end, offsets):
        # Two actual kube-state-metrics samples must show zero available replicas.
        # Scaling a deployment to zero intentionally is not evidence of an outage.
        labels = '{namespace="' + namespace + '",deployment=~"' + '|'.join(CANDIDATES) + '"}'
        available = 'kube_deployment_status_replicas_available' + labels
        desired = 'kube_deployment_spec_replicas' + labels
        query = (f'(max_over_time({available}[30s]) == 0) and (count_over_time({available}[30s]) >= 2) '
                 f'and (min_over_time({desired}[30s]) > 0) and (count_over_time({desired}[30s]) >= 2)')
        last = int(end) - 1
        try:
            response = get('prometheus', '/api/v1/query_range', {
                'query': query, 'start': last - max(offsets), 'end': last - min(offsets), 'step': 10})
            if response.get('status') != 'success' or response.get('warnings'):
                return {}
            result = {}
            for row in response['data']['result']:
                service = row.get('metric', {}).get('deployment')
                if service not in CANDIDATES:
                    continue
                for t, value in row['values']:
                    offset = last - int(t)
                    if value == '0' and offset in offsets:
                        result.setdefault(offset, set()).add(service)
            return result
        except FeatureUnavailable:
            # Availability is supplemental to the existing trace/resource checks.
            return {}

    @staticmethod
    def throttled_windows(get, namespace, end, offsets):
        """Require fresh CPU and CFS evidence at both 5-second samples before a window closes."""
        last = int(end) - 1
        query = Telemetry.expressions(namespace, throttled_cpu=True)['throttled_cpu_limit_ratio']
        try:
            result = get('prometheus', '/api/v1/query_range', {
                'query':query, 'start':last-max(offsets)-5, 'end':last-min(offsets), 'step':5})
        except FeatureUnavailable:
            return {}
        if result.get('status') != 'success' or result.get('warnings') or result.get('infos'):
            return {}
        by_window = {}
        for row in result['data']['result']:
            service = row.get('metric', {}).get('deployment')
            if service not in CANDIDATES:
                continue
            samples = {}
            for timestamp, value in row['values']:
                ratio = float(value)
                if math.isfinite(ratio) and ratio >= .8:
                    samples[timestamp] = ratio
            for offset in offsets:
                t = last - offset
                if t in samples and t-5 in samples:
                    by_window.setdefault(offset, {})[service] = min(samples[t], samples[t-5])
        return by_window

    @staticmethod
    def expressions(ns, *, throttled_cpu=False):
        labels='namespace="'+ns+'"'
        owners='max by(namespace,pod,replicaset)(label_replace(kube_pod_owner{'+labels+',owner_kind="ReplicaSet",owner_is_controller="true"},"replicaset","$1","owner_name","(.+)"))'
        deployments='max by(namespace,replicaset,deployment)(label_replace(kube_replicaset_owner{'+labels+',owner_kind="Deployment",owner_is_controller="true",owner_name=~"'+'|'.join(CANDIDATES)+'"},"deployment","$1","owner_name","(.+)"))'
        join='('+owners+' * on(namespace,replicaset) group_left(deployment) '+deployments+')'
        def deploy(expr):
            return 'sum by(deployment)(('+expr+') * on(namespace,pod) group_left(deployment) '+join+')'
        def metric(name,fn=None,window='60s'):
            selector=name+'{'+labels+',pod!="",container!="",container!="POD"}'
            value=f'{fn}({selector}[{window}])' if fn else selector
            return 'sum by(namespace,pod)(max by(namespace,pod,container)(('+value+') and (time()-timestamp('+selector+')<5)))'
        cpu=deploy(metric('container_cpu_usage_seconds_total','rate'))
        memory=deploy(metric('container_memory_working_set_bytes'))
        limits={r:deploy('sum by(namespace,pod)(max by(namespace,pod,container)(kube_pod_container_resource_limits{'+labels+',resource="'+r+'"}))') for r in ('cpu','memory')}
        if throttled_cpu:
            short_cpu = deploy(metric('container_cpu_usage_seconds_total', 'irate', '15s'))
            throttled = deploy(metric('container_cpu_cfs_throttled_periods_total', 'rate', '15s'))
            periods = deploy(metric('container_cpu_cfs_periods_total', 'rate', '15s'))
            ratio = f"({short_cpu}) / ({limits['cpu']}>0)"
            # Positive usage alone also occurs in healthy, busy services. CFS measures enforced quota.
            query = (f"({ratio} >= 0.8) and on(deployment) (({throttled}) / ({periods}) >= 0.2) "
                     f"and on(deployment) ({periods} >= 2)")
            return {'throttled_cpu_limit_ratio':query}
        result={'cpu_cores':cpu,'cpu_limit_ratio':'('+cpu+') / ('+limits['cpu']+'>0)','mem_limit_ratio':'('+memory+') / ('+limits['memory']+'>0)'}
        def network(name):
            selector=name+'{'+labels+',pod!="",interface!="lo"}'
            return deploy('sum by(namespace,pod)(max by(namespace,pod,interface)((rate('+selector+'[60s])) and (time()-timestamp('+selector+')<5)))')
        result['net_rx_pkts']=network('container_network_receive_packets_total')
        result['net_tx_pkts']=network('container_network_transmit_packets_total')
        result['net_drop_pkts']='('+network('container_network_receive_packets_dropped_total')+') + ('+network('container_network_transmit_packets_dropped_total')+')'
        return result

    def metrics(self,get,namespace,start,end):
        rows=[]
        for signal,expression in self.expressions(namespace).items():
            root=get('prometheus','/api/v1/query_range',{'query':expression,'start':int(start),'end':int(end)-5,'step':5})
            if root.get('status')!='success' or root.get('warnings') or root.get('infos') or root.get('data',{}).get('resultType')!='matrix':
                raise FeatureUnavailable('METRIC_QUERY_INCOMPLETE')
            for series in root['data']['result']:
                service=series['metric'].get('deployment')
                if service not in CANDIDATES:
                    raise FeatureUnavailable('METRIC_SCOPE_MISMATCH')
                for t,v in series['values']:
                    t=float(t);v=float(v)
                    if not start<=t<end or t%5:
                        raise FeatureUnavailable('METRIC_TIME_MISMATCH')
                    if math.isfinite(v):rows.append({'t':t,'service':service,'signal':signal,'value':v})
                    if len(rows)>10000:raise FeatureUnavailable('METRIC_QUERY_LIMIT')
        return rows

    def logs(self,get,namespace,start,end):
        root=get('loki','/loki/api/v1/query_range',{'query':'{k8s_namespace_name="'+namespace+'",k8s_deployment_name=~"'+'|'.join(CANDIDATES)+'"}',
                'start':int(start*1e9),'end':int(end*1e9)-1,'direction':'forward','limit':5000})
        if root.get('status')!='success' or root.get('warnings') or root.get('data',{}).get('resultType')!='streams':
            raise FeatureUnavailable('LOG_QUERY_INCOMPLETE')
        rows=[]
        for stream in root['data']['result']:
            labels=stream['stream'];svc=labels.get('k8s_deployment_name')
            if labels.get('k8s_namespace_name')!=namespace or svc not in CANDIDATES:
                raise FeatureUnavailable('LOG_SCOPE_MISMATCH')
            for t,line in stream['values']:
                t=int(t)/1e9
                if not start<=t<end:raise FeatureUnavailable('LOG_TIME_MISMATCH')
                # Frozen training logs require structured error/level; unstructured is unknown.
                try:
                    entry = json.loads(line)
                except ValueError:
                    entry = None
                level = None
                if isinstance(entry, dict):
                    level = entry.get('level') or entry.get('severity') or entry.get('severity_text')
                level = str(level or labels.get('detected_level', '')).strip().lower()
                if isinstance(entry, dict) and entry.get('error') not in (None, '', False):
                    err = 1
                elif level in ('error','err','warn','warning','fatal','critical','severe'):
                    err = 1
                elif level in ('info','information','debug','trace','notice'):
                    err = 0
                else:
                    err = None
                rows.append({'t':t,'service':svc,'err':err})
        if len(rows)>=5000:raise FeatureUnavailable('LOG_QUERY_LIMIT')
        return rows

    def spans(self,get,namespace,start,end,http_entry_service=None):
        scope = 'resource.service.namespace = "' + namespace + '"'
        if http_entry_service is not None:
            scope += ' && resource.service.name = "' + http_entry_service + '" && kind = server'
            scope += ' && (span.http.method != nil || span.http.request.method != nil)'
        ids=set();queries=0
        def search(lo,hi):
            nonlocal queries
            queries+=1
            if queries>16:raise FeatureUnavailable('TRACE_QUERY_LIMIT')
            root=get('tempo','/api/search',{'q':'{ '+scope+' }','start':int(lo),'end':int(hi),'limit':200})
            metrics=root.get('metrics',{});found=root.get('traces',[])
            complete=('completedJobs' in metrics and 'totalJobs' in metrics and metrics['completedJobs']==metrics['totalJobs'] and root.get('status') not in ('PARTIAL',1,'1'))
            if not complete or len(found)>=200:
                # Tempo can stop searching once its limit is met. Query smaller complete ranges.
                if hi-lo<=15:raise FeatureUnavailable('TRACE_SEARCH_INCOMPLETE')
                mid=(int(lo)+int(hi))//2
                search(lo,mid);search(mid,hi)
                return
            for row in found:
                trace_id=row['traceID']
                if not re.fullmatch('[0-9a-fA-F]{1,32}',trace_id) or int(trace_id,16)==0:raise FeatureUnavailable('INVALID_TRACE_ID')
                ids.add(trace_id.lower().zfill(32))
            if len(ids)>500:raise FeatureUnavailable('TRACE_QUERY_LIMIT')
        search(start,end)
        def read(trace_id):
            data=get('tempo','/api/v2/traces/'+trace_id,{})
            if str(data.get('status','COMPLETE')) not in ('COMPLETE','0'):
                raise FeatureUnavailable('TRACE_DETAIL_INCOMPLETE')
            raw=[]
            for batch in data['trace'].get('resourceSpans',data['trace'].get('batches',[])):
                attrs={a['key']:a['value'].get('stringValue') for a in batch['resource']['attributes']}
                if attrs.get('service.namespace')!=namespace:raise FeatureUnavailable('TRACE_SCOPE_MISMATCH')
                svc=attrs.get('service.name')
                for scope in batch.get('scopeSpans',batch.get('instrumentationLibrarySpans',[])):
                    for span in scope['spans']:
                        begin=int(span['startTimeUnixNano'])/1e9;finish=int(span['endTimeUnixNano'])/1e9
                        if finish<begin:raise FeatureUnavailable('INVALID_SPAN_TIME')
                        if wire_id(span['traceId'],16)!=trace_id.lower() or not wire_id(span['spanId']):raise FeatureUnavailable('TRACE_ID_MISMATCH')
                        entry_http = (svc == http_entry_service
                                      and str(span.get('kind')) in ('2', 'SPAN_KIND_SERVER')
                                      and any(a.get('key') in ('http.method', 'http.request.method')
                                              and a.get('value', {}).get('stringValue')
                                              for a in span.get('attributes', [])))
                        raw.append({'entry_http':entry_http,'id':wire_id(span['spanId']),'parent':wire_id(span.get('parentSpanId','')),'t':begin,'dur_s':finish-begin,'service':svc,
                            'err':int(str(span.get('status',{}).get('code',0)) in ('2','STATUS_CODE_ERROR'))})
            if len(raw)>5000:raise FeatureUnavailable('TRACE_DETAIL_LIMIT')
            byid={s['id']:s for s in raw}
            if len(byid)!=len(raw):raise FeatureUnavailable('DUPLICATE_SPAN')
            for span in raw:
                seen=set();cursor=span['id']
                while cursor in byid:
                    if cursor in seen:raise FeatureUnavailable('TRACE_PARENT_CYCLE')
                    seen.add(cursor);cursor=byid[cursor]['parent']
            rows=[]
            for s in raw:
                if s['service'] not in CANDIDATES or not start<=s['t']<end:continue
                parent=byid.get(s['parent'])
                # A traced external shopper supplies a parent ID without exporting its own span.
                # Only the configured inbound HTTP entry can terminate at this boundary.
                if s['parent'] and parent is None and not s['entry_http']:
                    raise FeatureUnavailable('TRACE_PARENT_UNAVAILABLE')
                rows.append({k:s[k] for k in ('t','dur_s','service','err')} | {'parent_service':parent['service'] if parent else None,'parent_dur_s':parent['dur_s'] if parent else None,'parent_err':parent['err'] if parent else None})
            return rows
        rows=[]
        with ThreadPoolExecutor(max_workers=4) as pool:
            pending = [pool.submit(read, trace_id) for trace_id in sorted(ids)]
            try:
                for result in as_completed(pending):
                    rows.extend(result.result())
                    if len(rows)>50000:raise FeatureUnavailable('TRACE_DETAIL_LIMIT')
            finally:
                for result in pending:
                    result.cancel()
        return rows


def wire_id(value,byte_length=8):
    if not value:return ''
    try:
        result=value.lower() if re.fullmatch('[0-9a-fA-F]{'+str(byte_length*2)+'}',value) else base64.b64decode(value,validate=True).hex()
        if len(result)!=byte_length*2:raise ValueError()
        return '' if result=='0'*(byte_length*2) else result
    except ValueError:raise FeatureUnavailable('INVALID_SPAN_ID') from None
