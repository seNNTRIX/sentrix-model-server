"""Root-cause candidates for an alarmed window pair (contract sentrix-analysis-v1-draft, kinds NODE and EDGE).

NODE: frozen v2 Random Forest probability, averaged over the two alarmed windows (the offline case score is
      the mean of window scores, sentrix-ml evaluation/aggregate.py).
EDGE: frozen statistical edge score (sentrix-ml evaluation/edge_rank.py): in each window, percentile rank among
      baseline-observed edges of |log((p90+eps)/(base+eps))| and of (err - base err), score = the larger;
      averaged over the two windows.
The model does not classify the fault type (METHOD-FREEZE-v2: not done), so faultType names the candidate
category only. Display order (not evaluated): edge candidates come first when the strongest edge changed
clearly (p90 at least 1.5x or error rate +5 %p) while its callee's own processing time did not; otherwise
service candidates come first.
"""
import math

import numpy as np
import pandas as pd
from sentrix_features.frozen.compute import EPS_LAT
from operational import delayed

N_NODE, N_EDGE = 3, 2
STRONG_LR = math.log(1.5)
STRONG_ERR = 0.05
NODE_TYPE = '서비스 내부 이상 후보 (CPU·Pod 계열)'
EDGE_TYPE = '호출 경로 이상 후보 (지연·손실 계열)'

METRIC_NAMES = {'cpu_cores': 'CPU 사용량', 'cpu_limit_ratio': 'CPU 한도 대비 사용률',
                'mem_limit_ratio': '메모리 한도 대비 사용률', 'net_rx_pkts': '받은 패킷 수',
                'net_tx_pkts': '보낸 패킷 수', 'net_drop_pkts': '버려진 패킷 수'}


def describe(feature, value):
    """One Korean evidence line for a relative feature value, or None."""
    if value is None or not math.isfinite(value):
        return None
    for sig, name in METRIC_NAMES.items():
        if feature == f'f_cm_{sig}_dmean':
            return f'{name} 구간 평균이 평소 대비 {value:+.1f} (평소 변동폭 단위)'
        if feature == f'f_cm_{sig}_dmax':
            return f'{name} 구간 최대값이 평소 대비 {value:+.1f} (평소 변동폭 단위)'
    ratio = math.exp(value)
    lines = {'f_ct_in_rate_lr': f'들어오는 호출 수가 평소의 {ratio:.2f}배',
             'f_ct_in_p50_lr': f'요청 처리 시간 p50이 평소의 {ratio:.2f}배',
             'f_ct_in_p90_lr': f'요청 처리 시간 p90이 평소의 {ratio:.2f}배',
             'f_ct_out_p90_lr': f'이 서비스가 호출하는 경로의 지연 p90(최대)이 평소의 {ratio:.2f}배',
             'f_ct_in_edge_p90_lr': f'이 서비스로 들어오는 호출 경로의 지연 p90(최대)이 평소의 {ratio:.2f}배',
             'f_ct_in_err_d': f'들어오는 호출 오류율이 평소 대비 {value*100:+.1f}%p'}
    return lines.get(feature)


def node_evidence(features, limit=3):
    scored = []
    for name, value in features.items():
        text = describe(name, value)
        if text is None:
            continue
        size = abs(value) if not name.endswith('_lr') else abs(value) * 3   # log ratio 0.33 ~ robust delta 1
        if name == 'f_ct_in_err_d':
            size = abs(value) * 20
        scored.append((size, text))
    scored.sort(key=lambda x: -x[0])
    return [t for s, t in scored[:limit] if s > 0] or ['평소 대비 뚜렷한 단일 지표 변화 없음 (여러 지표 조합으로 산출)']


def edge_window_scores(edges):
    """{(src, dst): score} for one window, frozen statistical edge rule."""
    if not edges:
        return {}, {}
    e = pd.DataFrame(edges)
    e['lr_abs'] = np.abs(np.log((e['p90'].astype(float) + EPS_LAT) / (e['base_p90'].astype(float) + EPS_LAT)))
    e['err_d'] = e['err'].astype(float) - e['base_err'].astype(float)
    ranks = pd.concat([e['lr_abs'].rank(pct=True), e['err_d'].rank(pct=True)], axis=1).max(axis=1, skipna=True)
    keys = list(zip(e['source'], e['target']))
    detail = {k: r for k, r in zip(keys, e.to_dict('records'))}
    return {k: float(v) for k, v in zip(keys, ranks) if np.isfinite(v)}, detail


def edge_evidence(d):
    lines = []
    if d.get('p99') is not None and math.isfinite(d['p99']):
        lines.append(f"호출 지연 p99 {d['base_p99']*1000:.1f} → {d['p99']*1000:.1f} ms, "
                     f"수신 처리 외 시간 p99 {d['base_outside_p99']*1000:.1f} → {d['outside_p99']*1000:.1f} ms")
    if d.get('p90') is not None and d.get('base_p90') is not None:
        lines.append(f"호출 지연 p90 {d['base_p90']*1000:.0f} ms → {d['p90']*1000:.0f} ms")
    if d.get('err') is not None and d.get('base_err') is not None:
        lines.append(f"호출 오류율 {d['base_err']*100:.1f}% → {d['err']*100:.1f}%")
    if d.get('calls') is not None:
        lines.append(f"현재 30초 구간 호출 {round(30*d['calls'])}건")
    return lines or ['호출 통계 변화로 산출']


def node_candidates(windows, unavailable=(), cpu_leader=None):
    prev, cur = windows
    services = sorted(set(prev['probs']) & set(cur['probs']))
    node_score = {s: (prev['probs'][s] + cur['probs'][s]) / 2 for s in services}
    unavailable = set(unavailable) & set(cur['features']['nodes'])
    # A shared loss of availability alone cannot distinguish the initiating service.
    outage = next(iter(unavailable)) if len(unavailable) == 1 else None
    nodes = sorted(node_score, key=lambda s: (-node_score[s], s))
    if outage is not None:
        nodes = [outage] + [s for s in nodes if s != outage]
    elif cpu_leader in node_score:
        nodes = [cpu_leader] + [s for s in nodes if s != cpu_leader]
    node_items = []
    for service in nodes[:N_NODE]:
        score = node_score.get(service)
        evidence = node_evidence(cur['features']['nodes'][service]) if score is not None else []
        if service in unavailable:
            evidence.insert(0, 'Kubernetes에서 최근 30초간 목표 복제본은 1개 이상, 가용 복제본은 0개로 관측됐습니다.')
            if len(unavailable) > 1:
                evidence.append(f'같은 구간의 서비스 {len(unavailable)}개에서 가용 중단이 관측됐습니다.')
        if score is None:
            # The contract requires a numeric score. All desired replicas were unavailable.
            score = 1.0
            evidence.append('모델 입력 부족으로 이 후보의 점수는 목표 대비 가용 복제본 손실률(100%)을 표시합니다.')
        node_items.append({'kind': 'NODE', 'service': service, 'source': None, 'target': None,
                           'faultType': NODE_TYPE, 'score': float(score), 'evidence': evidence})
    return node_items, outage

def candidates(windows, unavailable=()):
    """Original mixed-family ranking, kept for frozen and previously deployed model versions."""
    prev, cur = windows
    node_items, outage = node_candidates(windows, unavailable)
    s_prev, _ = edge_window_scores(prev['features'].get('edges', []))
    s_cur, detail = edge_window_scores(cur['features'].get('edges', []))
    keys = sorted(set(s_prev) & set(s_cur))
    edge_score = {k: (s_prev[k] + s_cur[k]) / 2 for k in keys}
    # Promote a measured path individually. Other edges retain the original node/edge order.
    tail_delta = {k: detail[k]['outside_p99'] - detail[k]['base_outside_p99'] for k in keys
                  if delayed(detail[k].get('outside_p99'), detail[k].get('base_outside_p99'))
                  and cur['features']['nodes'].get(k[1], {}).get('f_ct_in_p90_lr') is not None
                  and cur['features']['nodes'][k[1]]['f_ct_in_p90_lr'] < STRONG_LR}
    legacy_edges = sorted(edge_score.items(), key=lambda x: (-x[1], x[0]))[:N_EDGE]
    edges = (sorted(edge_score.items(), key=lambda x: (-tail_delta.get(x[0], 0), -x[1], x[0]))[:N_EDGE]
             if tail_delta else legacy_edges)
    edge_items = [{'kind': 'EDGE', 'service': None, 'source': k[0], 'target': k[1], 'faultType': EDGE_TYPE,
                   'score': float(p), 'evidence': edge_evidence(detail[k])} for k, p in edges]

    edge_first = False
    if legacy_edges:
        d = detail[legacy_edges[0][0]]
        strong = (d['lr_abs'] >= STRONG_LR) or (np.isfinite(d['err_d']) and d['err_d'] >= STRONG_ERR)
        callee = cur['features']['nodes'].get(legacy_edges[0][0][1], {}).get('f_ct_in_p90_lr')
        edge_first = bool(strong and callee is not None and callee < STRONG_LR)
    items = edge_items + node_items if edge_first else node_items + edge_items
    items.sort(key=lambda item: (outage is not None and item['service'] != outage,
                                 (item['source'], item['target']) not in tail_delta))
    if items:
        items[0]['evidence'] = list(items[0]['evidence']) + [priority_reason(
            items[0], outage, tail_delta, edge_first, legacy_edges, detail if legacy_edges else {}, cur)]
    return [{'rank': i + 1, **item} for i, item in enumerate(items)]


PRIORITY_PREFIX = '우선 확인 이유: '


def priority_reason(first, outage, tail_delta, edge_first, legacy_edges, detail, cur):
    """Why the overall first candidate is shown first (display rule, not an evaluated ranking). Node and edge
    scores are on different scales, so the order between the two groups follows these rules, not the numbers."""
    if outage is not None and first['service'] == outage:
        why = 'Kubernetes에서 이 서비스만 가용 Pod 0개로 관측돼, 모델 점수와 관계없이 먼저 확인합니다.'
    elif first['kind'] == 'EDGE' and (first['source'], first['target']) in tail_delta:
        why = ('이 경로에서 도착 서비스 처리 밖의 호출 지연 p99가 평소의 1.5배 이상, 20 ms 이상 늘었고 '
               '도착 서비스 자체 처리 시간 p90은 1.5배 미만이라 서비스보다 경로를 먼저 확인합니다.')
    elif first['kind'] == 'EDGE' and edge_first:
        why = ('가장 크게 변한 경로가 뚜렷하게 변했고(호출 지연 p90 1.5배 이상 또는 오류율 +5%p 이상) '
               '도착 서비스 자체 처리 시간 p90은 1.5배 미만이라 서비스보다 경로를 먼저 확인합니다.')
    elif not legacy_edges:
        why = '비교할 호출 경로 후보가 없어 서비스 모델 점수 1위를 먼저 확인합니다.'
    else:
        d = detail[legacy_edges[0][0]]
        strong = (d['lr_abs'] >= STRONG_LR) or (np.isfinite(d['err_d']) and d['err_d'] >= STRONG_ERR)
        if strong:
            why = ('경로 변화는 뚜렷하지만 그 경로가 도착하는 서비스 자체 처리 시간도 1.5배 이상 늘어, '
                   '서비스 내부를 먼저 확인합니다.')
        else:
            why = ('가장 크게 변한 경로도 호출 지연 p90 1.5배·오류율 +5%p 기준에 못 미쳐, '
                   '서비스 모델 점수 1위를 먼저 확인합니다.')
    return PRIORITY_PREFIX + why


def select_family(bundles, symptoms):
    current = bundles[-1]
    unavailable = current.get('unavailableDeployments', [])
    if unavailable:
        return [], None, '분석 기준 · 가용 복제본이 0개로 관측된 서비스가 있어 서비스 내부 원인을 분석했습니다.'
    pressure = current.get('cpuPressure', {})
    if pressure:
        if len(pressure) == 1:
            service, (baseline, cpu) = next(iter(pressure.items()))
            if service in current.get('throttledServices', ()):
                return [], service, (f'분석 기준 · {service}의 평소 CPU 사용률은 한도의 {baseline:.0%}였습니다. '
                                     f'최근 두 표본 모두 한도의 {cpu:.0%} 이상을 사용했고, CPU 할당 주기의 20% 이상에서 실행이 제한됐습니다.')
            return [], service, f'분석 기준 · {service}의 CPU 한도 대비 사용률이 {baseline:.0%}에서 {cpu:.0%}로 올랐습니다.'
        return [], None, '분석 기준 · 여러 서비스에서 CPU 포화가 관측되어 서비스별 지표를 비교했습니다.'
    paths = [edge for edge in current['edges'] if edge.get('pathEvidence')]
    if paths:
        return paths, None, None
    if 'entry_traffic' in symptoms:
        return [], None, '분석 기준 · 진입 요청량이 증가해 서비스별 부하 변화를 비교했습니다.'
    return [], None, '분석 기준 · 수신 처리 외 구간의 지연 증가를 확인할 근거가 부족해 서비스별 지표를 비교했습니다.'


def measured_edge_candidates(bundles, paths):
    before, _ = edge_window_scores(bundles[0]['edges'])
    now, _ = edge_window_scores(bundles[1]['edges'])
    scored = []
    for edge in paths:
        key = (edge['source'], edge['target'])
        if key not in before or key not in now:
            continue
        score = (before[key] + now[key]) / 2
        proof = edge['pathEvidence']
        reason = (f"분석 기준 · 수신 처리 외 p{proof['percentile']}이 {proof['before']*1000:.1f} → {proof['after']*1000:.1f} ms로 늘었고, "
                  f"같은 호출의 수신 처리 시간은 {proof['calleeBefore']*1000:.1f} → {proof['calleeAfter']*1000:.1f} ms였습니다.")
        scored.append((proof['growth'], score, key, {'kind':'EDGE', 'source':key[0], 'target':key[1], 'service':None,
                      'faultType':EDGE_TYPE, 'score':score, 'evidence':[reason, *edge_evidence(edge)]}))
    scored.sort(key=lambda item: (-item[0], -item[1], item[2]))
    return [item for _, _, _, item in scored[:N_EDGE]]
