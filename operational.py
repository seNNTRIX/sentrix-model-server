"""Opt-in live alert policy. Input units are seconds, fractions of a limit, and entry spans."""
from statistics import median

from sentrix_features.frozen.schema import CANDIDATES


def delayed(current, baseline):
    return (current is not None and baseline is not None
            and current >= baseline * 1.5 and current - baseline >= 0.020)


def symptom(entry, baseline, start, end, stats, edges):
    """Return an observed symptom, False for sufficient healthy coverage, or None for unknown."""
    index, rows = stats
    complete = True
    for service in CANDIDATES:
        row = rows.get((index, service), {})
        for signal, limit in (('cpu_limit_ratio', 0.80), ('mem_limit_ratio', 0.90)):
            if row.get(signal + '_n', 0) < 4:
                complete = False
            elif row[signal + '_mean'] >= limit:
                return 'resource_pressure'
    for edge in edges:
        if delayed(edge['p90'], edge['base_p90']):
            return 'call_latency'
        if (edge['calls'] or 0) >= 1 and edge['err'] is not None and edge['base_err'] is not None:
            if edge['err'] - edge['base_err'] >= 0.02:
                return 'call_errors'
    current = entry[entry.t.between(start, end, inclusive='left')]
    if len(current) < 20 or not baseline:
        return None
    count, latency, errors = baseline
    if len(current) >= 2 * count:
        return 'entry_traffic'
    if delayed(float(current.dur_s.quantile(.9)), latency):
        return 'entry_latency'
    if current.err.mean() - errors >= .02:
        return 'entry_errors'
    return False if complete else None


def entry_baseline(entry, start, end):
    windows = [entry[entry.t.between(t, t + 30, inclusive='left')]
               for t in range(int(start), int(end) - 29, 30)]
    if len(windows) < 4 or any(len(w) < 20 for w in windows):
        return None
    return (median(len(w) for w in windows), median(float(w.dur_s.quantile(.9)) for w in windows),
            median(float(w.err.mean()) for w in windows))


def edge_p99(calls, keys):
    # Pair caller and callee durations before computing the percentile.
    samples = calls.assign(outside_s=(calls.parent_dur_s - calls.dur_s).clip(lower=0))
    groups = samples.groupby(keys)
    return groups[['parent_dur_s', 'outside_s']].quantile(.99)[groups.size() >= 100]


def tail_reference(calls, start, end):
    baseline = calls[calls.t.between(start, end, inclusive='left')]
    if baseline.empty:
        return {}
    bins = ((baseline.t - start) // 30).rename('bin')
    estimates = edge_p99(baseline, ['parent_service', 'service', bins])
    by_edge = estimates.groupby(level=['parent_service', 'service'])
    return by_edge.median()[by_edge.size() >= 4].to_dict('index')


def call_tails(calls, reference, start, end):
    current = calls[calls.t.between(start, end, inclusive='left')]
    if current.empty or not reference:
        return {}
    result = {}
    for edge, row in edge_p99(current, ['parent_service', 'service']).iterrows():
        base = reference.get(edge)
        if base and delayed(row.parent_dur_s, base['parent_dur_s']):
            result[edge] = dict(p99=row.parent_dur_s, base_p99=base['parent_dur_s'],
                                outside_p99=row.outside_s, base_outside_p99=base['outside_s'])
    return result
