"""Demo times from feature-file availability only (rule fixed before looking at model results; README "시연 시각 규칙").

  during: first windowEnd E with onset+60 <= E <= removal where E.json and (E-10).json both exist
  before: last  windowEnd E with E <= onset-30 where E.json and (E-10).json both exist
Dashboard "발생 시각" = windowStart = E-30.
With a 4th argument ALIGN (e.g. 30), only windowEnds that are multiples of ALIGN are candidates (core floors the
incident time to a 30 s boundary; README "B fold 2 시연 계획"). An optional 5th argument limits to those case_ids
(comma-separated).

  python3 demo/select_times.py demo/replay-cases.json demo/replay/1 demo/demo-times.json
  python3 demo/select_times.py demo/replay-cases.json demo/replay/1 demo/demo-times-b-fold2.json 30 <ids>
"""
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
import sys

KST = timezone(timedelta(hours=9))


def fmt(t, tz):
    return datetime.fromtimestamp(t, tz).strftime('%Y-%m-%d %H:%M:%S')


def main(manifest, folder, out, align='10', only=''):
    folder = Path(folder)
    align, only = int(align), set(filter(None, only.split(',')))
    have = lambda e: e % align == 0 and (folder/f'{e}.json').exists() and (folder/f'{e - 10}.json').exists()
    rows = []
    for c in json.loads(Path(manifest).read_text())['cases']:
        if only and c['case_id'] not in only:
            continue
        on, rm = c['onset_unix'], c['removal_unix']
        during = [e for e in range(math.ceil((on + 60) / 10) * 10, math.floor(rm / 10) * 10 + 1, 10) if have(e)]
        before = [e for e in range(math.floor((on - 30) / 10) * 10, math.ceil((on - 600) / 10) * 10, -10) if have(e)]
        row = {'case_id': c['case_id'], 'fault': c['fault'], 'root_cause': c['root_cause']}
        for name, found in (('during', during[:1]), ('before', before[:1])):
            row[name] = None if not found else {'windowEnd_unix': found[0], 'windowStart_utc': fmt(found[0] - 30, timezone.utc),
                                                'windowStart_kst': fmt(found[0] - 30, KST), 'windowEnd_kst': fmt(found[0], KST)}
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False))
    Path(out).write_text(json.dumps(rows, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main(*sys.argv[1:])
