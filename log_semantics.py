"""Live log semantic view: which log sentences are new compared with the approved healthy baseline.

Evidence only. It never changes /v1/analyses decisions or candidate ranks (sentrix-collection R8, PREREG
experiments/20261116-log-semantic-r8: adding log-semantic distance to the ranker gave no difference on 22 cases).

Pipeline per request (environment from SENTRIX_TELEMETRY_CONFIG, same namespace and Loki as /v1/analyses):
  Loki lines -> body text (+ error field) -> mask (identifiers, addresses, times, numbers, service names) ->
  MiniLM vector (all-MiniLM-L6-v2 at a pinned revision, one vector per unique masked sentence, cached) ->
  2-D position from a UMAP map fitted once on the baseline sentences of that environment.
"New" = the sentence never appeared for that service in the baseline window (telemetry.json baselineStart/End,
the same healthy period the detector uses). Distance = 1 - max cosine similarity to that service's baseline sentences.

extract_text / mask are copied unchanged from sentrix-collection features/log_semantic.py (R8 preprocessing).
"""
from contextlib import contextmanager
from datetime import datetime
import json
import math
from pathlib import Path
import re
import threading

import numpy as np
from sentrix_features import FeatureUnavailable
from sentrix_features.frozen.schema import CANDIDATES
from minilm_snapshot import MODEL_NAME, MODEL_REVISION, verify

SEED = 20261116
LOKI_LIMIT = 5000
MAX_POINTS = 400
ERROR_LEVELS = {'error', 'err', 'warn', 'warning', 'fatal', 'critical', 'severe'}

# ---------------------------------------------------------------- R8 preprocessing (unchanged copy)
ERROR_KEYS = ('error', 'err', 'exception')
BODY_KEYS = ('message', 'msg', 'log')


def extract_text(message, error=None):
    body, err = message if isinstance(message, str) else '', error
    s = body.strip()
    if s.startswith('{'):
        try:
            obj = json.loads(s)
        except ValueError:
            obj = None
        if isinstance(obj, dict):
            body = next((str(obj[k]) for k in BODY_KEYS if obj.get(k) not in (None, '')), s)
            if err in (None, ''):
                err = next((obj[k] for k in ERROR_KEYS if obj.get(k) not in (None, '')), None)
    if isinstance(err, (dict, list)):
        err = json.dumps(err, sort_keys=True)
    if err is not None and not (isinstance(err, float) and math.isnan(err)) and str(err).strip():
        return f'{body.strip()} | {str(err).strip()}'
    return body.strip()


_SERVICE_RE = re.compile(r'\b(' + '|'.join(sorted((re.escape(c) for c in CANDIDATES), key=len, reverse=True))
                         + r'|redis)\b', re.I)
_MASKS = [
    (re.compile(r'[\w.+-]+@[\w-]+(\.[\w-]+)+'), '<EMAIL>'),
    (re.compile(r'\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b', re.I), '<ID>'),
    (re.compile(r'\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(\.\d+)?(Z|[+-]\d{2}:?\d{2})?\b'), '<TIME>'),
    (re.compile(r'\b\d{1,3}(\.\d{1,3}){3}(:\d+)?\b'), '<IP>'),
    (re.compile(r'\b[\w-]+-[0-9a-f]{8,10}-[0-9a-z]{5}\b'), '<POD>'),
    (re.compile(r'\b[0-9a-f]{16,}\b', re.I), '<ID>'),
    (re.compile(r'\b(?=[A-Z0-9]*\d)[A-Z0-9]{8,}\b'), '<ID>'),
    (re.compile(r'\$?\d+\.\d+\b'), '<NUM>'),
    (re.compile(r'\b\d{3,}\b'), '<NUM>'),
]
_HTTP_STATUS = re.compile(r'\b(status|code)[ =:]+([1-5]\d\d)\b', re.I)


def mask(text):
    keep = {}

    def _keep(m):
        key = f'__KEEP{len(keep)}__'
        keep[key] = m.group(0)
        return key

    t = _HTTP_STATUS.sub(_keep, text)
    for rx, rep in _MASKS:
        t = rx.sub(rep, t)
    t = _SERVICE_RE.sub('<SERVICE>', t)
    for k, v in keep.items():
        t = t.replace(k, v)
    return re.sub(r'\s+', ' ', t).strip()


# ---------------------------------------------------------------- encoders and projection
class MiniLMEncoder:
    def __init__(self, path=None):
        from sentence_transformers import SentenceTransformer
        from huggingface_hub import snapshot_download
        try:
            folder = Path(path or snapshot_download(MODEL_NAME, revision=MODEL_REVISION, local_files_only=True))
            verify(folder)
        except OSError:
            raise FeatureUnavailable('LOG_MODEL_NOT_AVAILABLE') from None
        except ValueError:
            raise FeatureUnavailable('LOG_MODEL_INVALID') from None
        try:
            self.model = SentenceTransformer(str(folder), device='cpu', local_files_only=True,
                                             model_kwargs={'use_safetensors': True})
        except (OSError, ValueError, RuntimeError):
            raise FeatureUnavailable('LOG_MODEL_INVALID') from None
        self.model.max_seq_length = 256

    def __call__(self, texts):
        return self.model.encode(list(texts), batch_size=128, normalize_embeddings=True, convert_to_numpy=True,
                                 show_progress_bar=False)


class Projection:
    """UMAP (cosine) fitted on baseline vectors; new vectors are placed with transform. PCA when umap is not installed."""
    def __init__(self, vectors):
        self.kind = 'pca'
        n = len(vectors)
        try:
            import umap
        except ImportError:
            umap = None
        # A two-dimensional spectral initialization needs at least four baseline sentences.
        if umap is not None and n >= 4:
            self.model = umap.UMAP(n_components=2, metric='cosine', n_neighbors=min(15, n - 1), min_dist=0.1,
                                   random_state=SEED).fit(vectors)
            self.kind = 'umap'
        else:
            self.mean = vectors.mean(axis=0)
            _, _, vt = np.linalg.svd(vectors - self.mean, full_matrices=False)
            self.components = vt[:2]

    def __call__(self, vectors):
        if len(vectors) == 0:
            return np.zeros((0, 2))
        if self.kind == 'umap':
            return np.asarray(self.model.transform(vectors), dtype=float)
        return (vectors - self.mean) @ self.components.T


# ---------------------------------------------------------------- service
def parse_time(text):
    return datetime.fromisoformat(text.replace('Z', '+00:00')).timestamp()


class LogSemantics:
    def __init__(self, telemetry, encoder_factory=None, projection_factory=Projection):
        self.telemetry = telemetry
        self.encoder_factory = encoder_factory or MiniLMEncoder
        self.projection_factory = projection_factory
        self.encoder = None
        self.vectors = {}
        self.baselines = {}
        self.lock = threading.Lock()

    # Loki ---------------------------------------------------------
    def read_lines(self, get, namespace, start, end, depth=0):
        """All candidate-service log lines in [start, end); splits the range while Loki returns its line limit."""
        root = get('loki', '/loki/api/v1/query_range', {
            'query': '{k8s_namespace_name="' + namespace + '",k8s_deployment_name=~"' + '|'.join(CANDIDATES) + '"}',
            'start': int(start * 1e9), 'end': int(end * 1e9) - 1, 'direction': 'forward', 'limit': LOKI_LIMIT})
        if root.get('status') != 'success' or root.get('warnings') or root.get('data', {}).get('resultType') != 'streams':
            raise FeatureUnavailable('LOG_QUERY_INCOMPLETE')
        rows = []
        for stream in root['data']['result']:
            labels = stream['stream']
            svc = labels.get('k8s_deployment_name')
            if labels.get('k8s_namespace_name') != namespace or svc not in CANDIDATES:
                raise FeatureUnavailable('LOG_SCOPE_MISMATCH')
            for t, line in stream['values']:
                t = int(t) / 1e9
                if not start <= t < end:
                    raise FeatureUnavailable('LOG_TIME_MISMATCH')
                rows.append((t, svc, line, labels.get('detected_level', '')))
        if len(rows) >= LOKI_LIMIT:
            if end - start <= 1 or depth > 12:
                raise FeatureUnavailable('LOG_QUERY_LIMIT')
            mid = (start + end) / 2
            return self.read_lines(get, namespace, start, mid, depth + 1) + self.read_lines(get, namespace, mid, end, depth + 1)
        return rows

    @staticmethod
    def sentences(rows):
        """(service, masked text, error flag) per line, in time order; empty texts dropped."""
        out = []
        for t, svc, line, detected in sorted(rows, key=lambda r: r[0]):
            try:
                entry = json.loads(line)
            except ValueError:
                entry = None
            level = ''
            if isinstance(entry, dict):
                level = entry.get('level') or entry.get('severity') or entry.get('severity_text') or ''
            level = str(level or detected or '').strip().lower()
            err = int(level in ERROR_LEVELS or (isinstance(entry, dict) and entry.get('error') not in (None, '', False)))
            text = mask(extract_text(line))
            if text:
                out.append((svc, text, err))
        return out

    # vectors ------------------------------------------------------
    def encode(self, texts):
        missing = [t for t in dict.fromkeys(texts) if t not in self.vectors]
        if missing:
            if self.encoder is None:
                self.encoder = self.encoder_factory()
            for t, v in zip(missing, self.encoder(missing)):
                self.vectors[t] = np.asarray(v, dtype=float)
        return np.array([self.vectors[t] for t in texts]) if texts else np.zeros((0, 1))

    # baseline -----------------------------------------------------
    def baseline(self, environment_id):
        key = str(environment_id)
        item = self.telemetry.config.get(key)
        if not item:
            raise FeatureUnavailable('TELEMETRY_ENVIRONMENT_NOT_CONFIGURED')
        ident = (item['baselineStart'], item['baselineEnd'], item['namespace'])
        cached = self.baselines.get(key)
        if cached and cached['ident'] == ident:
            return cached
        if self.encoder is None:
            self.encoder = self.encoder_factory()
        a, b = parse_time(item['baselineStart']), parse_time(item['baselineEnd'])
        with self.telemetry.reader(item, 'log-semantics-baseline', 240) as get:
            rows = []
            cursor = a
            while cursor < b:
                next_end = min(cursor + 30, b)
                rows.extend(self.read_lines(get, item['namespace'], cursor, next_end))
                cursor = next_end
        sent = self.sentences(rows)
        per = {}
        for svc, text, _err in sent:
            per.setdefault(svc, {}).setdefault(text, 0)
            per[svc][text] += 1
        texts = sorted({t for d in per.values() for t in d})
        if len(texts) < 3:
            raise FeatureUnavailable('BASELINE_LOGS_INSUFFICIENT')
        vec = self.encode(texts)
        projection = self.projection_factory(vec)
        coords = dict(zip(texts, projection(vec)))
        cached = {'ident': ident, 'start': a, 'end': b, 'per_service': per, 'texts': texts, 'projection': projection,
                  'coords': coords, 'lines': len(sent),
                  'lines_by_service': {s: sum(d.values()) for s, d in per.items()}}
        self.baselines[key] = cached
        return cached

    # request ------------------------------------------------------
    @contextmanager
    def available(self):
        if not self.lock.acquire(blocking=False):
            raise FeatureUnavailable('LOG_SEMANTICS_LOADING')
        try:
            yield
        finally:
            self.lock.release()

    def analyse(self, environment_id, namespace, window_end, seconds):
        with self.available():
            item = self.telemetry.config.get(str(environment_id))
            if not item or item['namespace'] != namespace:
                raise FeatureUnavailable('TELEMETRY_ENVIRONMENT_NOT_CONFIGURED')
            base = self.baseline(environment_id)
            end = window_end.timestamp()
            start = end - seconds
            if start < base['end']:
                raise FeatureUnavailable('BASELINE_OVERLAPS_WINDOW')
            with self.telemetry.reader(item, 'log-semantics', 45) as get:
                rows = self.read_lines(get, namespace, start, end)
            sent = self.sentences(rows)
            groups = {}
            for svc, text, err in sent:
                g = groups.setdefault((svc, text), {'count': 0, 'errors': 0})
                g['count'] += 1
                g['errors'] += err
            keys = sorted(groups, key=lambda k: -groups[k]['count'])
            texts = [t for _, t in keys]
            # Keep each approved map and the current window. Previously seen request text must not accumulate forever.
            retain = set(texts).union(*(b['texts'] for b in self.baselines.values()))
            self.vectors = {t: v for t, v in self.vectors.items() if t in retain}
            map_texts = set(base['texts']).union(texts)
            base['coords'] = {t: xy for t, xy in base['coords'].items() if t in map_texts}
            vec = self.encode(texts)
            new_texts = [t for t in dict.fromkeys(texts) if t not in base['coords']]
            if new_texts:
                placed = base['projection'](self.encode(new_texts))
                for t, p in zip(new_texts, placed):
                    base['coords'][t] = p
            points = []
            for (svc, text), v in zip(keys, vec):
                ref = base['per_service'].get(svc, {})
                distance = None
                if ref:
                    rv = self.encode(list(ref))
                    distance = float(max(0.0, 1.0 - float((rv @ v).max())))
                xy = base['coords'][text]
                points.append({'service': svc, 'text': text, 'count': groups[(svc, text)]['count'],
                               'errors': groups[(svc, text)]['errors'], 'novel': text not in ref,
                               'distance': None if distance is None else round(distance, 4),
                               'x': round(float(xy[0]), 4), 'y': round(float(xy[1]), 4)})
            base_secs = base['end'] - base['start']
            services = []
            for svc in sorted(set(base['lines_by_service']) | {p['service'] for p in points}):
                b = base['lines_by_service'].get(svc, 0) / base_secs
                observed = [p for p in points if p['service'] == svc]
                c = sum(p['count'] for p in observed) / seconds
                services.append({'service': svc, 'baselineRate': round(b, 3), 'currentRate': round(c, 3),
                                 'stopped': bool(b >= 0.5 and c == 0),
                                 'novelSentences': sum(p['novel'] for p in observed),
                                 'novelLines': sum(p['count'] for p in observed if p['novel'])})
            baseline_points = []
            for svc, d in base['per_service'].items():
                for text, n in d.items():
                    xy = base['coords'][text]
                    baseline_points.append({'service': svc, 'text': text, 'count': n,
                                            'x': round(float(xy[0]), 4), 'y': round(float(xy[1]), 4)})
            novel = [p for p in points if p['novel']]
            # Keep novel sentences visible under the chart cap. Counts above describe the entire window.
            display = (novel + [p for p in points if not p['novel']])[:MAX_POINTS] if len(points) > MAX_POINTS else points
            return {'status': 'OK', 'windowSeconds': seconds,
                    'baseline': {'start': base['start'], 'end': base['end'], 'lines': base['lines'],
                                 'sentences': len(base['texts']), 'projection': base['projection'].kind},
                    'lines': len(sent), 'novel': {'sentences': len(novel), 'lines': sum(p['count'] for p in novel)},
                    'services': services, 'points': display,
                    'baselinePoints': sorted(baseline_points, key=lambda p: -p['count'])[:MAX_POINTS],
                    'model': {'name': MODEL_NAME, 'revision': MODEL_REVISION}}
