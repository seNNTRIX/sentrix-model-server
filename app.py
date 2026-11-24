"""Frozen v2 model serving; online telemetry preparation remains a separate producer."""
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import logging
import math
import os
from pathlib import Path
from typing import Literal
from uuid import UUID

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator

CONTRACT = 'sentrix-analysis-v1-draft'
MODEL_VERSION = 're2ob-v2-freeze'
# The actual ordered feature lists are exposed by /v1/schema, not the campaign YAML.
FEATURE_VERSION = 're2ob-v0-rel18-all58'
ROUTING_SUFFIXES = {'observed-path-v1': '-route1', 'observed-path-v2': '-route2'}

class Strict(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)

class Request(Strict):
    contractVersion: Literal['sentrix-analysis-v1-draft']
    jobId: UUID
    environmentId: int = Field(gt=0)
    namespace: str = Field(pattern=r'^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$')
    windowStart: datetime
    windowEnd: datetime
    featureSchemaVersion: str
    modelVersion: str

    @model_validator(mode='after')
    def window(self):
        a, b = self.windowStart, self.windowEnd
        if a.utcoffset() is None or b.utcoffset() is None or (b-a).total_seconds() != 30 or a.microsecond or b.microsecond or b.timestamp() % 10 or a.timestamp() < 0 or b > datetime.now(timezone.utc):
            raise ValueError('Invalid analysis window')
        return self

class LogSemanticsRequest(Strict):
    environmentId: int = Field(gt=0)
    namespace: str = Field(pattern=r'^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$')
    windowEnd: datetime
    windowSeconds: int = Field(default=30, ge=30, le=300)

    @model_validator(mode='after')
    def window(self):
        b = self.windowEnd
        if b.utcoffset() is None or b.microsecond or b.timestamp() % 10 or self.windowSeconds % 10 or b > datetime.now(timezone.utc):
            raise ValueError('Invalid log window')
        return self

class FeatureInput(Strict):
    featureSchemaVersion: Literal['re2ob-v0-rel18-all58']
    detection: dict[str, float | None]
    nodes: dict[str, dict[str, float | None]] = Field(min_length=1, max_length=100)

class FrozenModels:
    def __init__(self, directory):
        directory = Path(directory)
        self.manifest = json.loads((directory/'frozen.json').read_text())
        for package in ('scikit-learn', 'lightgbm'):
            if importlib.metadata.version(package) != self.manifest['versions'][package]:
                raise ValueError('Incompatible model dependency: '+package)
        paths = {}
        for name in ('ranking', 'detection'):
            spec = self.manifest[name]
            path = (directory/spec['model_file']).resolve()
            if not path.is_relative_to(directory.resolve()) or hashlib.sha256(path.read_bytes()).hexdigest() != spec['model_sha256']:
                raise ValueError('Model integrity check failed')
            paths[name] = path
        # Only load artifacts from the operator-selected trusted, hash-verified repository.
        self.ranker = joblib.load(paths['ranking'])
        self.detector = lgb.Booster(model_file=str(paths['detection']))
        self.rank_features = self.manifest['ranking']['features']
        self.det_features = self.manifest['detection']['features']
        if self.ranker['features'] != self.rank_features or self.detector.feature_name() != self.det_features:
            raise ValueError('Model feature order mismatch')
        # A manifest may name its own version (e.g. a demo model); the frozen v2 manifest has none.
        self.model_version = self.manifest.get('model_version', MODEL_VERSION)
        self.calibration = None

    def load_calibration(self, path):
        """Operating threshold from calibrate.py; it must belong to this exact detector file."""
        data = json.loads(Path(path).read_text())
        if data.get('detector_sha256') != self.manifest['detection']['model_sha256'] or data.get('model_version', self.model_version) != self.model_version or not 0 < float(data['threshold']) < 1:
            raise ValueError('Calibration does not match the frozen detector')
        self.calibration = data

    def observed_services(self, data, observed_nodes_only):
        if set(data.detection) != set(self.det_features) or any(set(row) != set(self.rank_features) for row in data.nodes.values()):
            raise HTTPException(422, 'Feature keys must exactly match /v1/schema')
        if not any(v is not None for v in data.detection.values()):
            raise HTTPException(422, 'Entirely missing features cannot be scored')
        services = sorted(data.nodes)
        if any(not name or len(name)>253 or any(ord(c)<32 for c in name) for name in services):
            raise HTTPException(422, 'Invalid service metadata')
        observed = [s for s in services if any(v is not None for v in data.nodes[s].values())]
        if not observed or (not observed_nodes_only and len(observed) != len(services)):
            raise HTTPException(422, 'Entirely missing features cannot be scored')
        return observed

    def detection_score(self, data):
        detection = pd.DataFrame([[data.detection[c] for c in self.det_features]], columns=self.det_features, dtype=float)
        score = float(self.detector.predict(detection, num_threads=1)[0])
        if not math.isfinite(score):
            raise HTTPException(503, 'Non-finite inference output')
        return score

    def node_probabilities(self, data, services):
        rank = np.array([[data.nodes[s][c] if data.nodes[s][c] is not None else self.ranker['nan_fill'] for c in self.rank_features] for s in services],dtype=float)
        probability = self.ranker['model'].predict_proba(rank)[:, list(self.ranker['model'].classes_).index(1)]
        if not np.isfinite(probability).all():
            raise HTTPException(503, 'Non-finite inference output')
        return dict(zip(services, map(float, probability)))

    def score(self, data, *, observed_nodes_only=False):
        services = self.observed_services(data, observed_nodes_only)
        score = self.detection_score(data)
        ordered = sorted(self.node_probabilities(data, services).items(), key=lambda x: (-x[1],x[0]))
        threshold = self.calibration['threshold'] if self.calibration else None
        return {'modelVersion': self.model_version, 'featureSchemaVersion': FEATURE_VERSION, 'detectionScore':score,
                'nodes':[{'rank':i+1,'service':s,'score':float(p)} for i,(s,p) in enumerate(ordered)],
                'threshold': threshold, 'aboveThreshold': None if threshold is None else score > threshold,
                'decision':'UNDETERMINED',
                'reason':'CONSECUTIVE_WINDOWS_REQUIRED' if threshold is not None else 'CALIBRATION_AND_CONSECUTIVE_WINDOWS_REQUIRED'}

    def decide(self, bundles, symptoms=None, *, route_causes=False):
        """bundles: feature bundles of [previous, current] window (10 s apart). Frozen alarm rule: both windows
        above the calibrated threshold -> ANOMALY with candidates, otherwise NORMAL."""
        from rca import candidates, measured_edge_candidates, node_candidates, select_family
        metadata = {'edges'} if symptoms is None else {'edges', 'unavailableDeployments'}
        if route_causes:
            metadata.update(('cpuPressure', 'throttledServices'))
        inputs = [FeatureInput.model_validate({k: v for k, v in b.items() if k not in metadata}) for b in bundles]
        services = [self.observed_services(data, True) for data in inputs]
        scores = [self.detection_score(data) for data in inputs]
        current = scores[-1]
        if self.calibration is None:
            return {'decision': 'ABSTAIN', 'score': current, 'candidates': [], 'abstainReason': 'CALIBRATION_REQUIRED'}
        threshold = self.calibration['threshold']
        observed = [set(names) for names in services]
        expected = set().union(*(bundle['nodes'] for bundle in bundles))
        missing = expected - set.intersection(*observed)
        if symptoms is not None and not any(symptoms) and None in symptoms:
            return {'decision': 'ABSTAIN', 'score': current, 'candidates': [], 'abstainReason': 'INSUFFICIENT_OPERATIONAL_COVERAGE'}
        if not all(score > threshold for score in scores) or (symptoms is not None and not any(symptoms)):
            if missing:
                return {'decision': 'ABSTAIN', 'score': current, 'candidates': [], 'abstainReason': 'INCOMPLETE_NODE_COVERAGE'}
            return {'decision': 'NORMAL', 'score': current, 'candidates': [], 'abstainReason': None}
        unavailable = bundles[-1].get('unavailableDeployments', ()) if symptoms is not None else ()
        ranked = []
        if route_causes:
            paths, cpu_leader, reason = select_family(bundles, symptoms)
            if paths:
                ranked = measured_edge_candidates(bundles, paths)
                reason = '분석 기준 · 같은 호출 경로에서 두 구간의 점수를 계산할 표본이 부족해 서비스별 지표를 비교했습니다.'
        if not ranked:
            windows = [{'probs': self.node_probabilities(data, names), 'features': b}
                       for data, names, b in zip(inputs, services, bundles)]
            if route_causes:
                ranked, _ = node_candidates(windows, unavailable, cpu_leader)
                for item in ranked:
                    item['evidence'].insert(0, reason)
            else:
                ranked = candidates(windows, unavailable)
        if route_causes:
            ranked = [{'rank': i, **item} for i, item in enumerate(ranked, 1)]
        if not ranked:
            return {'decision': 'ABSTAIN', 'score': current, 'candidates': [], 'abstainReason': 'INCOMPLETE_NODE_COVERAGE'}
        if missing:
            coverage = f'두 구간 모두 관측되어 모델 점수를 계산한 서비스는 {len(expected) - len(missing)}/{len(expected)}개입니다.'
            if route_causes and ranked[0]['kind'] == 'EDGE':
                coverage = f'두 구간에서 모델 입력이 관측된 서비스는 {len(expected) - len(missing)}/{len(expected)}개입니다.'
            if len(missing) == 1:
                coverage += f' 모델 입력이 불완전한 서비스: {next(iter(missing))}.'
            for item in ranked:
                item['evidence'].append(coverage)
        return {'decision': 'ANOMALY', 'score': current, 'candidates': ranked, 'abstainReason': None}


def create_app(model_dir=None, feature_dir=None, calibration_file=None):
    @asynccontextmanager
    async def lifespan(app):
        app.state.models = FrozenModels(model_dir or os.environ.get('SENTRIX_MODEL_DIR', '../sentrix-ml/experiments/20261028-re2ob-v2-freeze'))
        calibration = calibration_file or os.environ.get('SENTRIX_CALIBRATION_FILE')
        if calibration:
            app.state.models.load_calibration(calibration)
        app.state.telemetry = None
        app.state.log_semantics = None
        config = os.environ.get('SENTRIX_TELEMETRY_CONFIG')
        if config:
            from telemetry import Telemetry
            app.state.telemetry = Telemetry(config, app.state.models)
            if os.environ.get('SENTRIX_LOG_SEMANTICS_WARMUP') == '1':
                # Load MiniLM and each environment's baseline map in the background so the first request is fast.
                import threading
                from log_semantics import LogSemantics, MiniLMEncoder
                path = os.environ.get('SENTRIX_MINILM_PATH')
                app.state.log_semantics = LogSemantics(app.state.telemetry, encoder_factory=lambda: MiniLMEncoder(path))
                def warm():
                    for key in list(app.state.telemetry.config):
                        try:
                            with app.state.log_semantics.lock:
                                app.state.log_semantics.baseline(int(key))
                            logging.getLogger('uvicorn.error').info('Log semantics baseline ready env=%s', key)
                        except Exception as failure:  # warm-up must never stop the server
                            logging.getLogger('uvicorn.error').warning('Log semantics warm-up env=%s failed: %s', key, failure)
                threading.Thread(target=warm, daemon=True).start()
        yield
    app = FastAPI(title='SentriX frozen model server', lifespan=lifespan)

    @app.get('/health')
    def health():
        m=app.state.models
        routed = {env:m.model_version + ROUTING_SUFFIXES[cfg['causeRouting']] for env, cfg in app.state.telemetry.config.items()
                  if cfg.get('causeRouting')} if app.state.telemetry and not (feature_dir or os.environ.get('SENTRIX_FEATURE_DIR')) else {}
        return {'status':'UP','modelStatus':'READY','modelVersion':m.model_version,'featureSchemaVersion':FEATURE_VERSION,
                'environmentModelVersions':routed,
                'onlineFeatureStatus':'QUERY_CONFIGURED' if app.state.telemetry else 'FILE_INPUT_ONLY',
                'automaticDetection':'CALIBRATED_TWO_WINDOW' if m.calibration else 'NOT_CONFIGURED',
                'threshold':m.calibration['threshold'] if m.calibration else None}

    @app.get('/v1/schema')
    def schema():
        m=app.state.models
        return {'modelVersion':m.model_version,'featureSchemaVersion':FEATURE_VERSION,'detection':m.det_features,'ranking':m.rank_features,
                'rankingMissingValue':m.ranker['nan_fill'],'decisionPolicy':'calibration threshold and two consecutive windows required',
                'threshold':m.calibration['threshold'] if m.calibration else None}

    @app.post('/v1/score')
    def score(data: FeatureInput):
        return app.state.models.score(data)

    @app.post('/v1/log-semantics')
    def log_semantics(request: LogSemanticsRequest):
        """Evidence view only: masked log sentences of the window vs the approved baseline (log_semantics.py).
        Never changes /v1/analyses decisions or candidates."""
        result = {'environmentId': request.environmentId, 'namespace': request.namespace,
                  'windowEnd': request.windowEnd.isoformat(), 'windowSeconds': request.windowSeconds}
        if not app.state.telemetry:
            return result | {'status': 'UNAVAILABLE', 'reason': 'TELEMETRY_NOT_CONFIGURED'}
        from sentrix_features import FeatureUnavailable
        from log_semantics import LogSemantics, MiniLMEncoder
        if app.state.log_semantics is None:
            path = os.environ.get('SENTRIX_MINILM_PATH')
            app.state.log_semantics = LogSemantics(app.state.telemetry, encoder_factory=lambda: MiniLMEncoder(path))
        try:
            return result | app.state.log_semantics.analyse(request.environmentId, request.namespace, request.windowEnd, request.windowSeconds)
        except FeatureUnavailable as failure:
            return result | {'status': 'UNAVAILABLE', 'reason': str(failure)}
        except ImportError:
            return result | {'status': 'UNAVAILABLE', 'reason': 'LOG_SEMANTICS_NOT_INSTALLED'}
        except (ValueError, KeyError, TypeError, AttributeError, IndexError, OverflowError):
            logging.getLogger('uvicorn.error').exception('Log semantics failed env=%s end=%s', request.environmentId, request.windowEnd.isoformat())
            return result | {'status': 'UNAVAILABLE', 'reason': 'INVALID_TELEMETRY_RESPONSE'}

    def read_bundle(root, request, offset):
        """Feature file of window [start-offset, end-offset). File names come only from validated IDs and UTC times."""
        start=request.windowStart.timestamp()-offset
        end=request.windowEnd.timestamp()-offset
        path=Path(root)/str(request.environmentId)/(str(int(end))+'.json')
        with path.open('rb') as stream:
            content=stream.read(1024*1024+1)
        if len(content)>1024*1024:
            raise ValueError('Feature bundle exceeds limit')
        bundle=json.loads(content)
        if bundle['namespace'] != request.namespace or datetime.fromisoformat(bundle['windowStart'].replace('Z','+00:00')).timestamp() != start or datetime.fromisoformat(bundle['windowEnd'].replace('Z','+00:00')).timestamp() != end:
            raise ValueError('Feature bundle identity mismatch')
        return bundle['features']

    @app.post('/v1/analyses')
    def analyse(request: Request):
        models=app.state.models
        root=feature_dir or os.environ.get('SENTRIX_FEATURE_DIR')
        route_causes = False
        if request.modelVersion != models.model_version:
            config = app.state.telemetry.config.get(str(request.environmentId), {}) if app.state.telemetry and not root else {}
            enabled = config.get('causeRouting')
            route_causes = next((policy for policy, suffix in ROUTING_SUFFIXES.items()
                                 if request.modelVersion == models.model_version + suffix), None)
            compatible = enabled == 'observed-path-v2' and route_causes == 'observed-path-v1'
            if not route_causes or (route_causes != enabled and not compatible):
                raise HTTPException(409,'Model or feature version mismatch')
        if request.featureSchemaVersion != FEATURE_VERSION:
            raise HTTPException(409,'Model or feature version mismatch')
        result=request.model_dump(mode='json')
        result.update(decision='ABSTAIN',score=None,candidates=[],abstainReason='FEATURE_INPUT_UNAVAILABLE')
        if not root:
            if app.state.telemetry:
                from sentrix_features import FeatureUnavailable
                try:
                    bundles=app.state.telemetry.prepare_windows(request,(10,0),return_edges=True,route_causes=route_causes)
                    symptoms = ([bundle.pop('operationalSymptom') for bundle in bundles]
                                if 'operationalSymptom' in bundles[0] else None)
                    result.update(models.decide(bundles, symptoms, route_causes=bool(route_causes)))
                    if symptoms is not None:
                        logging.getLogger('uvicorn.error').info('Operational evidence job=%s windows=%s', request.jobId, symptoms)
                    logging.getLogger('uvicorn.error').info('Inference job=%s end=%s score=%s decision=%s', request.jobId, request.windowEnd.isoformat(), result['score'], result['decision'])
                except FeatureUnavailable as failure:
                    result.update(decision='ABSTAIN',score=None,candidates=[],abstainReason=str(failure))
                except (ValueError,KeyError,TypeError,AttributeError,IndexError,OverflowError,HTTPException):
                    result.update(decision='ABSTAIN',score=None,candidates=[],abstainReason='INVALID_TELEMETRY_RESPONSE')
            return result
        try:
            current=read_bundle(root,request,0)
        except FileNotFoundError:
            return result
        except (ValueError,KeyError,TypeError):
            raise HTTPException(422,'Invalid feature bundle')
        try:
            previous=read_bundle(root,request,10)
        except FileNotFoundError:
            previous=None
        except (ValueError,KeyError,TypeError):
            raise HTTPException(422,'Invalid feature bundle')
        try:
            if previous is None:
                output=models.score(FeatureInput.model_validate({k:v for k,v in current.items() if k!='edges'}))
                result.update(score=output['detectionScore'],abstainReason='PREVIOUS_WINDOW_UNAVAILABLE')
                return result
            result.update(models.decide([previous,current]))
            return result
        except (ValueError,KeyError,TypeError,HTTPException):
            raise HTTPException(422,'Invalid feature bundle')
    return app

app=create_app()
