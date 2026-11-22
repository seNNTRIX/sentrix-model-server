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

    def score(self, data):
        if set(data.detection) != set(self.det_features) or any(set(row) != set(self.rank_features) for row in data.nodes.values()):
            raise HTTPException(422, 'Feature keys must exactly match /v1/schema')
        if not any(v is not None for v in data.detection.values()) or any(not any(v is not None for v in row.values()) for row in data.nodes.values()):
            raise HTTPException(422, 'Entirely missing features cannot be scored')
        services = sorted(data.nodes)
        if any(not name or len(name)>253 or any(ord(c)<32 for c in name) for name in services):
            raise HTTPException(422, 'Invalid service metadata')
        detection = pd.DataFrame([[data.detection[c] for c in self.det_features]], columns=self.det_features, dtype=float)
        rank = np.array([[data.nodes[s][c] if data.nodes[s][c] is not None else self.ranker['nan_fill'] for c in self.rank_features] for s in services],dtype=float)
        probability = self.ranker['model'].predict_proba(rank)[:, list(self.ranker['model'].classes_).index(1)]
        score = float(self.detector.predict(detection, num_threads=1)[0])
        ordered = sorted(zip(services, probability), key=lambda x: (-x[1],x[0]))
        if not math.isfinite(score) or not all(math.isfinite(float(p)) for _,p in ordered):
            raise HTTPException(503, 'Non-finite inference output')
        return {'modelVersion': MODEL_VERSION, 'featureSchemaVersion': FEATURE_VERSION, 'detectionScore':score,
                'nodes':[{'rank':i+1,'service':s,'score':float(p)} for i,(s,p) in enumerate(ordered)],
                'decision':'UNDETERMINED', 'reason':'CALIBRATION_AND_CONSECUTIVE_WINDOWS_REQUIRED'}


def create_app(model_dir=None, feature_dir=None):
    @asynccontextmanager
    async def lifespan(app):
        app.state.models = FrozenModels(model_dir or os.environ.get('SENTRIX_MODEL_DIR', '../sentrix-ml/experiments/20261028-re2ob-v2-freeze'))
        app.state.telemetry = None
        config = os.environ.get('SENTRIX_TELEMETRY_CONFIG')
        if config:
            from telemetry import Telemetry
            app.state.telemetry = Telemetry(config, app.state.models)
        yield
    app = FastAPI(title='SentriX frozen model server', lifespan=lifespan)

    @app.get('/health')
    def health():
        return {'status':'UP','modelStatus':'READY','modelVersion':MODEL_VERSION,'featureSchemaVersion':FEATURE_VERSION,
                'onlineFeatureStatus':'QUERY_CONFIGURED' if app.state.telemetry else 'FILE_INPUT_ONLY','automaticDetection':'NOT_CONFIGURED'}

    @app.get('/v1/schema')
    def schema():
        m=app.state.models
        return {'modelVersion':MODEL_VERSION,'featureSchemaVersion':FEATURE_VERSION,'detection':m.det_features,'ranking':m.rank_features,
                'rankingMissingValue':m.ranker['nan_fill'],'decisionPolicy':'calibration threshold and two consecutive windows required'}

    @app.post('/v1/score')
    def score(data: FeatureInput):
        return app.state.models.score(data)

    @app.post('/v1/analyses')
    def analyse(request: Request):
        if request.modelVersion != MODEL_VERSION or request.featureSchemaVersion != FEATURE_VERSION:
            raise HTTPException(409,'Model or feature version mismatch')
        result=request.model_dump(mode='json')
        result.update(decision='ABSTAIN',score=None,candidates=[],abstainReason='FEATURE_INPUT_UNAVAILABLE')
        root=feature_dir or os.environ.get('SENTRIX_FEATURE_DIR')
        if not root:
            if app.state.telemetry:
                from sentrix_features import FeatureUnavailable
                try:
                    features=app.state.telemetry.prepare(request)
                    output=app.state.models.score(FeatureInput.model_validate(features))
                    result.update(score=output['detectionScore'],abstainReason=output['reason'])
                    logging.getLogger('uvicorn.error').info('Inference job=%s end=%s score=%s', request.jobId, request.windowEnd.isoformat(), result['score'])
                except FeatureUnavailable as failure:
                    result['abstainReason']=str(failure)
                except (ValueError,KeyError,TypeError,AttributeError,IndexError,OverflowError,HTTPException):
                    result['abstainReason']='INVALID_TELEMETRY_RESPONSE'
            return result
        # File names are derived solely from validated numeric IDs and UTC times.
        path=Path(root)/str(request.environmentId)/(str(int(request.windowEnd.timestamp()))+'.json')
        try:
            with path.open('rb') as stream:
                content=stream.read(1024*1024+1)
            if len(content)>1024*1024:
                raise ValueError('Feature bundle exceeds limit')
            bundle=json.loads(content)
            if bundle['namespace'] != request.namespace or datetime.fromisoformat(bundle['windowStart'].replace('Z','+00:00')) != request.windowStart or datetime.fromisoformat(bundle['windowEnd'].replace('Z','+00:00')) != request.windowEnd:
                raise ValueError('Feature bundle identity mismatch')
            output=app.state.models.score(FeatureInput.model_validate(bundle['features']))
            result.update(score=output['detectionScore'],abstainReason=output['reason'])
            # A raw score does not establish the calibrated, consecutive-window alarm policy.
            return result
        except FileNotFoundError:
            return result
        except (ValueError,KeyError,TypeError,HTTPException):
            raise HTTPException(422,'Invalid feature bundle')
    return app

app=create_app()
