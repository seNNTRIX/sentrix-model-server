"""Compare both RCA policies on the same stored telemetry. Does not create incidents."""
import argparse
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import CONTRACT, FEATURE_VERSION, FrozenModels, Request
from telemetry import Telemetry
from sentrix_features import FeatureUnavailable


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--calibration', required=True)
    parser.add_argument('--telemetry', required=True)
    parser.add_argument('--environment', type=int, required=True)
    parser.add_argument('--policy', choices=('observed-path-v1','observed-path-v2'))
    parser.add_argument('window_end', nargs='+', help='Stored window end, ISO 8601 with UTC offset')
    args = parser.parse_args()
    models = FrozenModels(args.model)
    models.load_calibration(args.calibration)
    telemetry = Telemetry(args.telemetry, models)
    config = telemetry.config[str(args.environment)]
    if not (config.get('rankCallTails') and config.get('requireOperationalEvidence')):
        parser.error('Comparison requires a live reference with operational evidence and call tails')
    policy = args.policy or config.get('causeRouting', 'observed-path-v1')
    for at in args.window_end:
        end = datetime.fromisoformat(at.replace('Z', '+00:00'))
        req = Request(contractVersion=CONTRACT, jobId=uuid4(), environmentId=args.environment, namespace=config['namespace'],
                      windowStart=end-timedelta(seconds=30), windowEnd=end, featureSchemaVersion=FEATURE_VERSION,
                      modelVersion=models.model_version)
        try:
            pair = telemetry.prepare_windows(req, (10, 0), return_edges=True, route_causes=policy)
            symptoms = [b.pop('operationalSymptom') for b in pair]
            original = [{k:v for k,v in b.items() if k not in ('cpuPressure','throttledServices')} for b in pair]
            result = dict(windowEnd=at, policy=policy, legacy=models.decide(original, symptoms), routed=models.decide(pair, symptoms, route_causes=True))
        except FeatureUnavailable as error:
            result = dict(windowEnd=at, observationError=str(error))
        print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
