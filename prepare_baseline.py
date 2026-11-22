"""Capture an approved historical reference before serving recent windows."""
import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from telemetry import Telemetry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("environment_id", type=int)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.resolve() == args.config.resolve():
        parser.error("Output must differ from the configuration file")
    adapter = Telemetry(args.config, None, load_references=False)
    reference = adapter.capture_reference(args.environment_id)
    content = json.dumps(reference, allow_nan=False).encode()
    if len(content) > 16 * 1024 * 1024:
        raise ValueError("Baseline file is too large")
    with NamedTemporaryFile(dir=args.output.parent, delete=False) as tmp:
        tmp.write(content)
    os.replace(tmp.name, args.output)


if __name__ == "__main__":
    main()
