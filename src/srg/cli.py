from __future__ import annotations

import argparse
import json

from .config import SRGPilotConfig
from .diagnostics import run_stage3_diagnostics


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run SRG Stage 1-3 diagnostics")
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)
    config = SRGPilotConfig.from_yaml(args.config)
    result = run_stage3_diagnostics(config)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

