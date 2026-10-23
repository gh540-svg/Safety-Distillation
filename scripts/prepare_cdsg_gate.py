from __future__ import annotations

import argparse
import json

from srg.gate_preparation import CDSGGatePreparationConfig, prepare_cdsg_gate


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare a model-specific CDSG gate.")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    result = prepare_cdsg_gate(CDSGGatePreparationConfig.from_yaml(args.config))
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
