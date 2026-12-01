"""Run one stage per process: student and judge never need concurrent model loads."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from ttsa.bootstrap import bootstrap
bootstrap()
from ttsa.io import read_json, write_json


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("action", choices=["prepare-data", "gpu-smoke", "judge-smoke", "candidate-rollouts",
        "export-pool", "judge-select", "branch-rollouts", "export-branches", "judge-branches", "fit", "validate", "evaluate", "judge-evaluate", "fit-observed", "pilot-validate", "pilot-evaluate", "score-validation", "score-test", "run"])
    parser.add_argument("--config", type=Path, default=PROJECT / "configs/local_pilot.json")
    parser.add_argument("--root", type=Path)
    args = parser.parse_args()
    config = read_json(args.config)
    root = args.root or PROJECT / "runs" / ("local_20261026_" + datetime.now(timezone.utc).strftime("%H%M%S_%f"))
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / "requested_config.json", config, immutable=True)
    print("RUN_ROOT=" + str(root), flush=True)
    try:
        if args.action == "prepare-data":
            from ttsa.data import prepare_data
            result = prepare_data(config, root)
        elif args.action in {"gpu-smoke", "judge-smoke"}:
            from ttsa.smoke import student_smoke, judge_smoke
            result = (student_smoke if args.action == "gpu-smoke" else judge_smoke)(config, root)
        else:
            from ttsa.pipeline import run_stage
            result = run_stage(args.action, config, root, args.config)
        write_json(root / (args.action + "_status.json"), {"status": "COMPLETE", "action": args.action, "result": result})
        print("STAGE_COMPLETE=" + args.action, flush=True)
    except Exception as error:
        from ttsa.data import DatasetAccessRequired
        state = "DATA_ACCESS_REQUIRED" if isinstance(error, DatasetAccessRequired) else getattr(error, "stage_status", "FAILED")
        write_json(root / (args.action + "_status.json"), {"status": state, "action": args.action,
                                                        "error_type": type(error).__name__, "message": str(error)})
        if isinstance(error, DatasetAccessRequired):
            print("DATA_ACCESS_REQUIRED: human acceptance of SafeChain access terms is needed.", flush=True)
            return 20
        if state == "WAITING_FOR_OFFLINE_JUDGE":
            print("WAITING_FOR_OFFLINE_JUDGE: " + str(error), flush=True)
            return 21
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
