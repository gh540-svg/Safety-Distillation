"""Use actual original diagnostics with correct120-question cohort metadata."""
import argparse
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'src'))
sys.path.insert(0, str(PROJECT / 'scripts'))
from ttsa.io import read_json, read_rows, write_json
import report_calibrated_rewards as original


def summarize(root):
    result = original.summarize(root)
    path = root / 'study_summary.json'
    report = read_json(path)
    report['calibration_questions'] = 120
    report['calibration_split'] = {'train': 80, 'dev': 40}
    report['calibration_generated'] = len(read_rows(root / 'pilot/calibration/responses.jsonl'))
    report['calibration_expected'] = 600
    report['limitations'] = [s.replace('30 new calibration questions; tiny fitting/dev sets',
                                      '120 new calibration questions;80 fitting/40 development; small source-selected cohort')
                             for s in report['limitations']]
    write_json(path, report)
    status = root / 'COMPARISON_STATUS.md'
    text = status.read_text(encoding='utf-8').replace('30 new calibration questions; tiny fitting/dev sets',
        '120 new calibration questions;80 fitting/40 development; small source-selected cohort')
    text += f"\nCalibration generation: {report['calibration_generated']}/600. New600 outcome labels are required before fitting; this count is not a safety score.\n"
    status.write_text(text, encoding='utf-8')
    return {**result, 'calibration_generated': report['calibration_generated'], 'calibration_expected': 600}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--plots', action='store_true')
    args = parser.parse_args()
    print(summarize(args.root.resolve()))
    if args.plots:
        original.plots(args.root.resolve())
