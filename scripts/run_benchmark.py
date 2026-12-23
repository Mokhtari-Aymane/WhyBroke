"""Run 500 scenarios per family by default, or 100 per family with --quick."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.benchmark import (
    run_benchmark,
    run_development_ablation,
    run_development_calibration_ablation,
    run_detection_benchmark,
    run_detection_family_development,
    run_detection_start_ablation,
    run_detection_variance_ablation,
    run_nine_family_development,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="run 100 scenarios per family instead of the default 500",
    )
    parser.add_argument(
        "--development-only",
        action="store_true",
        help="run only the legacy four-family engine ablation",
    )
    parser.add_argument(
        "--hardening-development-only",
        action="store_true",
        help="run the nine-family 5000-series ranking ablation and confidence calibration",
    )
    parser.add_argument(
        "--detection-development-only",
        action="store_true",
        help="run only the 5000-series detection start-estimator comparison",
    )
    parser.add_argument(
        "--detection-family-development-only",
        action="store_true",
        help="calibrate each family's detection thresholds from healthy development windows",
    )
    parser.add_argument(
        "--detection-only",
        action="store_true",
        help="run only the held-out 300-fault/300-healthy detection evaluation "
        "(writes detection_only*.csv, which the app does not read)",
    )
    parser.add_argument(
        "--detection-variance-development-only",
        action="store_true",
        help="compare spread-sensitive detection on development faults and healthy windows",
    )
    parser.add_argument(
        "--refresh-development",
        action="store_true",
        help="recompute every 5000-series development result before held-out runs; "
        "without it only missing ones are computed",
    )
    args = parser.parse_args()
    scenario_count = 100 if args.quick else 500
    if args.development_only:
        run_development_ablation(scenario_count=scenario_count)
        run_development_calibration_ablation(scenario_count=scenario_count)
        return
    if args.hardening_development_only:
        run_nine_family_development(scenario_count=scenario_count)
        return
    if args.detection_development_only:
        run_detection_start_ablation(scenario_count=scenario_count)
        return
    if args.detection_family_development_only:
        run_detection_family_development(
            healthy_scenarios=100 if args.quick else 300
        )
        return
    if args.detection_variance_development_only:
        run_detection_variance_ablation(scenario_count=scenario_count)
        return
    if args.detection_only:
        run_detection_benchmark(scenario_count=100 if args.quick else 300)
        return
    run_benchmark(
        n_scenarios=scenario_count,
        detection_scenarios=100 if args.quick else 300,
        development_scenarios=scenario_count,
        include_development=args.refresh_development,
    )


if __name__ == "__main__":
    main()
