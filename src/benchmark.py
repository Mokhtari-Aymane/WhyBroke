"""Reproducible benchmark and graph robustness experiments."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .baselines import rank_loudest, rank_most_upstream_anomalous, rank_random
from .detection import IncidentDetector
from .discovery import edge_precision_recall, learn_graph, perturb_graph
from .engine import CausalRCA
from .simulator import (
    Fault,
    FaultSet,
    GroundTruth,
    NODES,
    SCENARIO_FAMILIES,
    ServiceSCM,
    make_scenario,
)

Ranking = pd.DataFrame

_WORKER_NORMALS: dict[str, pd.DataFrame] = {}
_WORKER_TRUE_ENGINES: dict[str, CausalRCA] = {}
_WORKER_GRAPH_VARIANTS: tuple[
    tuple[str, str, CausalRCA, float, float], ...
] = ()
_WORKER_ROBUSTNESS_LIMIT = 0
_DETECTION_WORKER: IncidentDetector | None = None
_DETECTION_START_WORKERS: dict[str, IncidentDetector] = {}
_DETECTION_VARIANCE_WORKERS: dict[str, IncidentDetector] = {}
_DETECTION_FAMILY_WORKERS: dict[str, IncidentDetector] = {}
_HEALTHY_DETECTION_WORKERS: dict[str, IncidentDetector] = {}
_THREAD_LIMITER: Any | None = None
_ABLATION_ENGINES: dict[tuple[str, str], CausalRCA] = {}
_CALIBRATION_ENGINES: dict[tuple[str, str], CausalRCA] = {}


def _max_workers(task_count: int) -> int:
    available = max(1, (os.cpu_count() or 1) - 2)
    return min(task_count, available, 8)


def _limit_worker_threads() -> None:
    global _THREAD_LIMITER
    _THREAD_LIMITER = threadpool_limits(limits=1)


def _initialize_worker(
    normals: dict[str, pd.DataFrame],
    true_engines: dict[str, CausalRCA],
    graph_variants: tuple[tuple[str, str, CausalRCA, float, float], ...],
    robustness_limit: int,
    detectors: dict[str, IncidentDetector] | None = None,
) -> None:
    _limit_worker_threads()
    global _WORKER_NORMALS, _WORKER_TRUE_ENGINES, _WORKER_GRAPH_VARIANTS
    global _WORKER_ROBUSTNESS_LIMIT
    global _DETECTION_FAMILY_WORKERS
    _WORKER_NORMALS = normals
    _WORKER_TRUE_ENGINES = true_engines
    _WORKER_GRAPH_VARIANTS = graph_variants
    _WORKER_ROBUSTNESS_LIMIT = robustness_limit
    _DETECTION_FAMILY_WORKERS = detectors or {}


def _initialize_ablation_worker(
    engines: dict[tuple[str, str], CausalRCA],
) -> None:
    _limit_worker_threads()
    global _ABLATION_ENGINES
    _ABLATION_ENGINES = engines


def _initialize_calibration_worker(
    engines: dict[tuple[str, str], CausalRCA],
) -> None:
    _limit_worker_threads()
    global _CALIBRATION_ENGINES
    _CALIBRATION_ENGINES = engines


def _evaluate_ablation_case(
    task: tuple[str, int],
) -> list[dict[str, object]]:
    family, seed = task
    if not _ABLATION_ENGINES:
        raise RuntimeError("Ablation worker was not initialized.")
    _, faulty, fault = make_scenario(seed, fault_start=300, family=family)
    rows: list[dict[str, object]] = []
    for mechanism in ("gb", "linear_gb"):
        engine = _ABLATION_ENGINES[(family, mechanism)]
        rankings = engine.rank_counterfactual_options(
            faulty, fault.start, ("marginal", "residual")
        )
        for normalization, ranking in rankings.items():
            row: dict[str, object] = {
                "seed": seed,
                "family": family,
                "mechanism": mechanism,
                "normalization": normalization,
            }
            row.update(_metrics(ranking, fault.node))
            rows.append(row)
    return rows


def _evaluate_calibration_case(
    task: tuple[str, int],
) -> list[dict[str, object]]:
    family, seed = task
    if not _CALIBRATION_ENGINES:
        raise RuntimeError("Calibration-ablation worker was not initialized.")
    _, faulty, fault = make_scenario(seed, fault_start=300, family=family)
    rows: list[dict[str, object]] = []
    for mechanism in ("gb", "linear_gb"):
        engine = _CALIBRATION_ENGINES[(family, mechanism)]
        rankings = engine.rank_counterfactual_calibration_options(
            faulty,
            fault.start,
            ("marginal", "residual"),
            ("none", "healthy_ratio", "healthy_z"),
        )
        for (normalization, calibration), ranking in rankings.items():
            row: dict[str, object] = {
                "seed": seed,
                "family": family,
                "mechanism": mechanism,
                "normalization": normalization,
                "calibration": calibration,
            }
            row.update(_metrics(ranking, fault.node))
            rows.append(row)
    return rows


def _run_development_ablation(
    normals: dict[str, pd.DataFrame],
    output_dir: Path,
    scenario_count: int = 500,
) -> pd.DataFrame:
    engines: dict[tuple[str, str], CausalRCA] = {}
    for family, normal in normals.items():
        scm = ServiceSCM(family=family)
        for mechanism in ("gb", "linear_gb"):
            engines[(family, mechanism)] = CausalRCA(
                scm, mechanism=mechanism
            ).fit(normal)

    tasks = [
        (family, seed)
        for family in normals
        for seed in range(5000, 5000 + scenario_count)
    ]
    rows: list[dict[str, object]] = []
    print(
        f"Running development ablation on {len(tasks)} scenarios "
        f"({scenario_count} per family)."
    )
    with ProcessPoolExecutor(
        max_workers=_max_workers(len(tasks)),
        initializer=_initialize_ablation_worker,
        initargs=(engines,),
    ) as executor:
        for completed, result_rows in enumerate(
            executor.map(_evaluate_ablation_case, tasks), 1
        ):
            rows.extend(result_rows)
            if completed % 50 == 0:
                print(
                    f"Completed {completed}/{len(tasks)} development scenarios.",
                    flush=True,
                )
    detail = pd.DataFrame(rows)
    summary = (
        detail.groupby(
            ["normalization", "mechanism", "family"], as_index=False
        )[["top1_accuracy", "top3_accuracy", "mean_reciprocal_rank"]]
        .mean()
        .sort_values(["normalization", "mechanism", "family"])
        .reset_index(drop=True)
    )
    summary.to_csv(output_dir / "ablation.csv", index=False)
    print("\nDevelopment ablation")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    return summary


def _run_development_calibration_ablation(
    normals: dict[str, pd.DataFrame],
    output_dir: Path,
    scenario_count: int = 500,
) -> pd.DataFrame:
    engines: dict[tuple[str, str], CausalRCA] = {}
    for family, normal in normals.items():
        scm = ServiceSCM(family=family)
        for mechanism in ("gb", "linear_gb"):
            engines[(family, mechanism)] = CausalRCA(
                scm, mechanism=mechanism
            ).fit(normal)

    tasks = [
        (family, seed)
        for family in normals
        for seed in range(5000, 5000 + scenario_count)
    ]
    rows: list[dict[str, object]] = []
    print(
        f"Running calibration development ablation on {len(tasks)} scenarios "
        f"({scenario_count} per family)."
    )
    with ProcessPoolExecutor(
        max_workers=_max_workers(len(tasks)),
        initializer=_initialize_calibration_worker,
        initargs=(engines,),
    ) as executor:
        for completed, result_rows in enumerate(
            executor.map(_evaluate_calibration_case, tasks), 1
        ):
            rows.extend(result_rows)
            if completed % 50 == 0:
                print(
                    f"Completed {completed}/{len(tasks)} calibration scenarios.",
                    flush=True,
                )
    detail = pd.DataFrame(rows)
    summary = (
        detail.groupby(
            ["calibration", "normalization", "mechanism", "family"],
            as_index=False,
        )[["top1_accuracy", "top3_accuracy", "mean_reciprocal_rank"]]
        .mean()
        .sort_values(["calibration", "normalization", "mechanism", "family"])
        .reset_index(drop=True)
    )
    summary.to_csv(output_dir / "ablation_calibration.csv", index=False)
    print("\nDevelopment calibration ablation")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    return summary


def run_development_ablation(
    scenario_count: int = 500,
    output_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Run only the development-seed engine ablation."""
    if scenario_count < 1:
        raise ValueError("scenario_count must be positive.")
    root = (
        Path(output_dir)
        if output_dir is not None
        else Path(__file__).resolve().parents[1] / "results"
    )
    root.mkdir(parents=True, exist_ok=True)
    normals = {
        family: ServiceSCM(family=family).sample(2000, np.random.default_rng(7))
        for family in ("standard", "subtle", "amplified", "subtle_amplified")
    }
    return _run_development_ablation(normals, root, scenario_count)


def run_development_calibration_ablation(
    scenario_count: int = 500,
    output_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Compare calibration, mechanism, and normalization on development seeds."""
    if scenario_count < 1:
        raise ValueError("scenario_count must be positive.")
    root = (
        Path(output_dir)
        if output_dir is not None
        else Path(__file__).resolve().parents[1] / "results"
    )
    root.mkdir(parents=True, exist_ok=True)
    normals = {
        family: ServiceSCM(family=family).sample(2000, np.random.default_rng(7))
        for family in ("standard", "subtle", "amplified", "subtle_amplified")
    }
    return _run_development_calibration_ablation(normals, root, scenario_count)


def run_detection_start_ablation(
    scenario_count: int = 500,
    output_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Compare change-point estimators using development seeds only."""
    if scenario_count < 1:
        raise ValueError("scenario_count must be positive.")
    root = (
        Path(output_dir)
        if output_dir is not None
        else Path(__file__).resolve().parents[1] / "results"
    )
    root.mkdir(parents=True, exist_ok=True)
    normals = {
        family: ServiceSCM(family=family).sample(2000, np.random.default_rng(7))
        for family in ("standard", "subtle", "amplified", "subtle_amplified")
    }
    return _run_detection_start_ablation(normals, root, scenario_count)


def run_detection_variance_ablation(
    scenario_count: int = 500,
    healthy_scenarios: int = 300,
    output_dir: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare spread-sensitive detection on development faults and healthy windows."""
    if scenario_count < 1 or healthy_scenarios < 1:
        raise ValueError("scenario counts must be positive.")
    root = (
        Path(output_dir)
        if output_dir is not None
        else Path(__file__).resolve().parents[1] / "results"
    )
    root.mkdir(parents=True, exist_ok=True)
    normal = ServiceSCM().sample(2000, np.random.default_rng(7))
    engine = CausalRCA(ServiceSCM()).fit(normal)
    detectors = {
        "before": IncidentDetector(
            engine, variance_detection=False
        ).fit(normal, target_false_alarm=0.001),
        "with_spread": IncidentDetector(
            engine, variance_detection=True
        ).fit(normal, target_false_alarm=0.001),
    }
    tasks = [
        ("faulty", seed) for seed in range(5000, 5000 + scenario_count)
    ] + [
        ("healthy", 20_000 + offset) for offset in range(healthy_scenarios)
    ]
    rows: list[dict[str, Any]] = []
    print(
        f"Comparing detector variants on {scenario_count} development faults "
        f"and {healthy_scenarios} healthy windows."
    )
    with ProcessPoolExecutor(
        max_workers=_max_workers(len(tasks)),
        initializer=_initialize_detection_variance_worker,
        initargs=(detectors,),
    ) as executor:
        for completed, result_rows in enumerate(
            executor.map(_evaluate_detection_variance_case, tasks), 1
        ):
            rows.extend(result_rows)
            if completed % 50 == 0:
                print(
                    f"Completed {completed}/{len(tasks)} detector comparisons.",
                    flush=True,
                )

    detail = pd.DataFrame(rows)
    summaries: list[dict[str, Any]] = []
    for variant, subset in detail.groupby("variant"):
        faulty = subset.loc[subset["case_type"] == "faulty"]
        healthy = subset.loc[subset["case_type"] == "healthy"]
        summaries.append(
            {
                "variant": variant,
                "fault_scenarios": len(faulty),
                "timely_detections": int(faulty["timely"].sum()),
                "missed": int(faulty["missed"].sum()),
                "early_alarms": int(faulty["early_alarm"].sum()),
                "detection_rate": float(faulty["timely"].mean()),
                "healthy_windows": len(healthy),
                "false_alarms": int(healthy["has_incident"].sum()),
                "false_alarm_rate": float(healthy["has_incident"].mean()),
                "false_alarm_target": 0.001,
                "meets_false_alarm_target": bool(
                    healthy["has_incident"].mean() <= 0.001
                ),
            }
        )
    summary = pd.DataFrame(summaries).sort_values("variant").reset_index(drop=True)
    kind_rows: list[dict[str, Any]] = []
    for variant, subset in detail.loc[
        detail["case_type"] == "faulty"
    ].groupby("variant"):
        for fault_kind, category in subset.groupby("fault_kind"):
            kind_rows.append(
                {
                    "variant": variant,
                    "fault_kind": fault_kind,
                    "scenarios": len(category),
                    "timely_detections": int(category["timely"].sum()),
                    "missed": int(category["missed"].sum()),
                    "early_alarms": int(category["early_alarm"].sum()),
                    "detection_rate": float(category["timely"].mean()),
                }
            )
    by_kind = pd.DataFrame(kind_rows).sort_values(
        ["fault_kind", "variant"]
    ).reset_index(drop=True)
    summary.to_csv(root / "detection_variance_development.csv", index=False)
    by_kind.to_csv(root / "detection_variance_by_kind.csv", index=False)
    print("\nDevelopment detection comparison")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print(by_kind.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    return summary, by_kind


def _evaluate_scenario(
    task: tuple[str, int],
) -> tuple[
    list[dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
]:
    family, seed = task
    if family not in _WORKER_NORMALS or family not in _WORKER_TRUE_ENGINES:
        raise RuntimeError("Benchmark worker was not initialized.")
    normal = _WORKER_NORMALS[family]
    true_engine = _WORKER_TRUE_ENGINES[family]
    _, faulty, ground_truth = make_scenario(seed, fault_start=300, family=family)
    faults = _faults(ground_truth)
    actual_nodes = tuple(fault.node for fault in faults)
    incident_start = min(fault.start for fault in faults)
    fault_kind = "double_fault" if isinstance(ground_truth, FaultSet) else faults[0].kind
    magnitude = max(abs(fault.magnitude) for fault in faults)
    rankings: dict[str, Ranking] = {
        "random": rank_random(NODES, seed),
        "loudest": rank_loudest(normal, faulty, incident_start),
        "most_upstream_anomalous": rank_most_upstream_anomalous(
            normal, faulty, incident_start, NODES
        ),
        "causal_local": true_engine.rank_local(faulty, incident_start),
        "causal_counterfactual": true_engine.rank_counterfactual(
            faulty, incident_start
        ),
    }
    confidence = true_engine.confidence(rankings["causal_counterfactual"])
    magnitude_bin = _magnitude_bin(faults[0] if len(faults) == 1 else ground_truth)
    methods = (
        "random",
        "loudest",
        "most_upstream_anomalous",
        "causal_local",
        "causal_counterfactual",
    )
    detailed: list[dict[str, object]] = []
    for method in methods:
        row: dict[str, object] = {
            "seed": seed,
            "family": family,
            "method": method,
            "fault_kind": fault_kind,
            "fault_node": actual_nodes[0],
            "fault_nodes": "|".join(actual_nodes),
            "predicted_node": str(rankings[method].iloc[0]["node"]),
            "magnitude": magnitude,
            "magnitude_bin": magnitude_bin,
        }
        row.update(_metrics(rankings[method], actual_nodes))
        if method == "causal_counterfactual":
            row.update(
                {
                    "confidence": confidence["confidence"],
                    "confidence_bin": confidence["confidence_bin"],
                    "confidence_ambiguous": confidence["ambiguous"],
                }
            )
        detailed.append(row)

    detection_rows: list[dict[str, object]] = []
    detector = _DETECTION_FAMILY_WORKERS.get(family)
    if detector is not None:
        detection = detector.detect(faulty)
        detected = bool(detection["has_incident"])
        delay = (
            float(detection["alarm_time"] - incident_start) if detected else None
        )
        timely = detected and delay is not None and delay >= 0
        early = detected and delay is not None and delay < 0
        detection_rows.append(
            {
                "family": family,
                "seed": seed,
                "fault_kind": fault_kind,
                "magnitude_bin": magnitude_bin,
                "has_incident": detected,
                "timely": bool(timely),
                "missed": not detected,
                "early_alarm": bool(early),
                "start_time_error": (
                    abs(float(detection["incident_start"] - incident_start))
                    if timely
                    else None
                ),
                "delay": delay if timely else None,
                "root_cause_top1": (
                    _metrics(rankings["causal_counterfactual"], actual_nodes)[
                        "top1_accuracy"
                    ]
                    if timely
                    else None
                ),
                "root_cause_top3": (
                    _metrics(rankings["causal_counterfactual"], actual_nodes)[
                        "top3_accuracy"
                    ]
                    if timely
                    else None
                ),
                "warning_count": int(detection.get("warning_count", 0)),
            }
        )

    robustness: list[dict[str, object]] = []
    for variant_family, name, engine, precision, recall in (
        _WORKER_GRAPH_VARIANTS
        if 2000 <= seed < 2000 + _WORKER_ROBUSTNESS_LIMIT
        else ()
    ):
        if family != variant_family:
            continue
        ranking = engine.rank_counterfactual(faulty, incident_start)
        row = {
            "seed": seed,
            "family": family,
            "graph": name,
            "edge_precision": precision,
            "edge_recall": recall,
        }
        row.update(_metrics(ranking, actual_nodes))
        robustness.append(row)
    return detailed, robustness, detection_rows


def _initialize_detection_worker(detector: IncidentDetector) -> None:
    _limit_worker_threads()
    global _DETECTION_WORKER
    _DETECTION_WORKER = detector


def _initialize_detection_start_worker(
    detectors: dict[str, IncidentDetector],
) -> None:
    _limit_worker_threads()
    global _DETECTION_START_WORKERS
    _DETECTION_START_WORKERS = detectors


def _initialize_detection_variance_worker(
    detectors: dict[str, IncidentDetector],
) -> None:
    _limit_worker_threads()
    global _DETECTION_VARIANCE_WORKERS
    _DETECTION_VARIANCE_WORKERS = detectors


def _initialize_healthy_detection_worker(
    detectors: dict[str, IncidentDetector],
) -> None:
    _limit_worker_threads()
    global _HEALTHY_DETECTION_WORKERS
    _HEALTHY_DETECTION_WORKERS = detectors


def _healthy_detection_limits(
    detector: IncidentDetector, frame: pd.DataFrame
) -> dict[str, Any]:
    prepared, _ = detector.engine._prepare_frame(frame)
    z_scores = detector.engine._residuals_prepared(prepared).to_numpy()
    scores = np.sum(z_scores**2, axis=1)
    cusum, _ = detector._cusum(scores)
    node_spread = (
        np.log(z_scores**2 + 1e-12) - detector.healthy_log_squared_mean
    )
    spread_scores = node_spread.max(axis=1)
    spread_cusum, _ = detector._cusum(
        spread_scores, detector.variance_cusum_drift
    )
    base_run = 0
    spread_run = 0
    spread_run_node = -1
    base_alarm = False
    spread_alarm = False
    for index, score in enumerate(scores):
        base_run = base_run + 1 if score > detector.score_threshold else 0
        if (
            base_run >= 5
            and cusum[index] >= detector.cusum_threshold
        ):
            base_alarm = True
        spread_node = int(np.argmax(node_spread[index]))
        if spread_scores[index] > detector.variance_score_threshold:
            spread_run = spread_run + 1 if spread_node == spread_run_node else 1
            spread_run_node = spread_node
        else:
            spread_run = 0
            spread_run_node = -1
        if (
            detector.variance_detection
            and spread_run >= 3
            and spread_cusum[index] >= detector.variance_cusum_threshold
        ):
            spread_alarm = True
    return {
        "max_score": float(np.max(scores)),
        "max_cusum": float(np.max(cusum)),
        "max_spread_score": float(np.max(spread_scores)),
        "max_spread_cusum": float(np.max(spread_cusum)),
        "base_alarm": base_alarm,
        "spread_alarm": spread_alarm,
    }


def _evaluate_healthy_detection_limits(
    task: tuple[str, int],
) -> dict[str, Any]:
    family, seed = task
    detector = _HEALTHY_DETECTION_WORKERS.get(family)
    if detector is None:
        raise RuntimeError("Healthy detection worker was not initialized.")
    frame = ServiceSCM(family).sample(600, np.random.default_rng(seed))
    return {
        "family": family,
        "seed": seed,
        **_healthy_detection_limits(detector, frame),
    }


def _calibrate_family_detector_thresholds(
    detectors: dict[str, IncidentDetector],
    output_dir: Path,
    healthy_scenarios: int = 300,
) -> pd.DataFrame:
    tasks = [
        (family, seed)
        for family in detectors
        for seed in range(5000, 5000 + healthy_scenarios)
    ]
    worker_count = _max_workers(len(tasks))
    chunk_size = max(1, len(tasks) // max(1, worker_count * 16))
    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(
        max_workers=worker_count,
        initializer=_initialize_healthy_detection_worker,
        initargs=(detectors,),
    ) as executor:
        rows.extend(
            executor.map(
                _evaluate_healthy_detection_limits,
                tasks,
                chunksize=chunk_size,
            )
        )
    detail = pd.DataFrame(rows)
    summary = detail.groupby("family", as_index=False).agg(
        healthy_windows=("seed", "nunique"),
        base_false_alarms_before_adjustment=("base_alarm", "sum"),
        spread_false_alarms_before_adjustment=("spread_alarm", "sum"),
        max_score=("max_score", "max"),
        max_cusum=("max_cusum", "max"),
        max_spread_score=("max_spread_score", "max"),
        max_spread_cusum=("max_spread_cusum", "max"),
    )
    for row in summary.to_dict("records"):
        detector = detectors[row["family"]]
        if row["base_false_alarms_before_adjustment"]:
            detector.cusum_threshold = max(
                detector.cusum_threshold,
                float(np.nextafter(row["max_cusum"], np.inf)),
            )
        if row["spread_false_alarms_before_adjustment"]:
            detector.variance_cusum_threshold = max(
                detector.variance_cusum_threshold,
                float(np.nextafter(row["max_spread_cusum"], np.inf)),
            )
    for column in (
        "score_threshold",
        "cusum_threshold",
        "variance_score_threshold",
        "variance_cusum_threshold",
    ):
        summary[column] = summary["family"].map(
            {
                family: getattr(detector, column)
                for family, detector in detectors.items()
            }
        )
    summary["dev_false_alarms_after_adjustment"] = 0
    summary["target_false_alarm"] = 0.001
    summary.to_csv(
        output_dir / "detection_thresholds_development.csv", index=False
    )
    print("\nDevelopment healthy-window detector thresholds")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    return summary


def _apply_family_detector_thresholds(
    detectors: dict[str, IncidentDetector], output_dir: Path
) -> pd.DataFrame:
    path = output_dir / "detection_thresholds_development.csv"
    if not path.exists():
        raise FileNotFoundError(
            "Run healthy development-window calibration before held-out detection."
        )
    thresholds = pd.read_csv(path)
    for row in thresholds.to_dict("records"):
        detector = detectors[row["family"]]
        for column in (
            "score_threshold",
            "cusum_threshold",
            "variance_score_threshold",
            "variance_cusum_threshold",
        ):
            setattr(detector, column, float(row[column]))
    return thresholds


def run_detection_family_development(
    healthy_scenarios: int = 300,
    output_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Set family-specific alarm thresholds using healthy development windows only."""
    if healthy_scenarios < 1:
        raise ValueError("healthy_scenarios must be positive.")
    root = (
        Path(output_dir)
        if output_dir is not None
        else Path(__file__).resolve().parents[1] / "results"
    )
    root.mkdir(parents=True, exist_ok=True)
    detectors: dict[str, IncidentDetector] = {}
    for family in SCENARIO_FAMILIES:
        scm = ServiceSCM(family)
        normal = scm.sample(2000, np.random.default_rng(7))
        engine = CausalRCA(scm).fit(normal)
        detectors[family] = IncidentDetector(engine).fit(
            normal, target_false_alarm=0.001
        )
    return _calibrate_family_detector_thresholds(
        detectors, root, healthy_scenarios
    )


def _evaluate_healthy_detection_window(
    task: tuple[str, int],
) -> dict[str, Any]:
    family, seed = task
    detector = _HEALTHY_DETECTION_WORKERS.get(family)
    if detector is None:
        raise RuntimeError("Healthy detection worker was not initialized.")
    frame = ServiceSCM(family).sample(600, np.random.default_rng(seed))
    result = detector.detect(frame)
    return {
        "family": family,
        "seed": seed,
        "has_incident": bool(result["has_incident"]),
        "warning_count": int(result.get("warning_count", 0)),
    }


def _run_healthy_detection_benchmark(
    detectors: dict[str, IncidentDetector], scenario_count: int
) -> pd.DataFrame:
    tasks = [
        (family, 30000 + offset)
        for family in detectors
        for offset in range(scenario_count)
    ]
    worker_count = _max_workers(len(tasks))
    chunk_size = max(1, len(tasks) // max(1, worker_count * 16))
    with ProcessPoolExecutor(
        max_workers=worker_count,
        initializer=_initialize_healthy_detection_worker,
        initargs=(detectors,),
    ) as executor:
        rows = list(
            executor.map(
                _evaluate_healthy_detection_window,
                tasks,
                chunksize=chunk_size,
            )
        )
    return pd.DataFrame(rows)


def _summarize_detection_by_family(
    fault_rows: pd.DataFrame, healthy_rows: pd.DataFrame
) -> pd.DataFrame:
    summaries: list[dict[str, Any]] = []
    for family in SCENARIO_FAMILIES:
        faults = fault_rows.loc[fault_rows["family"] == family]
        healthy = healthy_rows.loc[healthy_rows["family"] == family]
        timely = faults.loc[faults["timely"]]
        summaries.append(
            {
                "family": family,
                "faulty_windows": len(faults),
                "timely_detections": int(faults["timely"].sum()),
                "missed": int(faults["missed"].sum()),
                "early_alarms": int(faults["early_alarm"].sum()),
                "detection_rate": (
                    float(faults["timely"].mean()) if len(faults) else np.nan
                ),
                "start_time_mae_timely": (
                    float(timely["start_time_error"].mean())
                    if not timely.empty
                    else np.nan
                ),
                "mean_detection_delay_timely": (
                    float(timely["delay"].mean()) if not timely.empty else np.nan
                ),
                "root_cause_evaluated": len(timely),
                "root_cause_top1": (
                    float(timely["root_cause_top1"].mean())
                    if not timely.empty
                    else np.nan
                ),
                "root_cause_top3": (
                    float(timely["root_cause_top3"].mean())
                    if not timely.empty
                    else np.nan
                ),
                "healthy_windows": len(healthy),
                "false_alarms": int(healthy["has_incident"].sum()),
                "false_alarm_rate": (
                    float(healthy["has_incident"].mean())
                    if len(healthy)
                    else np.nan
                ),
                "target_false_alarm": 0.001,
                "healthy_warning_count": int(healthy["warning_count"].sum()),
            }
        )
    return pd.DataFrame(summaries)


def _summarize_detection_breakdown(
    fault_rows: pd.DataFrame, column: str
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (family, category), group in fault_rows.groupby(
        ["family", column], dropna=False
    ):
        timely = group.loc[group["timely"]]
        rows.append(
            {
                "family": family,
                "category": category,
                "scenarios": len(group),
                "timely_detections": int(group["timely"].sum()),
                "missed": int(group["missed"].sum()),
                "early_alarms": int(group["early_alarm"].sum()),
                "detection_rate": float(group["timely"].mean()),
                "start_time_mae_timely": (
                    float(timely["start_time_error"].mean())
                    if not timely.empty
                    else np.nan
                ),
                "mean_detection_delay_timely": (
                    float(timely["delay"].mean()) if not timely.empty else np.nan
                ),
            }
        )
    return pd.DataFrame(rows)


def _evaluate_detection_start_case(
    task: tuple[str, int],
) -> dict[str, Any]:
    family, seed = task
    if family not in _DETECTION_START_WORKERS:
        raise RuntimeError("Detection-start worker was not initialized.")
    _, frame, fault = make_scenario(seed, fault_start=300, family=family)
    row: dict[str, Any] = {
        "family": family,
        "seed": seed,
        "true_start": fault.start,
    }
    for estimator in ("current", "cusum_argmax"):
        detection = _DETECTION_START_WORKERS[family].detect(
            frame, start_estimator=estimator
        )
        row[f"{estimator}_has_incident"] = detection["has_incident"]
        row[f"{estimator}_alarm_time"] = detection["alarm_time"]
        row[f"{estimator}_estimated_start"] = detection["incident_start"]
    return row


def _evaluate_detection_variance_case(
    task: tuple[str, int],
) -> list[dict[str, Any]]:
    case_type, seed = task
    if not _DETECTION_VARIANCE_WORKERS:
        raise RuntimeError("Detection-variance worker was not initialized.")
    fault: Fault | None = None
    if case_type == "faulty":
        _, frame, fault = make_scenario(
            seed, fault_start=300, family="standard"
        )
    elif case_type == "healthy":
        frame = ServiceSCM().sample(600, np.random.default_rng(seed))
    else:
        raise ValueError(f"Unknown detection comparison case: {case_type}")

    rows: list[dict[str, Any]] = []
    for variant, detector in _DETECTION_VARIANCE_WORKERS.items():
        result = detector.detect(frame)
        detected = bool(result["has_incident"])
        timely = (
            detected
            and fault is not None
            and result["alarm_time"] >= fault.start
        )
        early = (
            detected
            and fault is not None
            and result["alarm_time"] < fault.start
        )
        rows.append(
            {
                "variant": variant,
                "case_type": case_type,
                "fault_kind": fault.kind if fault is not None else None,
                "has_incident": detected,
                "timely": timely,
                "missed": fault is not None and not timely and not early,
                "early_alarm": early,
            }
        )
    return rows


def _run_detection_start_ablation(
    normals: dict[str, pd.DataFrame],
    output_dir: Path,
    scenario_count: int = 500,
) -> pd.DataFrame:
    detectors: dict[str, IncidentDetector] = {}
    for family, normal in normals.items():
        engine = CausalRCA(ServiceSCM(family=family)).fit(normal)
        detectors[family] = IncidentDetector(engine).fit(
            normal, target_false_alarm=0.001
        )
    tasks = [
        (family, seed)
        for family in normals
        for seed in range(5000, 5000 + scenario_count)
    ]
    diagnostics: list[dict[str, Any]] = []
    print(
        f"Comparing detection start estimators on {len(tasks)} development scenarios."
    )
    with ProcessPoolExecutor(
        max_workers=_max_workers(len(tasks)),
        initializer=_initialize_detection_start_worker,
        initargs=(detectors,),
    ) as executor:
        for completed, row in enumerate(
            executor.map(_evaluate_detection_start_case, tasks), 1
        ):
            diagnostics.append(row)
            if completed % 50 == 0:
                print(
                    f"Completed {completed}/{len(tasks)} detection diagnostics.",
                    flush=True,
                )

    diagnostic_df = pd.DataFrame(diagnostics)
    summaries: list[dict[str, Any]] = []
    for estimator in ("current", "cusum_argmax"):
        for family in normals:
            subset = diagnostic_df.loc[diagnostic_df["family"] == family]
            alarms = subset[f"{estimator}_has_incident"]
            alarm_times = pd.to_numeric(
                subset[f"{estimator}_alarm_time"], errors="coerce"
            )
            early = alarms & (alarm_times < subset["true_start"])
            timely = alarms & ~early
            start_errors = (
                subset.loc[timely, f"{estimator}_estimated_start"]
                - subset.loc[timely, "true_start"]
            ).abs()
            summaries.append(
                {
                    "estimator": estimator,
                    "family": family,
                    "scenarios": len(subset),
                    "timely_detections": int(timely.sum()),
                    "missed": int((~alarms).sum()),
                    "early_alarms": int(early.sum()),
                    "detection_rate": float(timely.mean()),
                    "start_time_mae_timely": (
                        float(start_errors.mean()) if not start_errors.empty else None
                    ),
                    "mean_alarm_time_timely": (
                        float(subset.loc[timely, f"{estimator}_alarm_time"].mean())
                        if timely.any()
                        else None
                    ),
                    "mean_estimated_start_timely": (
                        float(
                            subset.loc[
                                timely, f"{estimator}_estimated_start"
                            ].mean()
                        )
                        if timely.any()
                        else None
                    ),
                    "mean_true_start_timely": (
                        float(subset.loc[timely, "true_start"].mean())
                        if timely.any()
                        else None
                    ),
                }
            )
    summary = pd.DataFrame(summaries)
    diagnostic_df.to_csv(output_dir / "detection_start_diagnostics.csv", index=False)
    summary.to_csv(output_dir / "detection_start_ablation.csv", index=False)
    print("\nDevelopment detection-start ablation")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    return summary


def _evaluate_detection_case(
    task: tuple[str, int, int],
) -> dict[str, Any]:
    detector = _DETECTION_WORKER
    if detector is None:
        raise RuntimeError("Detection benchmark worker was not initialized.")
    case_type, seed, fault_start = task
    fault: Fault | None = None
    if case_type == "faulty":
        _, frame, fault = make_scenario(seed, fault_start=fault_start)
    elif case_type == "healthy":
        frame = ServiceSCM().sample(600, np.random.default_rng(seed))
        fault = None
    else:
        raise ValueError(f"Unknown detection benchmark case: {case_type}")

    detection = detector.detect(frame)
    row: dict[str, Any] = {
        "case_type": case_type,
        "has_incident": detection["has_incident"],
        "detected_after_start": False,
        "missed": not detection["has_incident"] if fault is not None else None,
        "early_alarm": False,
        "fault_kind": fault.kind if fault is not None else None,
        "magnitude_bin": _magnitude_bin(fault) if fault is not None else None,
        "start_error": None,
        "delay": None,
        "top1": None,
        "top3": None,
    }
    if fault is None or not detection["has_incident"]:
        return row
    delay = float(detection["alarm_time"] - fault.start)
    row["detected_after_start"] = delay >= 0
    row["early_alarm"] = delay < 0
    if delay < 0:
        return row

    row["start_error"] = abs(float(detection["incident_start"] - fault.start))
    row["delay"] = delay
    ranking = detector.engine.rank_counterfactual(frame, detection["incident_start"])
    metrics = _metrics(ranking, fault.node)
    row["top1"] = metrics["top1_accuracy"]
    row["top3"] = metrics["top3_accuracy"]
    return row


def _run_detection_benchmark(
    normal: pd.DataFrame,
    engine: CausalRCA,
    output_dir: Path,
    scenario_count: int = 300,
) -> pd.DataFrame:
    detector = IncidentDetector(engine).fit(normal, target_false_alarm=0.001)
    faulty_tasks = []
    for offset in range(scenario_count):
        seed = 10_000 + offset
        fault_start = int(
            np.random.default_rng(seed + 1_000_000).integers(180, 401)
        )
        faulty_tasks.append(("faulty", seed, fault_start))
    healthy_tasks = [
        ("healthy", 20_000 + offset, 0) for offset in range(scenario_count)
    ]
    tasks = faulty_tasks + healthy_tasks
    rows: list[dict[str, Any]] = []
    print(
        f"Running detection benchmark: {scenario_count} faulty and "
        f"{scenario_count} healthy windows."
    )
    with ProcessPoolExecutor(
        max_workers=_max_workers(len(tasks)),
        initializer=_initialize_detection_worker,
        initargs=(detector,),
    ) as executor:
        for completed, row in enumerate(executor.map(_evaluate_detection_case, tasks), 1):
            rows.append(row)
            if completed % 50 == 0:
                print(
                    f"Completed {completed}/{len(tasks)} detection windows.",
                    flush=True,
                )

    faulty_results = [row for row in rows if row["case_type"] == "faulty"]
    healthy_results = [row for row in rows if row["case_type"] == "healthy"]
    detected = [row for row in faulty_results if row["detected_after_start"]]
    missed = [row for row in faulty_results if row["missed"]]
    early_alarms = [row for row in faulty_results if row["early_alarm"]]
    root_cause_results = [row for row in detected if row["top1"] is not None]

    def mean_metric(rows: list[dict[str, Any]], column: str) -> float | None:
        values = [float(row[column]) for row in rows if row[column] is not None]
        return float(np.mean(values)) if values else None

    summary = pd.DataFrame(
        [
            {
                "faulty_windows": len(faulty_results),
                "detected_after_start": len(detected),
                "missed": len(missed),
                "early_alarms": len(early_alarms),
                "detection_rate": len(detected) / len(faulty_results),
                "start_time_mae_detected": mean_metric(detected, "start_error"),
                "mean_detection_delay_detected": mean_metric(detected, "delay"),
                "root_cause_evaluated": len(root_cause_results),
                "root_cause_top1": mean_metric(root_cause_results, "top1"),
                "root_cause_top3": mean_metric(root_cause_results, "top3"),
                "healthy_windows": len(healthy_results),
                "false_alarms": sum(row["has_incident"] for row in healthy_results),
                "false_alarm_rate": sum(
                    row["has_incident"] for row in healthy_results
                )
                / len(healthy_results),
                "target_false_alarm": detector.target_false_alarm,
            }
        ]
    )
    breakdown_rows: list[dict[str, Any]] = []
    for column, breakdown in (
        ("magnitude_bin", "magnitude"),
        ("fault_kind", "fault_kind"),
    ):
        categories = sorted(
            {str(row[column]) for row in faulty_results if row[column] is not None}
        )
        for category in categories:
            category_rows = [
                row for row in faulty_results if row[column] == category
            ]
            category_detected = [
                row for row in category_rows if row["detected_after_start"]
            ]
            breakdown_rows.append(
                {
                    "breakdown": breakdown,
                    "category": category,
                    "scenarios": len(category_rows),
                    "timely_detections": len(category_detected),
                    "missed": sum(row["missed"] for row in category_rows),
                    "early_alarms": sum(
                        row["early_alarm"] for row in category_rows
                    ),
                    "detection_rate": len(category_detected) / len(category_rows),
                    "start_time_mae_timely": mean_metric(
                        category_detected, "start_error"
                    ),
                    "mean_detection_delay_timely": mean_metric(
                        category_detected, "delay"
                    ),
                }
            )
    breakdown = pd.DataFrame(breakdown_rows)
    summary.to_csv(output_dir / "detection.csv", index=False)
    breakdown.loc[breakdown["breakdown"] == "magnitude"].drop(
        columns="breakdown"
    ).to_csv(output_dir / "detection_by_magnitude.csv", index=False)
    breakdown.loc[breakdown["breakdown"] == "fault_kind"].drop(
        columns="breakdown"
    ).to_csv(output_dir / "detection_by_kind.csv", index=False)
    print("\nDetection benchmark (fixed-seed simulated windows)")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    return summary


def run_detection_benchmark(
    scenario_count: int = 300,
    output_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Run the held-out standard-family detection benchmark only."""
    if scenario_count < 1:
        raise ValueError("scenario_count must be positive.")
    root = (
        Path(output_dir)
        if output_dir is not None
        else Path(__file__).resolve().parents[1] / "results"
    )
    root.mkdir(parents=True, exist_ok=True)
    scm = ServiceSCM()
    normal = scm.sample(2000, np.random.default_rng(7))
    engine = CausalRCA(scm).fit(normal)
    return _run_detection_benchmark(normal, engine, root, scenario_count)


def _faults(ground_truth: GroundTruth) -> tuple[Fault, ...]:
    return ground_truth.faults if isinstance(ground_truth, FaultSet) else (ground_truth,)


def _metrics(
    ranking: Ranking, actual_node: str | tuple[str, ...]
) -> dict[str, float]:
    ranked = ranking["node"].tolist()
    actual_nodes = (actual_node,) if isinstance(actual_node, str) else actual_node
    positions = [
        ranked.index(node) + 1 if node in ranked else len(ranked) + 1
        for node in actual_nodes
    ]
    best_position = min(positions)
    metrics = {
        "top1_accuracy": float(best_position == 1),
        "top3_accuracy": float(best_position <= 3),
        "mean_reciprocal_rank": 1.0 / best_position,
    }
    if len(actual_nodes) > 1:
        metrics["both_causes_in_top2"] = float(all(position <= 2 for position in positions))
        metrics["at_least_one_cause_in_top1"] = float(best_position == 1)
    return metrics


def _magnitude_bin(fault: GroundTruth) -> str:
    if isinstance(fault, FaultSet):
        return "multiple"
    if fault.kind == "mechanism_shift":
        return "edge_factor"
    amount = abs(fault.magnitude)
    if amount < 3:
        return "2.0-<3.0"
    if amount < 4:
        return "3.0-<4.0"
    if amount < 5:
        return "4.0-<5.0"
    return "5.0-6.0"


def _calibrate_confidence_thresholds(
    confidence_rows: pd.DataFrame,
) -> dict[str, float]:
    """Choose global confidence bands from development margins and accuracy."""
    margins = confidence_rows["confidence"].to_numpy(dtype=float)
    correct = confidence_rows["top1_accuracy"].to_numpy(dtype=float)
    fallback = {"ambiguity": 0.08, "high": 0.4}
    if len(margins) < 3 or not np.isfinite(margins).all():
        return fallback
    candidates = np.unique(
        np.quantile(margins, np.linspace(0.0, 1.0, min(21, len(margins) + 1)))
    )
    minimum_count = max(1, int(np.ceil(len(margins) * 0.05)))
    best: tuple[tuple[float, ...], dict[str, float]] | None = None
    for ambiguity in candidates:
        for high in candidates:
            if high <= ambiguity:
                continue
            low_mask = margins < ambiguity
            middle_mask = (margins >= ambiguity) & (margins < high)
            high_mask = margins >= high
            counts = (int(low_mask.sum()), int(middle_mask.sum()), int(high_mask.sum()))
            if min(counts) < minimum_count:
                continue
            accuracies = (
                float(correct[low_mask].mean()),
                float(correct[middle_mask].mean()),
                float(correct[high_mask].mean()),
            )
            monotonic = accuracies[0] <= accuracies[1] <= accuracies[2]
            key = (
                float(monotonic),
                accuracies[2],
                counts[2] / len(margins),
                accuracies[1],
                -accuracies[0],
            )
            thresholds = {
                "ambiguity": float(ambiguity),
                "high": float(high),
            }
            if best is None or key > best[0]:
                best = (key, thresholds)
    return best[1] if best is not None else fallback


def _set_confidence_thresholds(
    engines: dict[str, CausalRCA], output_dir: Path
) -> pd.DataFrame:
    threshold_path = output_dir / "confidence_thresholds_development.csv"
    if not threshold_path.exists():
        raise FileNotFoundError(
            "Run development confidence calibration before held-out evaluation."
        )
    thresholds = pd.read_csv(threshold_path).iloc[0]
    for engine in engines.values():
        engine.confidence_ambiguity_threshold = float(
            thresholds["ambiguity_threshold"]
        )
        engine.confidence_high_threshold = float(thresholds["high_threshold"])
    return pd.DataFrame([thresholds])


def _run_hardening_development(
    normals: dict[str, pd.DataFrame],
    engines: dict[str, CausalRCA],
    output_dir: Path,
    scenario_count: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    tasks = [
        (family, seed)
        for family in normals
        for seed in range(5000, 5000 + scenario_count)
    ]
    details: list[dict[str, object]] = []
    worker_count = _max_workers(len(tasks))
    chunk_size = max(1, len(tasks) // max(1, worker_count * 16))
    print(
        f"Running nine-family development ablation on {len(tasks)} scenarios."
    )
    with ProcessPoolExecutor(
        max_workers=worker_count,
        initializer=_initialize_worker,
        initargs=(normals, engines, (), 0),
    ) as executor:
        for completed, (scenario_rows, _, _) in enumerate(
            executor.map(_evaluate_scenario, tasks, chunksize=chunk_size), 1
        ):
            details.extend(scenario_rows)
            if completed % 100 == 0:
                print(
                    f"Completed {completed}/{len(tasks)} development scenarios.",
                    flush=True,
                )
    detail_df = pd.DataFrame(details)
    metric_columns = [
        "top1_accuracy",
        "top3_accuracy",
        "mean_reciprocal_rank",
        "both_causes_in_top2",
        "at_least_one_cause_in_top1",
    ]
    summary = (
        detail_df.groupby(["family", "method"], as_index=False)[metric_columns]
        .mean()
        .sort_values(["family", "method"])
        .reset_index(drop=True)
    )
    summary.to_csv(output_dir / "ablation_hardening_development.csv", index=False)
    confidence_rows = detail_df.loc[
        detail_df["method"] == "causal_counterfactual"
    ]
    selected = _calibrate_confidence_thresholds(confidence_rows)
    margins = confidence_rows["confidence"].to_numpy(dtype=float)
    correct = confidence_rows["top1_accuracy"].to_numpy(dtype=float)
    ambiguity = selected["ambiguity"]
    high = selected["high"]
    masks = (
        margins < ambiguity,
        (margins >= ambiguity) & (margins < high),
        margins >= high,
    )
    threshold_row = {
        "ambiguity_threshold": ambiguity,
        "high_threshold": high,
        "development_scenarios": len(confidence_rows),
        "low_coverage": float(masks[0].mean()),
        "low_accuracy": float(correct[masks[0]].mean()) if masks[0].any() else np.nan,
        "medium_coverage": float(masks[1].mean()),
        "medium_accuracy": float(correct[masks[1]].mean()) if masks[1].any() else np.nan,
        "high_coverage": float(masks[2].mean()),
        "high_accuracy": float(correct[masks[2]].mean()) if masks[2].any() else np.nan,
    }
    pd.DataFrame([threshold_row]).to_csv(
        output_dir / "confidence_thresholds_development.csv", index=False
    )
    for engine in engines.values():
        engine.confidence_ambiguity_threshold = ambiguity
        engine.confidence_high_threshold = high
    print("\nDevelopment ranking ablation")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print("\nDevelopment confidence thresholds")
    print(pd.DataFrame([threshold_row]).to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    return summary, detail_df


def run_nine_family_development(
    scenario_count: int = 500,
    output_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Evaluate all methods on development seeds and calibrate confidence bands."""
    if scenario_count < 1:
        raise ValueError("scenario_count must be positive.")
    root = (
        Path(output_dir)
        if output_dir is not None
        else Path(__file__).resolve().parents[1] / "results"
    )
    root.mkdir(parents=True, exist_ok=True)
    normals: dict[str, pd.DataFrame] = {}
    engines: dict[str, CausalRCA] = {}
    for family in SCENARIO_FAMILIES:
        scm = ServiceSCM(family=family)
        normal = scm.sample(2000, np.random.default_rng(7))
        normals[family] = normal
        engines[family] = CausalRCA(scm).fit(normal)
    summary, _ = _run_hardening_development(
        normals, engines, root, scenario_count
    )
    return summary


def run_benchmark(
    n_scenarios: int = 500,
    output_dir: str | Path | None = None,
    detection_scenarios: int = 300,
    development_scenarios: int = 500,
    include_development: bool = False,
) -> dict[str, pd.DataFrame]:
    """Run held-out deterministic incidents for each scenario family."""
    if n_scenarios < 1:
        raise ValueError("n_scenarios must be positive.")
    if detection_scenarios < 1:
        raise ValueError("detection_scenarios must be positive.")
    if development_scenarios < 1:
        raise ValueError("development_scenarios must be positive.")
    root = Path(output_dir) if output_dir is not None else Path(__file__).resolve().parents[1] / "results"
    root.mkdir(parents=True, exist_ok=True)

    families = SCENARIO_FAMILIES
    normals: dict[str, pd.DataFrame] = {}
    true_engines: dict[str, CausalRCA] = {}
    graph_variants: list[tuple[str, str, CausalRCA, float, float]] = []
    for family in families:
        scm = ServiceSCM(family=family)
        normal = scm.sample(2000, np.random.default_rng(7))
        normals[family] = normal
        true_engines[family] = CausalRCA(scm).fit(normal)
        if family in {"standard", "subtle_amplified"}:
            learned_graph = learn_graph(normal, NODES)
            graph_variants.append(
                (
                    family,
                    "learned_graph",
                    CausalRCA(learned_graph).fit(normal),
                    *edge_precision_recall(learned_graph, scm.graph),
                )
            )
            for pct in (10, 20, 30):
                fraction = pct / 100
                graph = perturb_graph(
                    scm.graph, fraction, fraction, seed=100 + pct
                )
                graph_variants.append(
                    (
                        family,
                        f"perturbed_{pct}pct",
                        CausalRCA(graph).fit(normal),
                        *edge_precision_recall(graph, scm.graph),
                    )
                )

    if include_development:
        legacy_normals = {
            family: normals[family]
            for family in (
                "standard",
                "subtle",
                "amplified",
                "subtle_amplified",
            )
        }
        legacy_paths = (
            root / "ablation.csv",
            root / "ablation_calibration.csv",
            root / "detection_start_ablation.csv",
        )
        if any(not path.exists() for path in legacy_paths):
            ablation = _run_development_ablation(
                legacy_normals, root, scenario_count=development_scenarios
            )
            calibration_ablation = _run_development_calibration_ablation(
                legacy_normals, root, scenario_count=development_scenarios
            )
            detection_start_ablation = _run_detection_start_ablation(
                legacy_normals, root, scenario_count=development_scenarios
            )
        else:
            ablation = pd.read_csv(legacy_paths[0])
            calibration_ablation = pd.read_csv(legacy_paths[1])
            detection_start_ablation = pd.read_csv(legacy_paths[2])
        hardening_ablation, development_detail = _run_hardening_development(
            normals, true_engines, root, scenario_count=development_scenarios
        )
    else:
        ablation_path = root / "ablation.csv"
        calibration_ablation_path = root / "ablation_calibration.csv"
        detection_start_path = root / "detection_start_ablation.csv"
        hardening_ablation_path = root / "ablation_hardening_development.csv"
        confidence_threshold_path = root / "confidence_thresholds_development.csv"
        detection_threshold_path = root / "detection_thresholds_development.csv"
        missing_development = [
            path.name
            for path in (
                ablation_path,
                calibration_ablation_path,
                detection_start_path,
                hardening_ablation_path,
                confidence_threshold_path,
                detection_threshold_path,
            )
            if not path.exists()
        ]
        if missing_development:
            raise FileNotFoundError(
                "Cannot skip development runs; missing results: "
                + ", ".join(missing_development)
            )
        ablation = pd.read_csv(ablation_path)
        calibration_ablation = pd.read_csv(calibration_ablation_path)
        detection_start_ablation = pd.read_csv(detection_start_path)
        hardening_ablation = pd.read_csv(hardening_ablation_path)
        development_detail = pd.DataFrame()
        _set_confidence_thresholds(true_engines, root)
    detectors = {
        family: IncidentDetector(true_engines[family]).fit(
            normals[family], target_false_alarm=0.001
        )
        for family in families
    }
    if include_development:
        detection_thresholds = _calibrate_family_detector_thresholds(
            detectors, root, healthy_scenarios=detection_scenarios
        )
    else:
        detection_thresholds = _apply_family_detector_thresholds(detectors, root)
    worker_graph_variants = tuple(graph_variants)
    robustness_limit = min(n_scenarios, 200)
    max_workers = _max_workers(n_scenarios * len(families))
    task_count = n_scenarios * len(families)
    chunk_size = max(1, task_count // max(1, max_workers * 16))
    print(
        f"Running {task_count} scenarios across {len(families)} families "
        f"with {max_workers} worker processes."
    )
    detailed: list[dict[str, object]] = []
    robustness: list[dict[str, object]] = []
    detection_details: list[dict[str, object]] = []
    scenario_tasks = [
        (family, seed)
        for family in families
        for seed in range(2000, 2000 + n_scenarios)
    ]
    with ProcessPoolExecutor(
        max_workers=max_workers,
        initializer=_initialize_worker,
        initargs=(
            normals,
            true_engines,
            worker_graph_variants,
            robustness_limit,
            detectors,
        ),
    ) as executor:
        scenarios = executor.map(
            _evaluate_scenario, scenario_tasks, chunksize=chunk_size
        )
        for completed, (
            scenario_detail,
            scenario_robustness,
            scenario_detection,
        ) in enumerate(
            scenarios, start=1
        ):
            detailed.extend(scenario_detail)
            robustness.extend(scenario_robustness)
            detection_details.extend(scenario_detection)
            if completed % 50 == 0:
                print(f"Completed {completed}/{task_count} scenarios.", flush=True)

    detail_df = pd.DataFrame(detailed)
    robustness_df = pd.DataFrame(robustness)
    detection_detail_df = pd.DataFrame(detection_details)
    healthy_detection_df = _run_healthy_detection_benchmark(
        detectors, detection_scenarios
    )
    detection_by_family = _summarize_detection_by_family(
        detection_detail_df, healthy_detection_df
    )
    metric_columns = [
        "top1_accuracy",
        "top3_accuracy",
        "mean_reciprocal_rank",
        "both_causes_in_top2",
        "at_least_one_cause_in_top1",
    ]
    standard_detail = detail_df.loc[detail_df["family"] == "standard"].copy()
    summary = standard_detail.groupby("method", as_index=False)[
        ["top1_accuracy", "top3_accuracy", "mean_reciprocal_rank"]
    ].mean()
    by_family = (
        detail_df.groupby(["family", "method"], as_index=False)[metric_columns].mean()
    )
    failure_details = []
    for row in detailed:
        for true_cause in str(row["fault_nodes"]).split("|"):
            if true_cause != row["predicted_node"]:
                failure_details.append(
                    {
                        "family": row["family"],
                        "method": row["method"],
                        "true_cause": true_cause,
                        "predicted_cause": row["predicted_node"],
                    }
                )
    incorrect = pd.DataFrame(
        failure_details,
        columns=["family", "method", "true_cause", "predicted_cause"],
    )
    failure_pairs = (
        incorrect.groupby(
            ["family", "method", "true_cause", "predicted_cause"], as_index=False
        )
        .size()
        .rename(
            columns={
                "size": "failures",
            }
        )
        .sort_values(
            ["family", "method", "failures", "true_cause", "predicted_cause"],
            ascending=[True, True, False, True, True],
        )
        .groupby(["family", "method"], as_index=False, group_keys=False)
        .head(5)
        .reset_index(drop=True)
    )
    by_kind = (
        standard_detail.groupby(["fault_kind", "method"], as_index=False)[metric_columns].mean()
    )
    by_node = (
        standard_detail.groupby(["fault_node", "method"], as_index=False)[metric_columns].mean()
    )
    by_magnitude = (
        standard_detail.groupby(["magnitude_bin", "method"], as_index=False)[metric_columns]
        .mean()
        .rename(columns={"magnitude_bin": "magnitude"})
    )
    robustness_summary = (
        robustness_df.groupby(["family", "graph"], as_index=False).agg(
            scenarios=("seed", "nunique"),
            edge_precision=("edge_precision", "first"),
            edge_recall=("edge_recall", "first"),
            top1_accuracy=("top1_accuracy", "mean"),
            top3_accuracy=("top3_accuracy", "mean"),
            mean_reciprocal_rank=("mean_reciprocal_rank", "mean"),
        )
        if not robustness_df.empty
        else pd.DataFrame(
            columns=[
                "graph",
                "edge_precision",
                "edge_recall",
                "top1_accuracy",
                "top3_accuracy",
                "mean_reciprocal_rank",
            ]
        )
    )

    summary.to_csv(root / "benchmark_summary.csv", index=False)
    by_family.to_csv(root / "benchmark_by_family.csv", index=False)
    failure_pairs.to_csv(root / "failure_pairs.csv", index=False)
    by_kind.to_csv(root / "benchmark_by_kind.csv", index=False)
    by_node.to_csv(root / "benchmark_by_node.csv", index=False)
    by_magnitude.to_csv(root / "benchmark_by_magnitude.csv", index=False)
    robustness_summary.to_csv(root / "robustness.csv", index=False)
    confidence_rows = detail_df.loc[
        detail_df["method"] == "causal_counterfactual"
    ].copy()
    reliability_rows = []
    for family in [*families, "all"]:
        subset = (
            confidence_rows
            if family == "all"
            else confidence_rows.loc[confidence_rows["family"] == family]
        )
        for confidence_bin, group in subset.groupby("confidence_bin"):
            reliability_rows.append(
                {
                    "family": family,
                    "confidence_bin": confidence_bin,
                    "scenarios": len(group),
                    "top1_accuracy": float(group["top1_accuracy"].mean()),
                    "mean_confidence": float(group["confidence"].mean()),
                }
            )
    confidence_reliability = pd.DataFrame(reliability_rows)
    confidence_reliability.to_csv(
        root / "confidence_reliability.csv", index=False
    )
    detection_by_family.to_csv(
        root / "detection_by_family.csv", index=False
    )
    _summarize_detection_breakdown(
        detection_detail_df, "fault_kind"
    ).to_csv(root / "detection_by_kind.csv", index=False)
    _summarize_detection_breakdown(
        detection_detail_df, "magnitude_bin"
    ).to_csv(root / "detection_by_magnitude.csv", index=False)
    standard_detection = detection_by_family.loc[
        detection_by_family["family"] == "standard"
    ].iloc[0]
    detection = pd.DataFrame(
        [
            {
                "faulty_windows": int(standard_detection["faulty_windows"]),
                "detected_after_start": int(
                    standard_detection["timely_detections"]
                ),
                "missed": int(standard_detection["missed"]),
                "early_alarms": int(standard_detection["early_alarms"]),
                "detection_rate": float(standard_detection["detection_rate"]),
                "start_time_mae_detected": float(
                    standard_detection["start_time_mae_timely"]
                ),
                "mean_detection_delay_detected": float(
                    standard_detection["mean_detection_delay_timely"]
                ),
                "root_cause_evaluated": int(
                    standard_detection["root_cause_evaluated"]
                ),
                "root_cause_top1": float(standard_detection["root_cause_top1"]),
                "root_cause_top3": float(standard_detection["root_cause_top3"]),
                "healthy_windows": int(standard_detection["healthy_windows"]),
                "false_alarms": int(standard_detection["false_alarms"]),
                "false_alarm_rate": float(standard_detection["false_alarm_rate"]),
                "target_false_alarm": 0.001,
            }
        ]
    )
    detection.to_csv(root / "detection.csv", index=False)

    print(f"\nBenchmark summary ({n_scenarios} scenarios)")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print("\nBy fault kind")
    print(by_kind.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print("\nBy fault node")
    print(by_node.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print("\nBy magnitude bin")
    print(by_magnitude.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print("\nBy family")
    print(by_family.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print("\nGraph robustness (estimated under stated assumptions)")
    print(robustness_summary.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print("\nDetection by family")
    print(
        detection_by_family.to_string(
            index=False, float_format=lambda value: f"{value:.3f}"
        )
    )
    print("\nConfidence reliability")
    print(
        confidence_reliability.to_string(
            index=False, float_format=lambda value: f"{value:.3f}"
        )
    )
    return {
        "summary": summary,
        "by_family": by_family,
        "failure_pairs": failure_pairs,
        "ablation": ablation,
        "calibration_ablation": calibration_ablation,
        "detection_start_ablation": detection_start_ablation,
        "hardening_ablation": hardening_ablation,
        "development_detail": development_detail,
        "confidence_reliability": confidence_reliability,
        "detection_by_family": detection_by_family,
        "detection_thresholds": detection_thresholds,
        "by_kind": by_kind,
        "by_node": by_node,
        "by_magnitude": by_magnitude,
        "robustness": robustness_summary,
        "detection": detection,
    }
