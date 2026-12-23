from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from src.benchmark import run_benchmark, run_detection_benchmark
from src.engine import CausalRCA
from src.simulator import Fault, FaultSet, NODES, ServiceSCM, make_scenario


def test_causal_rankings_find_hand_picked_faults() -> None:
    cases = (
        Fault("api", "shift", 3.0, 300),
        Fault("gateway", "shift", -3.0, 300),
        Fault("queue", "variance", 5.0, 300),
    )
    normal, _, _ = make_scenario(7, fault=cases[0])
    engine = CausalRCA(ServiceSCM()).fit(normal)

    for seed, fault in enumerate(cases, start=100):
        _, incident, _ = make_scenario(seed, fault=fault)
        assert engine.rank_local(incident, fault.start).iloc[0]["node"] == fault.node
        assert (
            engine.rank_counterfactual(incident, fault.start).iloc[0]["node"]
            == fault.node
        )


def test_counterfactual_ranking_matches_individual_traces() -> None:
    fault = Fault("api", "shift", 3.0, 300)
    normal, faulty, _ = make_scenario(41, fault=fault)
    engine = CausalRCA(
        ServiceSCM(), normalization="marginal", calibration="none"
    ).fit(normal)
    selected = faulty["t"] >= fault.start
    expected: list[tuple[str, float]] = []

    for candidate in engine.nodes:
        trace = engine.counterfactual_trace(faulty, fault.start, candidate)
        differences = (
            faulty.loc[selected, engine.nodes].to_numpy()
            - trace.loc[selected, engine.nodes].to_numpy()
        ) / np.array([engine.healthy_std[node] for node in engine.nodes])
        expected.append((candidate, float(np.mean(np.sum(differences**2, axis=1)))))
    expected_ranking = pd.DataFrame(expected, columns=["node", "score"]).sort_values(
        "score", ascending=False, ignore_index=True
    )

    pd.testing.assert_frame_equal(
        engine.rank_counterfactual(faulty, fault.start), expected_ranking
    )


def test_counterfactual_normalization_options_reuse_consistent_rankings() -> None:
    fault = Fault("api", "shift", 3.0, 300)
    normal, faulty, _ = make_scenario(41, fault=fault)
    engine = CausalRCA(ServiceSCM()).fit(normal)

    variants = engine.rank_counterfactual_options(faulty, fault.start)
    calibrated_variants = engine.rank_counterfactual_calibration_options(
        faulty, fault.start
    )
    for normalization in ("marginal", "residual"):
        pd.testing.assert_frame_equal(
            variants[normalization],
            engine.rank_counterfactual(
                faulty, fault.start, normalization=normalization
            ),
        )
    assert engine.rank_counterfactual(faulty, fault.start).equals(
        variants[engine.normalization]
    )
    pd.testing.assert_frame_equal(
        calibrated_variants[("marginal", engine.calibration)], variants["marginal"]
    )


def test_healthy_ratio_calibration_uses_only_healthy_validation_windows() -> None:
    normal = ServiceSCM().sample(2000, np.random.default_rng(41)).drop(columns="t")
    engine = CausalRCA(ServiceSCM(), calibration="healthy_ratio").fit(normal)
    validation = normal.iloc[int(len(normal) * 0.75) :]
    window_length = engine.calibration_window_length
    windows = [
        validation.iloc[start : start + window_length]
        for start in range(
            0, len(validation) - window_length + 1, engine.calibration_stride
        )
    ]

    calibrated_scores = pd.concat(
        [
            engine.rank_counterfactual(window, 0).set_index("node")["score"]
            for window in windows
        ],
        axis=1,
    )
    calibrated_z_scores = pd.concat(
        [
            engine.rank_counterfactual(window, 0, calibration="healthy_z").set_index(
                "node"
            )["score"]
            for window in windows
        ],
        axis=1,
    )

    assert set(engine.healthy_counterfactual_mean) == {"marginal", "residual"}
    assert np.allclose(calibrated_scores.mean(axis=1).to_numpy(), 1.0)
    assert np.allclose(calibrated_z_scores.mean(axis=1).to_numpy(), 0.0, atol=1e-10)


def test_linear_gb_mechanism_fits_and_ranks_faults() -> None:
    fault = Fault("traffic", "shift", 3.0, 300)
    normal, faulty, _ = make_scenario(84, fault=fault)
    engine = CausalRCA(ServiceSCM(), mechanism="linear_gb").fit(normal)

    assert engine.rank_local(faulty, fault.start).iloc[0]["node"] == "traffic"
    ranking = engine.rank_counterfactual(faulty, fault.start)
    assert ranking["node"].tolist()[0] in NODES
    assert np.isfinite(ranking["score"]).all()


def test_engine_rejects_unknown_ablation_options() -> None:
    for kwargs in (
        {"normalization": "unknown"},
        {"mechanism": "unknown"},
        {"calibration": "unknown"},
    ):
        try:
            CausalRCA(ServiceSCM(), **kwargs)
        except ValueError as error:
            assert "must be" in str(error)
        else:
            raise AssertionError(f"Invalid options should be rejected: {kwargs}")


def test_engine_interpolates_missing_values_and_reports_the_count() -> None:
    normal = ServiceSCM().sample(1200, np.random.default_rng(101))
    normal.loc[100:102, "api"] = np.nan
    engine = CausalRCA(ServiceSCM()).fit(normal)

    assert engine.warning_count == 3
    incident = ServiceSCM().sample(
        600, np.random.default_rng(102), Fault("api", "shift", 4.0, 300)
    )
    incident.loc[310:311, "worker"] = np.nan
    ranking = engine.rank_counterfactual(incident, 300)
    local = engine.rank_local(incident, 300)

    assert ranking.attrs["warning_count"] == 2
    assert local.attrs["warning_count"] == 2
    assert np.isfinite(ranking["score"]).all()
    assert np.isfinite(local["score"]).all()


def test_explain_damage_reports_fractions_and_causal_paths() -> None:
    normal, faulty, fault = make_scenario(
        103,
        n_normal=1200,
        n_fault=600,
        fault=Fault("queue", "shift", 4.0, 300),
    )
    engine = CausalRCA(ServiceSCM()).fit(normal)

    explanation, sentence = engine.explain_damage(faulty, fault.start, "queue")

    assert explanation["node"].tolist() == list(engine.nodes)
    assert explanation["explained_fraction"].between(0.0, 1.0).all()
    worker = explanation.set_index("node").loc["worker"]
    assert any("queue -> worker" in path for path in worker["causal_paths"])
    assert "queue" in sentence
    assert "worker" in sentence


def test_sequential_ranking_removes_multiple_faults_until_healthy() -> None:
    scm = ServiceSCM("double_fault")
    normal = scm.sample(2000, np.random.default_rng(107))
    faults = FaultSet(
        (
            Fault("auth", "shift", 4.0, 300),
            Fault("queue", "shift", 4.0, 380),
        )
    )
    incident = scm.sample(600, np.random.default_rng(108), faults)
    engine = CausalRCA(scm).fit(normal)

    ranking = engine.rank_causes_sequential(incident, 300, max_causes=3)

    assert ranking
    assert len({row["node"] for row in ranking}) == len(ranking)
    assert all(0.0 <= row["remaining_anomaly_fraction"] <= 1.0 for row in ranking)
    assert all(
        earlier["remaining_anomaly_fraction"]
        >= later["remaining_anomaly_fraction"]
        for earlier, later in zip(ranking, ranking[1:])
    )
    assert {"auth", "queue"}.issubset({row["node"] for row in ranking})
    assert ranking[-1]["remaining_anomaly_fraction"] < 0.2


def test_sequential_ranking_reports_mild_faults_and_ignores_healthy_windows() -> None:
    scm = ServiceSCM()
    engine = CausalRCA(scm).fit(scm.sample(2000, np.random.default_rng(7)))
    # A mean score of about 12 is below the 99th percentile of single healthy rows.
    mild = scm.sample(600, np.random.default_rng(111), Fault("traffic", "shift", 2.0, 300))
    healthy = scm.sample(600, np.random.default_rng(112))

    assert [row["node"] for row in engine.rank_causes_sequential(mild, 300)] == [
        "traffic"
    ]
    assert engine.rank_causes_sequential(healthy, 300) == []


def test_explain_damage_limits_paths_in_dense_graphs() -> None:
    nodes = [f"m{index}" for index in range(24)]
    graph = nx.DiGraph(
        (parent, child)
        for index, parent in enumerate(nodes)
        for child in nodes[index + 1 :]
    )
    data = pd.DataFrame(
        np.random.default_rng(5).normal(size=(60, len(nodes))), columns=nodes
    )

    explanation, _ = CausalRCA(graph).fit(data).explain_damage(data, 30, "m0")

    assert explanation["causal_paths"].map(len).max() == 10
    assert explanation.attrs["paths_truncated"] is True


def test_confidence_reports_margin_and_ambiguity() -> None:
    engine = CausalRCA(ServiceSCM()).fit(
        ServiceSCM().sample(800, np.random.default_rng(109))
    )
    confident = engine.confidence(
        pd.DataFrame({"node": ["api", "auth"], "score": [5.0, 1.0]})
    )
    ambiguous = engine.confidence(
        pd.DataFrame({"node": ["api", "auth"], "score": [1.0, 0.98]})
    )

    assert confident["confidence"] > ambiguous["confidence"]
    assert confident["high_confidence"] is True
    assert confident["ambiguous"] is False
    assert ambiguous["ambiguous"] is True
    assert ambiguous["ambiguous_between"] == "api and auth"


def test_benchmark_returns_expected_columns_and_writes_files(tmp_path: Path) -> None:
    results = run_benchmark(
        n_scenarios=1,
        output_dir=tmp_path,
        detection_scenarios=1,
        development_scenarios=1,
        include_development=True,
    )
    assert results["summary"].columns.tolist() == [
        "method",
        "top1_accuracy",
        "top3_accuracy",
        "mean_reciprocal_rank",
    ]
    assert {"fault_kind", "method", "top1_accuracy"}.issubset(
        results["by_kind"].columns
    )
    assert {"fault_node", "method", "top1_accuracy"}.issubset(
        results["by_node"].columns
    )
    assert {"magnitude", "method", "top1_accuracy"}.issubset(
        results["by_magnitude"].columns
    )
    assert {"graph", "edge_precision", "edge_recall", "top1_accuracy"}.issubset(
        results["robustness"].columns
    )
    assert set(results["robustness"]["family"]) == {
        "standard",
        "subtle_amplified",
    }
    assert set(results["robustness"]["scenarios"]) == {1}
    assert set(results["robustness"]["graph"]) == {
        "learned_graph",
        "perturbed_10pct",
        "perturbed_20pct",
        "perturbed_30pct",
    }
    assert len(results["by_family"]["family"].unique()) == 9
    assert {
        "both_causes_in_top2",
        "at_least_one_cause_in_top1",
    }.issubset(results["by_family"].columns)
    assert (tmp_path / "benchmark_summary.csv").exists()
    assert (tmp_path / "benchmark_by_family.csv").exists()
    assert (tmp_path / "failure_pairs.csv").exists()
    assert (tmp_path / "ablation.csv").exists()
    assert (tmp_path / "ablation_calibration.csv").exists()
    assert (tmp_path / "detection_start_ablation.csv").exists()
    assert (tmp_path / "detection_start_diagnostics.csv").exists()
    assert (tmp_path / "benchmark_by_magnitude.csv").exists()
    assert (tmp_path / "robustness.csv").exists()
    assert (tmp_path / "ablation_hardening_development.csv").exists()
    assert (tmp_path / "confidence_thresholds_development.csv").exists()
    assert (tmp_path / "confidence_reliability.csv").exists()
    assert (tmp_path / "detection_thresholds_development.csv").exists()
    assert (tmp_path / "detection_by_family.csv").exists()
    assert (tmp_path / "detection_variance_development.csv").exists()
    assert (tmp_path / "detection_variance_by_kind.csv").exists()
    assert len(results["detection_by_family"]["family"].unique()) == 9
    assert (tmp_path / "detection.csv").exists()
    assert (tmp_path / "detection_by_magnitude.csv").exists()
    assert (tmp_path / "detection_by_kind.csv").exists()
    assert {
        "category",
        "detection_rate",
        "missed",
        "early_alarms",
    }.issubset(pd.read_csv(tmp_path / "detection_by_magnitude.csv").columns)
    assert {
        "category",
        "detection_rate",
        "missed",
        "early_alarms",
    }.issubset(pd.read_csv(tmp_path / "detection_by_kind.csv").columns)
    assert {
        "detection_rate",
        "false_alarm_rate",
        "root_cause_top1",
        "missed",
        "early_alarms",
    }.issubset(results["detection"].columns)
    assert {
        "family",
        "normalization",
        "mechanism",
        "top1_accuracy",
    }.issubset(results["ablation"].columns)
    assert {
        "estimator",
        "family",
        "start_time_mae_timely",
    }.issubset(results["detection_start_ablation"].columns)
    assert not list(tmp_path.glob("*.html"))


def test_missing_development_results_are_computed_and_existing_ones_kept(
    tmp_path: Path,
) -> None:
    kept = tmp_path / "ablation.csv"
    kept.write_text("marker\n1\n", encoding="utf-8")

    run_benchmark(
        n_scenarios=1,
        output_dir=tmp_path,
        detection_scenarios=1,
        development_scenarios=1,
    )

    assert kept.read_text(encoding="utf-8") == "marker\n1\n"
    assert (tmp_path / "ablation_calibration.csv").exists()
    assert (tmp_path / "confidence_thresholds_development.csv").exists()
    assert (tmp_path / "detection_variance_by_kind.csv").exists()


def test_detection_only_run_leaves_the_app_files_alone(tmp_path: Path) -> None:
    run_detection_benchmark(scenario_count=1, output_dir=tmp_path)

    assert (tmp_path / "detection_only.csv").exists()
    assert not (tmp_path / "detection.csv").exists()
    assert not list(tmp_path.glob("detection_by_*.csv"))
