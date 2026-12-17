import networkx as nx
import numpy as np
import pandas as pd
import pytest

from src.simulator import (
    EDGES,
    Fault,
    FaultSet,
    NODES,
    ROOT_NODES,
    SCENARIO_FAMILIES,
    ServiceSCM,
    make_scenario,
)


def test_service_graph_is_a_deterministic_dag() -> None:
    scm = ServiceSCM()
    assert nx.is_directed_acyclic_graph(scm.graph)
    first = scm.sample(25, np.random.default_rng(42))
    second = scm.sample(25, np.random.default_rng(42))
    assert first.equals(second)


def test_fault_changes_only_its_node_and_descendants() -> None:
    scm = ServiceSCM()
    baseline = scm.sample(40, np.random.default_rng(5))
    faulty = scm.sample(
        40, np.random.default_rng(5), Fault("api", "shift", 3.0, start=10)
    )
    affected = { "api", *scm.descendants("api") }
    unaffected = set(scm.nodes) - affected

    for node in unaffected:
        assert np.array_equal(baseline[node], faulty[node])
    assert np.array_equal(baseline.loc[:9, "api"], faulty.loc[:9, "api"])
    assert not np.array_equal(baseline.loc[10:, "api"], faulty.loc[10:, "api"])
    assert any(
        not np.array_equal(baseline.loc[10:, node], faulty.loc[10:, node])
        for node in scm.descendants("api")
    )


def test_variance_fault_begins_at_its_start_time() -> None:
    scm = ServiceSCM()
    baseline = scm.sample(400, np.random.default_rng(42))
    faulty = scm.sample(
        400, np.random.default_rng(42), Fault("api", "variance", 5.0, start=200)
    )

    for node in scm.nodes:
        assert np.array_equal(baseline.loc[:199, node], faulty.loc[:199, node])
    assert not np.array_equal(baseline.loc[200:, "api"], faulty.loc[200:, "api"])


def test_standard_family_preserves_default_scenario_behavior() -> None:
    default = make_scenario(71, n_normal=80, n_fault=40)
    explicit = make_scenario(71, n_normal=80, n_fault=40, family="standard")
    for default_frame, explicit_frame in zip(default[:2], explicit[:2]):
        assert default_frame.equals(explicit_frame)
    assert default[2] == explicit[2]
    assert ServiceSCM().sample(20, np.random.default_rng(72)).equals(
        ServiceSCM(family="standard").sample(20, np.random.default_rng(72))
    )


def test_subtle_family_uses_smaller_fault_magnitudes() -> None:
    for seed in range(50):
        _, _, fault = make_scenario(
            seed, n_normal=8, n_fault=8, family="subtle"
        )
        if fault.kind == "shift":
            assert 0.8 <= abs(fault.magnitude) <= 1.6
        else:
            assert 1.5 <= fault.magnitude <= 2.5


def test_amplified_family_changes_nonroot_mechanisms_and_noise() -> None:
    scm = ServiceSCM("amplified")
    for parent, child, weight, _ in EDGES:
        expected = weight * 1.8 if parent not in ROOT_NODES else weight
        assert scm.graph.edges[parent, child]["weight"] == expected
    assert scm.noise_std["traffic"] == 1.0
    assert all(scm.noise_std[node] == 0.15 for node in NODES if node != "traffic")


def test_unknown_scenario_family_is_rejected() -> None:
    try:
        ServiceSCM("unknown")
    except ValueError as error:
        assert "Unknown scenario family" in str(error)
    else:
        raise AssertionError("Unknown scenario family should be rejected.")


def test_new_scenario_families_are_selectable_and_deterministic() -> None:
    new_families = (
        "autocorrelated",
        "latent_confounder",
        "mechanism_shift",
        "double_fault",
        "dropouts",
    )
    assert all(family in SCENARIO_FAMILIES for family in new_families)
    for family in new_families:
        first = make_scenario(5100, n_normal=200, n_fault=400, family=family)
        second = make_scenario(5100, n_normal=200, n_fault=400, family=family)
        for first_frame, second_frame in zip(first[:2], second[:2]):
            pd.testing.assert_frame_equal(first_frame, second_frame)
        assert first[2] == second[2]


def test_autocorrelated_noise_has_requested_lag_and_marginal_scale() -> None:
    frame = ServiceSCM("autocorrelated").sample(
        8000, np.random.default_rng(59)
    )
    traffic = frame["traffic"].to_numpy()
    assert np.corrcoef(traffic[:-1], traffic[1:])[0, 1] == pytest.approx(
        0.7, abs=0.04
    )
    assert traffic.std() == pytest.approx(1.0, abs=0.06)


def test_latent_confounder_correlates_nonadjacent_observed_residuals() -> None:
    scm = ServiceSCM("latent_confounder")
    frame = scm.sample(6000, np.random.default_rng(61))
    assert not scm.graph.has_edge("auth", "worker")
    assert not scm.graph.has_edge("worker", "auth")
    auth_residual = frame["auth"] - 0.8 * frame["gateway"]
    worker_residual = frame["worker"] - 0.8 * np.maximum(frame["queue"], 0.0)
    assert auth_residual.corr(worker_residual) > 0.65
    assert "U" not in frame.columns


def test_mechanism_shift_changes_the_faulty_edge_at_its_start() -> None:
    scm = ServiceSCM("mechanism_shift")
    baseline = scm.sample(80, np.random.default_rng(67))
    faulty = scm.sample(
        80,
        np.random.default_rng(67),
        Fault("api", "mechanism_shift", 0.1, 30, parent="gateway"),
    )
    assert np.array_equal(baseline.loc[:29, "api"], faulty.loc[:29, "api"])
    assert not np.array_equal(baseline.loc[30:, "api"], faulty.loc[30:, "api"])
    assert Fault("api", "mechanism_shift", 0.1, 30, "gateway").to_dict() == {
        "node": "api",
        "kind": "mechanism_shift",
        "magnitude": 0.1,
        "start": 30,
        "parent": "gateway",
    }


def test_double_fault_returns_two_node_ground_truth_and_applies_both() -> None:
    _, _, ground_truth = make_scenario(
        71, n_normal=200, n_fault=600, fault_start=100, family="double_fault"
    )
    assert isinstance(ground_truth, FaultSet)
    assert len(ground_truth.nodes) == 2
    first, second = ground_truth.faults
    assert first.node != second.node
    assert 50 <= second.start - first.start <= 150
    assert len(ground_truth.to_dict()["faults"]) == 2

    scm = ServiceSCM("double_fault")
    explicit = FaultSet(
        (
            Fault("auth", "shift", 2.0, 20),
            Fault("queue", "shift", -2.0, 80),
        )
    )
    baseline = scm.sample(120, np.random.default_rng(79))
    faulty = scm.sample(120, np.random.default_rng(79), explicit)
    assert np.array_equal(baseline.loc[:19, "auth"], faulty.loc[:19, "auth"])
    assert not np.array_equal(baseline.loc[20:, "auth"], faulty.loc[20:, "auth"])
    assert np.array_equal(baseline.loc[:79, "queue"], faulty.loc[:79, "queue"])
    assert not np.array_equal(baseline.loc[80:, "queue"], faulty.loc[80:, "queue"])


def test_dropouts_add_missing_values_and_measurement_noise() -> None:
    frame = ServiceSCM("dropouts").sample(10000, np.random.default_rng(73))
    metrics = frame.loc[:, NODES].to_numpy()
    missing_fraction = float(np.isnan(metrics).mean())
    assert missing_fraction == pytest.approx(0.05, abs=0.005)
    assert frame["traffic"].dropna().std() == pytest.approx(
        np.sqrt(1.0**2 + 0.1**2), abs=0.04
    )
