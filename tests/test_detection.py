import pandas as pd

from src.detection import IncidentDetector, short_baseline_warning
from src.engine import CausalRCA
from src.simulator import Fault, ServiceSCM, make_scenario


def _fitted_detector() -> IncidentDetector:
    normal, _, _ = make_scenario(7, fault=Fault("api", "shift", 3.0, 300))
    engine = CausalRCA(ServiceSCM()).fit(normal)
    return IncidentDetector(engine).fit(normal, target_false_alarm=0.001)


def test_healthy_window_does_not_alarm_at_calibrated_rate() -> None:
    detector = _fitted_detector()
    healthy, _, _ = make_scenario(8)

    result = detector.detect(healthy)

    assert result["has_incident"] is False
    assert result["incident_start"] is None


def test_strong_fault_is_detected_with_a_localized_start() -> None:
    detector = _fitted_detector()
    fault = Fault("api", "shift", 4.0, 300)
    _, incident, _ = make_scenario(12, fault=fault)

    result = detector.detect(incident)

    assert result["has_incident"] is True
    assert abs(result["incident_start"] - fault.start) <= 10
    assert result["alarm_time"] - fault.start <= 10
    assert "api" in result["affected_nodes"]


def test_change_point_estimators_keep_the_same_alarm_and_return_a_start() -> None:
    detector = _fitted_detector()
    fault = Fault("api", "shift", 4.0, 300)
    _, incident, _ = make_scenario(12, fault=fault)

    current = detector.detect(incident, start_estimator="current")
    argmax = detector.detect(incident, start_estimator="cusum_argmax")

    assert current["has_incident"] is True
    assert argmax["has_incident"] is True
    assert current["alarm_time"] == argmax["alarm_time"]
    assert 0 <= argmax["incident_start"] <= argmax["alarm_time"]


def test_unknown_change_point_estimator_is_rejected() -> None:
    detector = _fitted_detector()
    healthy, _, _ = make_scenario(8)

    try:
        detector.detect(healthy, start_estimator="unknown")
    except ValueError as error:
        assert "start_estimator" in str(error)
    else:
        raise AssertionError("Unknown estimator should be rejected.")


def test_snapshot_returns_standardized_scores_and_local_ranking() -> None:
    detector = _fitted_detector()
    row = {node: 0.0 for node in detector.engine.nodes}

    result = detector.snapshot_scores(row)

    assert result["z_scores"].columns.tolist() == ["node", "z"]
    assert result["ranking"].columns.tolist() == ["node", "score"]
    assert len(result["z_scores"]) == len(detector.engine.nodes)
    assert "less evidence" in result["confidence_note"]


def test_diagnose_skips_ranking_when_no_incident_is_detected() -> None:
    detector = _fitted_detector()
    healthy, _, _ = make_scenario(8)

    result = detector.diagnose(healthy)

    assert result["has_incident"] is False
    assert result["ranking"] is None
    assert "No incident" in result["explanation"]


def test_detector_interpolates_missing_values_and_reports_the_count() -> None:
    normal, _, _ = make_scenario(121, n_normal=1200)
    normal.loc[100:101, "auth"] = float("nan")
    detector = IncidentDetector(CausalRCA(ServiceSCM())).fit(normal)
    healthy, _, _ = make_scenario(122)
    healthy.loc[200:202, "worker"] = float("nan")

    result = detector.detect(healthy)

    assert detector.fit_warning_count == 2
    assert result["warning_count"] == 3


def test_snapshot_interpolates_unavailable_metrics_from_healthy_baseline() -> None:
    detector = _fitted_detector()
    row = {node: 0.0 for node in detector.engine.nodes}
    row["api"] = float("nan")

    result = detector.snapshot_scores(row)

    assert result["warning_count"] == 1


def test_mild_shift_marks_the_cause_as_affected() -> None:
    detector = _fitted_detector()
    # The mean squared residual is about 5, below the single-row 99% limit near 6.6.
    _, incident, _ = make_scenario(12, fault=Fault("traffic", "shift", 2.0, 300))
    detector.detect(incident)
    detector.score_threshold = 0.0
    detector.cusum_threshold = 0.0

    result = detector.detect(incident.iloc[300:].reset_index(drop=True))

    assert result["node_mean_z2"]["traffic"] < detector.node_thresholds["traffic"]
    assert "traffic" in result["affected_nodes"]


def test_short_baselines_are_flagged() -> None:
    assert "only 20 rows" in short_baseline_warning(20)
    assert short_baseline_warning(200) is None


def test_confidence_note_says_when_the_target_cannot_be_resolved() -> None:
    detector = _fitted_detector()
    assert "cannot resolve rates below 1 in 500" in detector._confidence_note()
    normal, _, _ = make_scenario(7)
    detector.fit(normal, target_false_alarm=0.002)
    assert "cannot resolve" not in detector._confidence_note()
