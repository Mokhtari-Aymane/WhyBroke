import pandas as pd

from src.reporting import build_incident_report


def test_incident_report_includes_verdict_causes_damage_and_limits() -> None:
    report = build_incident_report(
        detection={
            "has_incident": True,
            "incident_start": 42,
            "alarm_time": 50,
        },
        ranking=pd.DataFrame(
            {"node": ["api", "gateway"], "score": [2.4, 0.8]}
        ),
        confidence={
            "confidence": 0.62,
            "confidence_bin": "medium",
            "ambiguous": True,
            "ambiguous_between": "api and gateway",
        },
        damage=pd.DataFrame(
            {
                "node": ["api", "db"],
                "explained_fraction": [0.8, 0.5],
                "observed_anomaly": [2.0, 1.0],
                "remaining_anomaly": [0.4, 0.5],
                "causal_paths": [["api"], ["api -> db"]],
            }
        ),
        healthy_rows=200,
        incident_rows=100,
        incident_end=141,
        graph_source="Edge-list CSV",
        warnings=["Generated row numbers as time."],
    )

    assert "Incident detected" in report
    assert "Estimated window: 42 to 141" in report
    assert "api and gateway" in report
    assert "| db | 0.500 | 1.000 | 0.500 | api -> db |" in report
    assert "Generated row numbers as time" in report
    assert "hidden confounders may invalidate the graph" in report
