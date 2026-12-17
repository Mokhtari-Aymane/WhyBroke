"""Plain-text report generation for user-supplied incident analyses."""

from __future__ import annotations

from typing import Any, Mapping

import pandas as pd


def build_incident_report(
    *,
    detection: Mapping[str, Any],
    ranking: pd.DataFrame,
    confidence: Mapping[str, Any],
    damage: pd.DataFrame,
    healthy_rows: int,
    incident_rows: int,
    incident_end: Any,
    graph_source: str,
    warnings: list[str],
) -> str:
    """Render an analysis result and its assumptions as downloadable Markdown."""
    if detection["has_incident"]:
        verdict = (
            f"Incident detected. Estimated window: {detection['incident_start']} to "
            f"{incident_end}; alarm confirmation: {detection['alarm_time']}."
        )
    else:
        verdict = (
            "No incident alarm was confirmed. The cause ranking is provisional "
            "for the full uploaded window."
        )
    ambiguity = (
        f"Ambiguous between {confidence['ambiguous_between']}."
        if confidence["ambiguous"]
        else "No ambiguity flag was raised."
    )
    causes = "\n".join(
        f"- {row.node}: score {row.score:.4f}"
        for row in ranking.itertuples(index=False)
    )
    damage_rows = "\n".join(
        f"| {row.node} | {row.explained_fraction:.3f} | "
        f"{row.observed_anomaly:.3f} | {row.remaining_anomaly:.3f} | "
        f"{'; '.join(row.causal_paths) if isinstance(row.causal_paths, list) else ''} |"
        for row in damage.itertuples(index=False)
    )
    warning_text = (
        "\n".join(f"- {warning}" for warning in warnings)
        if warnings
        else "- None."
    )
    return (
        "# WhyBroke incident report\n\n"
        f"**Verdict:** {verdict}\n\n"
        f"**Input sizes:** {healthy_rows} healthy rows; {incident_rows} incident rows.\n\n"
        f"**Graph source:** {graph_source}.\n\n"
        f"**Top candidate:** {ranking.iloc[0]['node']}.\n\n"
        f"**Confidence margin:** {confidence['confidence']:.3f} "
        f"({confidence['confidence_bin']}; not a probability). {ambiguity}\n\n"
        "## Ranked causes\n\n"
        f"{causes}\n\n"
        "## Damage explained\n\n"
        "| Metric | Explained fraction | Observed anomaly | Remaining anomaly | Paths |\n"
        "|---|---:|---:|---:|---|\n"
        f"{damage_rows}\n\n"
        "## Validation notes\n\n"
        f"{warning_text}\n\n"
        "## Assumptions and limitations\n\n"
        "- The healthy history represents normal operation and the graph is useful.\n"
        "- The fitted mechanisms are stable over the incident window.\n"
        "- Detection thresholds are empirical estimates from the uploaded baseline.\n"
        "- A ranking is a model-based hypothesis, not proof of cause or a fix.\n"
        "- Synthetic and user-supplied results do not establish production accuracy "
        "or false-alarm rates; hidden confounders may invalidate the graph.\n"
    )
