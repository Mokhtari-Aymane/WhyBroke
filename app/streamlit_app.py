"""Interactive WhyBroke incident investigation dashboard."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Literal, Mapping

import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.theme import (
    BLAME_SCALE,
    BODY_FONT,
    INK,
    MONO_FONT,
    MUTED,
    RULE,
    SIGNAL,
    SIGNAL_TEXT,
    SLATE,
    build_css,
)
from src.baselines import rank_loudest
from src.detection import IncidentDetector
from src.discovery import learn_graph
from src.engine import CausalRCA
from src.io_utils import load_metrics_csv, validate_metrics_frame
from src.reporting import build_incident_report
from src.simulator import Fault, NODES, ServiceSCM, make_scenario, random_fault

st.set_page_config(page_title="WhyBroke | Causal RCA", page_icon="W", layout="wide")
st.markdown(
    build_css(),
    unsafe_allow_html=True,
)


def _page_guide(instructions: str) -> None:
    with st.expander("How to read this page"):
        st.write(instructions)


def _page_header(title: str, summary: str) -> None:
    st.title(title)
    st.caption(summary)


@st.cache_resource
def _healthy_model() -> tuple[pd.DataFrame, CausalRCA]:
    return _family_model("standard")


@st.cache_resource
def _family_model(family: str) -> tuple[pd.DataFrame, CausalRCA]:
    scm = ServiceSCM(family)
    healthy = scm.sample(2000, np.random.default_rng(7))
    return healthy, CausalRCA(scm).fit(healthy)


@st.cache_resource
def _detection_model(
    baseline: pd.DataFrame, target_false_alarm: float, family: str = "standard"
) -> tuple[CausalRCA, IncidentDetector]:
    engine = CausalRCA(ServiceSCM(family)).fit(baseline)
    detector = IncidentDetector(engine).fit(baseline, target_false_alarm)
    return engine, detector


@st.cache_resource
def _uploaded_model(
    healthy: pd.DataFrame,
    nodes: tuple[str, ...],
    edges: tuple[tuple[str, str], ...],
) -> tuple[CausalRCA, IncidentDetector]:
    graph = nx.DiGraph()
    graph.add_nodes_from(nodes)
    graph.add_edges_from(edges)
    engine = CausalRCA(graph).fit(healthy)
    detector = IncidentDetector(engine).fit(healthy, target_false_alarm=0.001)
    return engine, detector


@st.cache_data
def _default_healthy_data() -> pd.DataFrame:
    healthy, _, _ = make_scenario(7, fault=Fault("api", "shift", 3.0, 300))
    return healthy


@st.cache_data
def _snapshot_defaults() -> dict[str, float]:
    healthy = _default_healthy_data()
    return {node: float(healthy[node].mean()) for node in NODES}


@st.cache_data
def _download_templates() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    scm = ServiceSCM()
    healthy = scm.sample(20, np.random.default_rng(77))
    incident = scm.sample(20, np.random.default_rng(78))
    edges = pd.DataFrame(list(scm.graph.edges), columns=["parent", "child"])
    order = pd.DataFrame(
        {"position": range(1, len(scm.order) + 1), "node": scm.order}
    )
    return healthy, incident, edges, order


@st.cache_data
def _scenario(
    seed: int,
    node: str,
    kind: Literal["shift", "variance"],
    magnitude: float,
    start: int,
    random_mode: bool,
    family: str = "standard",
) -> tuple[pd.DataFrame, pd.DataFrame, Fault]:
    if random_mode:
        fault = random_fault(np.random.default_rng(seed), start, family=family)
    else:
        fault = Fault(node, kind, magnitude, start)
    return make_scenario(seed, fault=fault, family=family)


@st.cache_data
def _gallery_scenario(
    seed: int, family: str
) -> tuple[pd.DataFrame, pd.DataFrame, Fault]:
    normal, faulty, fault = make_scenario(seed, fault_start=300, family=family)
    if not isinstance(fault, Fault):
        raise TypeError("Gallery cases must contain a single fault.")
    return normal, faulty, fault


@st.cache_data
def _gallery_data() -> tuple[pd.DataFrame, str | None]:
    path = ROOT / "results" / "gallery.csv"
    if not path.exists():
        return pd.DataFrame(), None
    try:
        cases = pd.read_csv(path)
        required = {
            "case_id",
            "category",
            "family",
            "seed",
            "fault_node",
            "fault_kind",
            "fault_magnitude",
            "fault_start",
        }
        missing = required.difference(cases.columns)
        if missing:
            raise ValueError(f"Gallery file is missing columns: {sorted(missing)}")
        return cases, None
    except (OSError, ValueError, pd.errors.ParserError) as error:
        return pd.DataFrame(), f"Could not load held-out case gallery: {error}"


@st.cache_data
def _confidence_calibration() -> tuple[tuple[float, float] | None, str | None]:
    path = ROOT / "results" / "confidence_thresholds_development.csv"
    if not path.exists():
        return None, "Development confidence thresholds are not present."
    try:
        thresholds = pd.read_csv(path)
        if thresholds.empty or not {
            "ambiguity_threshold",
            "high_threshold",
        }.issubset(thresholds.columns):
            raise ValueError("The confidence-threshold file has an invalid schema.")
        ambiguity = float(thresholds.iloc[0]["ambiguity_threshold"])
        high = float(thresholds.iloc[0]["high_threshold"])
        if (
            not np.isfinite([ambiguity, high]).all()
            or ambiguity < 0
            or high < ambiguity
            or high > 1
        ):
            raise ValueError("The confidence-threshold values are invalid.")
        return (ambiguity, high), None
    except (OSError, ValueError, KeyError, pd.errors.ParserError) as error:
        return None, f"Could not load development confidence thresholds: {error}"


def _apply_confidence_calibration(engine: CausalRCA) -> str:
    thresholds, warning = _confidence_calibration()
    if thresholds is None:
        engine.confidence_ambiguity_threshold = 0.08
        engine.confidence_high_threshold = 0.4
        return warning or "Using the engine's default confidence thresholds."
    engine.confidence_ambiguity_threshold, engine.confidence_high_threshold = (
        thresholds
    )
    return (
        "Confidence bands use development-calibrated top-two margin cutoffs; "
        "they are not probabilities."
    )


def _method_row_style(row: pd.Series) -> list[str]:
    if str(row["Method"]) == "Calibrated counterfactual":
        return [
            "font-weight: 700; border-top: 2px solid #D6402B; color: #1B1B1A"
        ] * len(row)
    return ["color: #1B1B1A"] * len(row)


def _ranking_style(frame: pd.DataFrame) -> Any:
    score_columns = [
        column
        for column in ("score", "causal_score", "counterfactual_score")
        if column in frame.columns
    ]
    styled = frame.style
    if score_columns:
        styled = styled.bar(subset=score_columns, color=SIGNAL, vmin=0)
    if not frame.empty:
        leading_index = frame.index[0]

        def highlight_leader(row: pd.Series) -> list[str]:
            style = (
                "background-color: #F3D8D1; font-weight: 700; "
                "border-top: 1px solid #D6402B"
                if row.name == leading_index
                else ""
            )
            return [style] * len(row)

        styled = styled.apply(highlight_leader, axis=1)
    return styled


def _metric_plot(
    frame: pd.DataFrame,
    start: int | None,
    title: str,
    line_color: str = SLATE,
) -> go.Figure:
    return _timeline_figure(
        frame, NODES, title, incident_start=start, series_color=line_color
    )


def _timeline_figure(
    frame: pd.DataFrame,
    nodes: tuple[str, ...] | list[str],
    title: str,
    incident_start: int | None = None,
    alarm_time: int | None = None,
    truth_start: int | None = None,
    comparison: pd.DataFrame | None = None,
    comparison_label: str = "counterfactual",
    series_color: str = SLATE,
) -> go.Figure:
    if not nodes:
        figure = go.Figure()
        figure.update_layout(title=title, height=230)
        figure.add_annotation(
            text="Select one or more metrics to compare.",
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            showarrow=False,
            font=dict(family=BODY_FONT, size=14, color=MUTED),
        )
        return figure
    figure = make_subplots(
        rows=len(nodes),
        cols=1,
        shared_xaxes=True,
        vertical_spacing=min(0.018, 0.12 / max(len(nodes), 1)),
    )
    for row, node in enumerate(nodes, start=1):
        figure.add_trace(
            go.Scatter(
                x=frame["t"],
                y=frame[node],
                mode="lines",
                name=f"{node} observed",
                line=dict(color=series_color, width=1.35),
                hovertemplate=f"{node} · observed<br>t=%{{x}}<br>value=%{{y:.3f}}<extra></extra>",
            ),
            row=row,
            col=1,
        )
        if comparison is not None:
            figure.add_trace(
                go.Scatter(
                    x=comparison["t"],
                    y=comparison[node],
                    mode="lines",
                    name=f"{node} {comparison_label}",
                    line=dict(color=series_color, width=1.35, dash="dash"),
                    hovertemplate=f"{node} · {comparison_label}<br>t=%{{x}}<br>value=%{{y:.3f}}<extra></extra>",
                ),
                row=row,
                col=1,
            )
        figure.update_yaxes(
            showticklabels=False,
            showgrid=True,
            gridcolor=RULE,
            zeroline=False,
            row=row,
            col=1,
        )
        figure.add_annotation(
            x=-0.025,
            y=1 - (row - 0.5) / len(nodes),
            xref="paper",
            yref="paper",
            text=f"<b>{node}</b>",
            showarrow=False,
            xanchor="right",
            font=dict(family=MONO_FONT, size=12, color=INK),
        )
    if incident_start is not None:
        figure.add_vrect(
            x0=incident_start,
            x1=frame["t"].iloc[-1],
            fillcolor=SIGNAL,
            opacity=0.08,
            line_width=0,
            row="all",
            col=1,
        )
        figure.add_vline(
            x=incident_start,
            line_dash="dash",
            line_color=SIGNAL,
            line_width=1.5,
            row="all",
            col=1,
        )
        figure.add_annotation(
            x=incident_start,
            y=1.035,
            xref="x",
            yref="paper",
            text="Estimated start",
            showarrow=False,
            xanchor="left",
            font=dict(family=MONO_FONT, size=11, color=SIGNAL_TEXT),
        )
    if alarm_time is not None:
        figure.add_vline(
            x=alarm_time,
            line_dash="dot",
            line_color=SIGNAL,
            line_width=1.5,
            row="all",
            col=1,
        )
        figure.add_annotation(
            x=alarm_time,
            y=1.08,
            xref="x",
            yref="paper",
            text="Alarm",
            showarrow=False,
            xanchor="left",
            font=dict(family=MONO_FONT, size=11, color=SIGNAL_TEXT),
        )
    if truth_start is not None:
        figure.add_vline(
            x=truth_start,
            line_dash="dashdot",
            line_color=INK,
            line_width=1.4,
            row="all",
            col=1,
        )
        figure.add_annotation(
            x=truth_start,
            y=1.08,
            xref="x",
            yref="paper",
            text="Simulated truth",
            showarrow=False,
            xanchor="left",
            font=dict(family=MONO_FONT, size=11, color=INK),
        )
    figure.update_xaxes(
        showgrid=True,
        gridcolor=RULE,
        linecolor=RULE,
        tickfont=dict(family=MONO_FONT, size=11, color=MUTED),
        row=len(nodes),
        col=1,
    )
    figure.update_layout(
        title=title,
        height=max(340, 54 * len(nodes) + 110),
        hovermode="x",
        showlegend=False,
        margin=dict(l=84, r=28, t=86, b=42),
        annotations=list(figure.layout.annotations)
        + [
            dict(
                x=1,
                y=-0.13,
                xref="paper",
                yref="paper",
                text="Solid: observed  ·  Dashed: counterfactual",
                showarrow=False,
                xanchor="right",
                font=dict(family=BODY_FONT, size=12, color=MUTED),
            )
        ]
        if comparison is not None
        else list(figure.layout.annotations),
    )
    return figure


def _detection_plot(
    frame: pd.DataFrame,
    incident_start: int | None,
    alarm_time: int | None = None,
    truth_start: int | None = None,
) -> go.Figure:
    return _timeline_figure(
        frame,
        NODES,
        "Metric timeline",
        incident_start=incident_start,
        alarm_time=alarm_time,
        truth_start=truth_start,
        series_color=INK,
    )


def _graph_figure(
    graph: nx.DiGraph,
    scores: pd.DataFrame,
    truth: str | None = None,
    highlight_candidate: str | None = None,
    highlighted_paths: list[list[str]] | None = None,
) -> go.Figure:
    positions = {
        "traffic": (0, 2),
        "gateway": (1, 2),
        "auth": (2, 3),
        "api": (2, 1),
        "cache": (3, 2),
        "queue": (3, 0),
        "worker": (4, 0),
        "db": (4, 2),
    }
    if not set(graph.nodes).issubset(positions):
        layers = list(nx.topological_generations(graph))
        positions = {}
        for layer_index, layer in enumerate(layers):
            ordered_nodes = sorted(layer, key=str)
            for node_index, node in enumerate(ordered_nodes):
                y_position = (
                    (len(ordered_nodes) - 1) / 2 - node_index
                    if len(ordered_nodes) > 1
                    else 0
                )
                positions[node] = (float(layer_index), float(y_position))
    score_map = dict(zip(scores["node"], scores["score"]))
    highlighted_edges = {
        (parent, child)
        for path in highlighted_paths or []
        for parent, child in zip(path, path[1:])
    }
    figure = go.Figure()
    for parent, child in graph.edges:
        x0, y0 = positions[parent]
        x1, y1 = positions[child]
        highlighted = (parent, child) in highlighted_edges
        dx = x1 - x0
        dy = y1 - y0
        distance = max(float(np.hypot(dx, dy)), 0.001)
        inset = min(0.18, distance * 0.18)
        figure.add_annotation(
            x=x1 - dx * inset / distance,
            y=y1 - dy * inset / distance,
            ax=x0 + dx * inset / distance,
            ay=y0 + dy * inset / distance,
            xref="x",
            yref="y",
            axref="x",
            ayref="y",
            text="",
            showarrow=True,
            arrowhead=2,
            arrowsize=0.8,
            arrowwidth=2.6 if highlighted else 1.25,
            arrowcolor=INK if highlighted else MUTED,
        )
    nodes = list(graph.nodes)
    colors = [max(float(score_map.get(node, 0.0)), 0.0) for node in nodes]
    maximum_score = max(colors, default=0.0)
    normalized_scores = [
        score / maximum_score if maximum_score > 0 else 0.0 for score in colors
    ]
    outlines = [SIGNAL if node == truth else INK for node in nodes]
    figure.add_trace(
        go.Scatter(
            x=[positions[node][0] for node in nodes],
            y=[positions[node][1] for node in nodes],
            mode="markers",
            text=[str(node) for node in nodes],
            customdata=colors,
            hovertemplate="%{text}<br>Blame score: %{customdata:.3f}<extra></extra>",
            marker=dict(
                size=[23 + 15 * np.sqrt(score) for score in normalized_scores],
                color=normalized_scores,
                colorscale=list(BLAME_SCALE),
                cmin=0,
                cmax=1,
                showscale=True,
                colorbar=dict(
                    title=dict(text="Blame", side="right"),
                    thickness=10,
                    len=0.58,
                    x=1.02,
                    tickfont=dict(family=MONO_FONT, size=12, color=MUTED),
                ),
                line=dict(color=outlines, width=3),
            ),
            showlegend=False,
        )
    )
    label_text = [
        f"{node} · true cause"
        if node == truth
        else f"{node} · lead"
        if node == highlight_candidate
        else str(node)
        for node in nodes
    ]
    label_colors = [
        SIGNAL_TEXT
        if node == truth
        else INK
        if node == highlight_candidate
        else INK
        for node in nodes
    ]
    figure.add_trace(
        go.Scatter(
            x=[positions[node][0] + 0.28 for node in nodes],
            y=[positions[node][1] + 0.22 for node in nodes],
            mode="text",
            text=label_text,
            textposition="middle right",
            textfont=dict(family=MONO_FONT, size=12, color=label_colors),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    max_x = max((position[0] for position in positions.values()), default=1.0)
    min_y = min((position[1] for position in positions.values()), default=0.0)
    max_y = max((position[1] for position in positions.values()), default=1.0)
    figure.update_layout(
        title="Service dependency graph",
        xaxis=dict(visible=False, range=[-0.4, max_x + 1.25]),
        yaxis=dict(visible=False, range=[min_y - 0.65, max_y + 0.55]),
        height=410,
        margin=dict(l=28, r=100, t=54, b=44),
        plot_bgcolor="rgba(0,0,0,0)",
    )
    figure.add_annotation(
        x=0,
        y=-0.07,
        xref="paper",
        yref="paper",
        text=(
            "Marker size and fill: relative blame  ·  thicker ink arrow: causal path"
            + ("  ·  vermilion outline: simulated cause" if truth else "")
        ),
        showarrow=False,
        xanchor="left",
        font=dict(family=BODY_FONT, size=12, color=MUTED),
    )
    return figure


def _damage_figure(frame: pd.DataFrame, title: str) -> go.Figure:
    ordered = frame.sort_values("explained_fraction", ignore_index=True)
    figure = go.Figure(
        go.Bar(
            x=ordered["explained_fraction"],
            y=ordered["node"],
            orientation="h",
            marker_color=SIGNAL,
            text=[f"{value:.2f}" for value in ordered["explained_fraction"]],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}<br>Explained fraction: %{x:.3f}<extra></extra>",
        )
    )
    figure.update_layout(title=title, height=max(280, 36 * len(ordered) + 115))
    figure.update_xaxes(title="Explained fraction", range=[0, 1.12], tickformat=".0%")
    figure.update_yaxes(title=None, tickfont=dict(family=MONO_FONT, size=12, color=INK))
    return figure


def _benchmark_dots(
    frame: pd.DataFrame,
    category: str,
    value: str,
    title: str,
    series: str | None = None,
) -> go.Figure:
    data = frame.copy()
    data[category] = data[category].astype(str)
    category_order = (
        data.groupby(category, sort=False)[value]
        .max()
        .sort_values(ascending=False)
        .index.tolist()
    )
    series_values = (
        data[series].astype(str).drop_duplicates().tolist()
        if series is not None
        else [None]
    )
    offsets = (
        np.linspace(-0.48, 0.48, len(series_values))
        if len(series_values) > 1
        else [0.0]
    )
    figure = go.Figure()
    for series_index, series_value in enumerate(series_values):
        selected = (
            data.loc[data[series].astype(str) == series_value]
            if series is not None
            else data
        )
        xs: list[float] = []
        ys: list[float] = []
        labels: list[str] = []
        hover_labels: list[str] = []
        for category_index, category_value in enumerate(category_order):
            rows = selected.loc[selected[category] == category_value]
            if rows.empty:
                continue
            for row in rows.itertuples(index=False):
                row_values = row._asdict()
                score = float(row_values[value])
                xs.append(score)
                ys.append(category_index + float(offsets[series_index]))
                labels.append(f"{score:.3f}")
                hover_labels.append(
                    f"{series_value}: {category_value}"
                    if series is not None
                    else category_value
                )
        figure.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="markers+text",
                name=str(series_value) if series_value is not None else title,
                marker=dict(
                    color=INK,
                    size=8,
                    symbol=(
                        "circle-open"
                        if series_value
                        in ("loudest", "most_upstream_anomalous", "random")
                        else "circle"
                    ),
                    line=dict(color=INK, width=1.3),
                ),
                text=labels,
                textposition="middle right",
                textfont=dict(family=MONO_FONT, size=11, color=INK),
                customdata=hover_labels,
                cliponaxis=False,
                hovertemplate="%{customdata}<br>Value: %{x:.3f}<extra></extra>",
            )
        )
    figure.update_layout(
        title=title,
        height=max(400, 68 * len(category_order) + 165),
        showlegend=series is not None,
        legend=dict(orientation="h", y=1.02, x=1, xanchor="right"),
        margin=dict(l=36, r=68, t=76, b=40),
    )
    figure.update_xaxes(
        title=value.replace("_", " ").title(),
        range=[0, 1.2],
        tickvals=[0, 0.25, 0.5, 0.75, 1],
        tickformat=".0%",
    )
    figure.update_yaxes(
        title=None,
        tickmode="array",
        tickvals=list(range(len(category_order))),
        ticktext=category_order,
        range=[len(category_order) - 0.5, -0.5],
        tickfont=dict(family=MONO_FONT, size=11, color=INK),
    )
    return figure


def _small_multiple_detection(frame: pd.DataFrame, title: str) -> go.Figure:
    families = sorted(frame["family"].astype(str).unique())
    columns = min(3, max(1, len(families)))
    rows = int(np.ceil(len(families) / columns))
    figure = make_subplots(
        rows=rows,
        cols=columns,
        subplot_titles=[family.replace("_", " ") for family in families],
        shared_xaxes=True,
        vertical_spacing=min(0.16, 0.38 / max(rows, 1)),
        horizontal_spacing=0.09,
    )
    for index, family in enumerate(families):
        row, col = divmod(index, columns)
        row += 1
        col += 1
        data = frame.loc[frame["family"].astype(str) == family].copy()
        data = data.sort_values("category", ignore_index=True)
        categories = data["category"].astype(str).tolist()
        values = data["detection_rate"].astype(float).tolist()
        figure.add_trace(
            go.Scatter(
                x=values,
                y=list(range(len(categories))),
                mode="markers+text",
                marker=dict(color=INK, size=10),
                text=[f"{value:.3f}" for value in values],
                textposition="middle right",
                textfont=dict(family=MONO_FONT, size=11, color=INK),
                customdata=categories,
                cliponaxis=False,
                showlegend=False,
                hovertemplate="%{customdata}<br>Detection rate: %{x:.3f}<extra></extra>",
            ),
            row=row,
            col=col,
        )
        figure.update_yaxes(
            tickmode="array",
            tickvals=list(range(len(categories))),
            ticktext=categories,
            autorange="reversed",
            tickfont=dict(family=MONO_FONT, size=11, color=INK),
            row=row,
            col=col,
        )
    figure.update_xaxes(
        range=[0, 1.18],
        tickvals=[0, 0.5, 1],
        tickformat=".0%",
        showgrid=True,
        gridcolor=RULE,
    )
    figure.update_layout(
        title=title,
        height=max(540, rows * 210 + 115),
        margin=dict(l=70, r=24, t=84, b=38),
        showlegend=False,
    )
    return figure


def _small_multiple_robustness(frame: pd.DataFrame) -> go.Figure:
    families = sorted(frame["family"].astype(str).unique())
    figure = make_subplots(
        rows=1,
        cols=max(1, len(families)),
        subplot_titles=[family.replace("_", " ") for family in families],
        shared_xaxes=True,
        horizontal_spacing=0.12,
    )
    offsets = {"top1_accuracy": -0.12, "top3_accuracy": 0.12}
    for index, family in enumerate(families, start=1):
        data = frame.loc[frame["family"].astype(str) == family].copy()
        data["graph_label"] = data["graph"].astype(str).str.replace("_", " ")
        graphs = data["graph_label"].tolist()
        for metric, symbol, label in (
            ("top1_accuracy", "circle", "Top-1"),
            ("top3_accuracy", "diamond", "Top-3"),
        ):
            values = data[metric].astype(float).tolist()
            figure.add_trace(
                go.Scatter(
                    x=values,
                    y=[row + offsets[metric] for row in range(len(graphs))],
                    mode="markers+text",
                    name=label,
                    marker=dict(
                        color=INK,
                        size=8,
                        symbol=symbol,
                        line=dict(color=INK, width=1),
                    ),
                    text=[f"{value:.3f}" for value in values],
                    textposition="middle right",
                    textfont=dict(family=MONO_FONT, size=11, color=INK),
                    customdata=graphs,
                    cliponaxis=False,
                    showlegend=index == 1,
                    hovertemplate="%{customdata}<br>" + label + ": %{x:.3f}<extra></extra>",
                ),
                row=1,
                col=index,
            )
        figure.update_yaxes(
            tickmode="array",
            tickvals=list(range(len(graphs))),
            ticktext=graphs,
            autorange="reversed",
            tickfont=dict(family=MONO_FONT, size=11, color=INK),
            row=1,
            col=index,
        )
    figure.update_xaxes(
        range=[0, 1.25],
        tickvals=[0, 0.5, 1],
        tickformat=".0%",
        showgrid=True,
        gridcolor=RULE,
    )
    figure.update_layout(
        title="Counterfactual robustness to graph changes",
        height=390,
        showlegend=True,
        legend=dict(orientation="h", y=1.05, x=1, xanchor="right"),
        margin=dict(l=28, r=24, t=94, b=38),
    )
    return figure


@st.cache_data
def _guided_demo_scenario() -> pd.DataFrame:
    fault = Fault("gateway", "shift", 2.511331171081082, 316)
    _, faulty, selected_fault = make_scenario(2016, fault=fault)
    if not isinstance(selected_fault, Fault):
        raise TypeError("The guided demo requires a single-fault scenario.")
    return faulty


def _paths_for_damage(
    explanation: pd.DataFrame, candidate: str, limit: int = 3
) -> list[list[str]]:
    impacted = explanation.loc[
        (explanation["node"] != candidate)
        & (explanation["explained_fraction"] > 0)
    ].sort_values(
        ["observed_anomaly", "explained_fraction"],
        ascending=False,
        ignore_index=True,
    )
    paths: list[list[str]] = []
    for path_list in impacted["causal_paths"]:
        for path in path_list:
            nodes = str(path).split(" -> ")
            if len(nodes) > 1 and nodes not in paths:
                paths.append(nodes)
                if len(paths) == limit:
                    return paths
    return paths


def _show_problem() -> None:
    _page_header(
        "When every dashboard is red, which service started it?",
        "A loud metric is a symptom; test which service best explains propagated damage.",
    )
    _page_guide(
        "Use this story to distinguish an alarming symptom from a plausible cause. "
        "The aggregation table is illustrative, not a measured benchmark."
    )
    st.write(
        "A queue spike, a database slowdown, and an API error can appear together. "
        "Correlation ranks the loudest symptom; WhyBroke uses a learned healthy "
        "mechanism and a dependency graph to test which node's intervention best "
        "explains the incident."
    )
    st.info(
        "This is a causal hypothesis tool for simulated telemetry—not an automated "
        "production diagnosis. Graph assumptions and benchmark limits are shown below."
    )
    st.subheader("A Simpson-style aggregation trap (illustrative)")
    st.caption(
        "Toy example only: pooling unlike traffic regimes can reverse a within-regime "
        "relationship. These values are illustrative, not benchmark measurements."
    )
    paradox = pd.DataFrame(
        [
            {"traffic regime": "Low", "routing": "standard", "errors": 5, "requests": 100},
            {"traffic regime": "Low", "routing": "mitigated", "errors": 0, "requests": 10},
            {"traffic regime": "High", "routing": "standard", "errors": 9, "requests": 10},
            {"traffic regime": "High", "routing": "mitigated", "errors": 80, "requests": 100},
        ]
    )
    paradox["error rate"] = (100 * paradox["errors"] / paradox["requests"]).round(1)
    st.dataframe(paradox, hide_index=True, width="stretch")
    st.write(
        "Within both traffic groups, mitigation has the lower error rate. Pooled "
        "together, it appears much worse because mitigated traffic is mostly high-load. "
        "Structural mechanisms and stratification make the assumptions visible."
    )


def _show_guided_demo() -> None:
    _page_header(
        "Guided demo",
        "Follow one deterministic held-out simulation from healthy telemetry to a causal hypothesis.",
    )
    _page_guide(
        "Use Next and Back to walk through one deterministic held-out case. "
        "The fault label stays hidden until you visit the investigation page and "
        "choose to reveal it."
    )
    st.caption(
        "A short, deterministic walk-through using a held-out simulated case. "
        "The planted cause stays hidden during the story."
    )
    steps = (
        "Healthy dashboard",
        "Incident appears",
        "Automatic detection",
        "Heuristic vs causal analysis",
        "Intervention test",
        "Benchmark and limits",
    )
    if "guided_demo_step" not in st.session_state:
        st.session_state.guided_demo_step = 0
    step = int(st.session_state.guided_demo_step)
    back, progress, forward = st.columns([1, 4, 1])
    with back:
        if st.button("Back", disabled=step == 0, key="guided_back"):
            st.session_state.guided_demo_step = step - 1
            st.rerun()
    with progress:
        st.progress(step / (len(steps) - 1), text=f"Step {step + 1} of {len(steps)}")
    with forward:
        next_label = "Finish" if step == len(steps) - 1 else "Next"
        if st.button(
            next_label,
            disabled=step == len(steps) - 1,
            type="primary",
            key="guided_next",
        ):
            st.session_state.guided_demo_step = step + 1
            st.rerun()

    st.subheader(f"{step + 1}. {steps[step]}")
    normal = _default_healthy_data()
    if step == 0:
        st.write(
            "Start with a healthy service baseline. No incident is present; these "
            "eight metric traces show the usual variation."
        )
        st.plotly_chart(
            _metric_plot(normal.tail(600), None, "Healthy service metrics"),
            width="stretch",
        )
        return

    normal, engine = _healthy_model()
    _apply_confidence_calibration(engine)
    incident = _guided_demo_scenario()
    if step == 1:
        st.write(
            "A fault now affects one service, and connected metrics move with it. "
            "The chart shows observations only; no cause is revealed."
        )
        st.plotly_chart(
            _metric_plot(incident, None, "Incident metrics", line_color=INK),
            width="stretch",
        )
        before = normal.loc[:, NODES].mean()
        after = incident.loc[:, NODES].tail(150).mean()
        deltas = pd.DataFrame(
            [
                {
                    "Metric": node,
                    "Healthy mean": float(before[node]),
                    "Incident mean": float(after[node]),
                    "Change (healthy std)": float(
                        abs(after[node] - before[node]) / engine.healthy_std[node]
                    ),
                    "Status": (
                        "Changed"
                        if abs(after[node] - before[node])
                        / engine.healthy_std[node]
                        >= 0.5
                        else "Near baseline"
                    ),
                }
                for node in NODES
            ]
        )
        st.dataframe(deltas, hide_index=True, width="stretch")
        return

    if step == 2:
        _, detector = _detection_model(normal, 0.001)
        with st.spinner("Checking the incident against healthy-history thresholds..."):
            result = detector.detect(incident)
        if result["has_incident"]:
            st.error(
                f"Incident detected · estimated start {result['incident_start']} · "
                f"alarm confirmed at {result['alarm_time']}"
            )
            st.metric("Severity vs. healthy threshold", f"{result['severity']:.2f}×")
            st.plotly_chart(
                _detection_plot(incident, result["incident_start"]),
                width="stretch",
            )
        else:
            st.warning("No alarm was raised for this demo case.")
        return

    if step == 3:
        _, detector = _detection_model(normal, 0.001)
        with st.spinner("Comparing the candidates against the detected window..."):
            detected = detector.detect(incident)
            analysis_start = (
                int(detected["incident_start"])
                if detected["has_incident"]
                else int(incident["t"].iloc[0])
            )
            loudest = rank_loudest(normal, incident, analysis_start)
            local = engine.rank_local(incident, analysis_start)
            counterfactual = engine.rank_counterfactual(incident, analysis_start)
            candidate = str(counterfactual.iloc[0]["node"])
            confidence = engine.confidence(counterfactual)
            explanation, sentence = engine.explain_damage(
                incident, analysis_start, candidate
            )
        left, right = st.columns(2)
        left.metric("Loudest-metric suggestion", str(loudest.iloc[0]["node"]))
        right.metric("Counterfactual candidate", candidate)
        st.info(
            "The loudest heuristic points to "
            f"**{loudest.iloc[0]['node']}**; counterfactual analysis points to "
            f"**{candidate}**. The calibrated margin is "
            f"{confidence['confidence']:.2f} ({confidence['confidence_bin']} confidence)."
        )
        methods = pd.DataFrame(
            [
                {
                    "Method": "Loudest metric",
                    "Top candidate": str(loudest.iloc[0]["node"]),
                },
                {
                    "Method": "Causal local",
                    "Top candidate": str(local.iloc[0]["node"]),
                },
                {
                    "Method": "Calibrated counterfactual",
                    "Top candidate": candidate,
                },
            ]
        )
        st.subheader("What the methods suggest")
        st.dataframe(methods, hide_index=True, width="stretch")
        st.caption(sentence)
        st.plotly_chart(
            _damage_figure(
                explanation, "Fraction of each metric's anomaly explained"
            ),
            width="stretch",
        )
        st.plotly_chart(
            _graph_figure(
                engine.graph,
                counterfactual,
                highlight_candidate=candidate,
                highlighted_paths=_paths_for_damage(explanation, candidate),
            ),
            width="stretch",
        )
        return

    if step == 4:
        _, detector = _detection_model(normal, 0.001)
        with st.spinner("Replaying the intervention through the service graph..."):
            detected = detector.detect(incident)
            analysis_start = (
                int(detected["incident_start"])
                if detected["has_incident"]
                else int(incident["t"].iloc[0])
            )
            counterfactual = engine.rank_counterfactual(incident, analysis_start)
            candidate = str(counterfactual.iloc[0]["node"])
            trace = engine.counterfactual_trace(incident, analysis_start, candidate)
        figure = _timeline_figure(
            incident,
            NODES,
            f"Counterfactual replay: if {candidate} had behaved normally",
            incident_start=analysis_start if detected["has_incident"] else None,
            comparison=trace,
            comparison_label=f"if {candidate} fixed",
            series_color=INK,
        )
        st.write(
            f"Remove **{candidate}**'s inferred incident noise and replay the graph. "
            "Dashed curves show the model's estimates, not a guaranteed remediation."
        )
        st.plotly_chart(figure, width="stretch")
        return

    benchmark_path = ROOT / "results" / "benchmark_by_family.csv"
    if benchmark_path.exists():
        with st.spinner("Loading the committed benchmark summary..."):
            benchmark = pd.read_csv(benchmark_path)
        selected = benchmark.loc[
            benchmark["method"].isin(
                ["causal_local", "causal_counterfactual", "most_upstream_anomalous"]
            ),
            ["family", "method", "top1_accuracy"],
        ]
        st.dataframe(selected, hide_index=True, width="stretch")
    else:
        st.info(
            "Benchmark summaries are not present in this checkout. Run "
            "`python scripts/run_benchmark.py` to generate them."
        )
    st.warning(
        "These results use simulated incidents and a known or ordered graph. "
        "They are not production accuracy estimates; the simple upstream baseline "
        "and causal methods lead in different families."
    )


def _show_investigation() -> None:
    _page_header(
        "Investigate an incident",
        "Track the alarm, inspect ranked candidates, and test the leading hypothesis against the service graph.",
    )
    _page_guide(
        "Choose a seeded scenario or open a held-out gallery case. Move the time "
        "scrubber to inspect only data seen so far. The alarm estimate—not the "
        "planted start—sets the ranking window; reveal truth only after review."
    )
    cases, gallery_warning = _gallery_data()
    if gallery_warning:
        st.warning(gallery_warning)
    if not cases.empty:
        with st.expander("Held-out case gallery", expanded=False):
            st.caption(
                "The gallery includes wins for both methods and examples where one "
                "or both fail. Truth stays hidden until you reveal it below."
            )
            labels = {
                "a_loudest_fails_causal_succeeds": "A · Loudest fails; causal succeeds",
                "b_loudest_succeeds_causal_fails": "B · Loudest succeeds; causal fails",
                "c_both_fail": "C · Both methods fail",
            }
            card_columns = st.columns(min(3, len(cases)))
            for index, (_, case) in enumerate(cases.iterrows()):
                with card_columns[index % len(card_columns)]:
                    case_id = str(case["case_id"])
                    st.markdown(f"**{labels.get(str(case['category']), case['category'])}**")
                    st.caption(f"{case['family']} · held-out seed {int(case['seed'])}")
                    st.write(
                        f"Loudest: **{case['loudest_top1']}** · Counterfactual: "
                        f"**{case['counterfactual_top1']}**"
                    )
                    if st.button("Open in investigation", key=f"open_{case_id}"):
                        st.session_state.gallery_case_id = case_id
                        st.rerun()
    else:
        st.info(
            "The held-out case gallery is not available. Build it with "
            "`python scripts/build_gallery.py`."
        )

    gallery_case = None
    selected_id = st.session_state.get("gallery_case_id")
    if selected_id is not None and not cases.empty:
        selected = cases.loc[cases["case_id"].astype(str) == str(selected_id)]
        if not selected.empty:
            gallery_case = selected.iloc[0]
        else:
            st.warning("The selected gallery case is not present in the current file.")
            st.session_state.pop("gallery_case_id", None)

    if gallery_case is None:
        with st.sidebar:
            mode = st.selectbox(
                "Scenario",
                ["Preset fault", "Random seeded fault"],
                help="Random seeded faults are reproducible; the seed determines the case.",
            )
            seed = st.number_input(
                "Scenario seed",
                min_value=0,
                value=7,
                step=1,
                help="Reuse a seed to recreate the same simulated incident.",
            )
            start = st.number_input(
                "Incident start",
                min_value=1,
                value=300,
                step=10,
                help="This sets the simulated fault time; analysis uses the detector's estimate.",
            )
            if mode == "Preset fault":
                node = st.selectbox(
                    "Fault node",
                    NODES,
                    index=NODES.index("api"),
                    help="Node whose simulated noise mechanism is changed.",
                )
                kind = st.selectbox(
                    "Fault kind",
                    ["shift", "variance"],
                    help="A shift changes the mean; variance scales the noise spread.",
                )
                if kind == "shift":
                    sign = st.selectbox("Shift direction", ["positive", "negative"])
                    magnitude = st.slider("Shift magnitude", 2.0, 4.0, 3.0, 0.1)
                    magnitude = magnitude if sign == "positive" else -magnitude
                else:
                    magnitude = st.slider("Variance multiplier", 3.0, 6.0, 4.5, 0.1)
            else:
                node, kind, magnitude = "api", "shift", 3.0
        family = "standard"
        normal, faulty, fault = _scenario(
            int(seed),
            node,
            kind,
            float(magnitude),
            int(start),
            mode == "Random seeded fault",
            family=family,
        )
    else:
        family = str(gallery_case["family"])
        seed = int(gallery_case["seed"])
        normal, faulty, fault = _gallery_scenario(seed, family)
        mode = "Held-out gallery case"
        node = fault.node
        kind = fault.kind
        magnitude = fault.magnitude
        start = fault.start
        with st.sidebar:
            st.info(
                f"Loaded held-out case: {labels.get(str(gallery_case['category']), gallery_case['category'])}"
            )
            if st.button("Close gallery case", key="close_gallery_case"):
                st.session_state.pop("gallery_case_id", None)
                st.rerun()

    _, engine = _family_model(family)
    confidence_note = _apply_confidence_calibration(engine)
    through_time = st.slider(
        "Time scrubber",
        min_value=int(faulty["t"].iloc[0]),
        max_value=int(faulty["t"].iloc[-1]),
        value=int(faulty["t"].iloc[-1]),
        step=10,
        key="investigation_scrubber",
        help=(
            "Move forward through the incident. Detection, ranking, and confidence "
            "use only the rows visible up to this time."
        ),
    )
    visible = faulty.loc[faulty["t"] <= through_time].copy()
    _, detector = _detection_model(normal, 0.001, family=family)
    with st.spinner("Updating detection and rankings for the visible window..."):
        detection = detector.detect(visible)
    if detection["has_incident"]:
        analysis_start = int(detection["incident_start"])
        st.error(
            f"Alarm confirmed at {detection['alarm_time']} · estimated change "
            f"starts at {detection['incident_start']}"
        )
    else:
        analysis_start = int(visible["t"].iloc[0])
        st.info("No alarm yet in the visible data; the displayed ranking is provisional.")
    reveal = st.checkbox(
        "Reveal simulated ground truth",
        help="Reveal the planted fault only after reviewing the model's evidence.",
    )
    st.metric("Time shown", int(visible["t"].iloc[-1]))
    st.plotly_chart(
        _detection_plot(
            visible,
            detection["incident_start"] if detection["has_incident"] else None,
            detection["alarm_time"] if detection["has_incident"] else None,
            truth_start=fault.start if reveal else None,
        ),
        width="stretch",
    )
    with st.spinner("Scoring the visible window and explaining the leading candidate..."):
        local = engine.rank_local(visible, analysis_start)
        counterfactual = engine.rank_counterfactual(visible, analysis_start)
        confidence = engine.confidence(counterfactual)
        loud = rank_loudest(normal, visible, analysis_start)
        candidate_name = str(counterfactual.iloc[0]["node"])
        damage, damage_sentence = engine.explain_damage(
            visible, analysis_start, candidate_name
        )
    st.plotly_chart(
        _graph_figure(
            engine.graph,
            counterfactual,
            truth=fault.node if reveal else None,
            highlight_candidate=candidate_name,
            highlighted_paths=_paths_for_damage(damage, candidate_name),
        ),
        width="stretch",
    )
    if reveal:
        st.caption(
            f"Simulated truth: {fault.node} · {fault.kind} · magnitude {fault.magnitude:.2f}."
        )

    st.subheader("Ranked candidates")
    candidate, confidence_column = st.columns(2)
    candidate.metric("Top counterfactual candidate", candidate_name)
    confidence_column.metric(
        f"Confidence · {confidence['confidence_bin']}",
        f"{confidence['confidence']:.2f}",
    )
    confidence_column.progress(
        float(confidence["confidence"]),
        text=(
            f"Margin {confidence['confidence']:.2f} · "
            f"{confidence['confidence_bin']} confidence; not a probability"
        ),
    )
    if confidence["ambiguous"]:
        st.warning(
            "Ambiguous between "
            f"{confidence['ambiguous_between']}; treat the first-ranked node as a "
            "tentative hypothesis."
        )
    st.caption(confidence_note)
    method_comparison = pd.DataFrame(
        [
            {
                "Method": "Loudest heuristic",
                "Top candidate": str(loud.iloc[0]["node"]),
                "Score": float(loud.iloc[0]["score"]),
            },
            {
                "Method": "Causal local",
                "Top candidate": str(local.iloc[0]["node"]),
                "Score": float(local.iloc[0]["score"]),
            },
            {
                "Method": "Calibrated counterfactual",
                "Top candidate": candidate_name,
                "Score": float(counterfactual.iloc[0]["score"]),
            },
        ]
    )
    st.dataframe(
        method_comparison.style.apply(_method_row_style, axis=1),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "The counterfactual row marks the leading hypothesis; score scales differ "
        "across methods."
    )
    st.subheader("Damage explained by the leading candidate")
    st.caption(damage_sentence)
    st.dataframe(
        damage[
            [
                "node",
                "observed_anomaly",
                "remaining_anomaly",
                "explained_fraction",
                "causal_paths",
            ]
        ],
        hide_index=True,
        width="stretch",
    )
    st.plotly_chart(
        _damage_figure(damage, "Observed anomaly explained per metric"),
        width="stretch",
    )
    st.write(engine.explain(counterfactual))

    sequential_context = (
        mode,
        int(seed),
        node,
        kind,
        float(magnitude),
        int(start),
        int(through_time),
        int(analysis_start),
    )
    if st.session_state.get("sequential_context") != sequential_context:
        st.session_state.sequential_context = sequential_context
        st.session_state.sequential_results = None
    with st.expander("Check whether more than one cause is plausible"):
        st.caption(
            "The engine removes one candidate at a time and stops when the remaining "
            "anomaly falls below its healthy-history threshold."
        )
        if st.button("Check for additional causes", key="check_sequential_causes"):
            with st.spinner("Testing sequential counterfactual removals..."):
                st.session_state.sequential_results = (
                    engine.rank_causes_sequential(
                        visible, analysis_start, max_causes=3
                    )
                )
        sequential_results = st.session_state.get("sequential_results")
        if sequential_results is not None:
            if len(sequential_results) > 1:
                st.dataframe(
                    pd.DataFrame(sequential_results),
                    hide_index=True,
                    width="stretch",
                )
            elif sequential_results:
                st.info(
                    "One candidate reduced the remaining anomaly below the "
                    "healthy threshold."
                )
                st.dataframe(
                    pd.DataFrame(sequential_results),
                    hide_index=True,
                    width="stretch",
                )
            else:
                st.info(
                    "The visible window is already below the healthy anomaly threshold."
                )

    st.subheader("Intervention test")
    intervention = st.selectbox(
        "What if this node had behaved normally?",
        NODES,
        index=NODES.index(candidate_name),
        help="Choose a candidate and compare its observed path with a causal replay.",
    )
    trace = engine.counterfactual_trace(visible, analysis_start, intervention)
    compared = st.multiselect(
        "Metrics to compare",
        [node for node in NODES if node != intervention],
        default=[node for node in ("queue", "worker", "db") if node != intervention],
    )
    observed_vs_cf = _timeline_figure(
        visible,
        compared,
        "Observed vs. counterfactual metric traces",
        incident_start=analysis_start if detection["has_incident"] else None,
        comparison=trace,
        comparison_label=f"if {intervention} fixed",
        series_color=INK,
    )
    st.plotly_chart(observed_vs_cf, width="stretch")


def _render_detection_result(frame: pd.DataFrame, result: Mapping[str, Any]) -> None:
    if result["has_incident"]:
        st.error(
            f"Problem detected · estimated start {result['incident_start']} · "
            f"alarm confirmed at {result['alarm_time']}"
        )
        st.metric("Severity relative to healthy threshold", f"{result['severity']:.2f}×")
    else:
        st.success("No incident detected in this window.")
    st.caption(str(result["confidence_note"]))
    st.plotly_chart(
        _detection_plot(frame, result["incident_start"]), width="stretch"
    )

    affected = result["affected_nodes"]
    if affected:
        st.subheader("Affected metrics and change order")
        changes = pd.DataFrame(
            [
                {
                    "Metric": node,
                    "First change time": result["first_change_time"][node],
                    "Mean z² in window": result["node_mean_z2"][node],
                }
                for node in affected
            ]
        )
        st.dataframe(changes, hide_index=True, width="stretch")
    elif result["has_incident"]:
        st.info(
            "The overall score crossed the alarm threshold, but no single metric "
            "exceeded its calibrated 99th-percentile window score."
        )
    else:
        st.caption("No metrics exceeded their calibrated 99th-percentile window scores.")

    ranking = result["ranking"]
    if ranking is not None:
        st.subheader("Causal root-cause ranking")
        st.dataframe(_ranking_style(ranking), hide_index=True, width="stretch")
        st.write(result["explanation"])
    else:
        st.info(str(result["explanation"]))


def _show_detection() -> None:
    _page_header(
        "Detect from your data",
        "Calibrate against healthy history to identify a change and estimate its start.",
    )
    _page_guide(
        "Use an uploaded incident and healthy baseline, enter one snapshot, or run "
        "the reproducible simulation. Detection estimates a start from sustained "
        "residual or spread evidence; it can miss subtle faults."
    )
    _page_guide(
        "Upload an incident with a healthy baseline, enter one snapshot, or run the "
        "hidden-start simulation. A single snapshot can flag a reading but cannot "
        "estimate when an incident began."
    )
    st.caption(
        "Detection is calibrated on healthy history. It assumes a representative, "
        "roughly stable baseline and a correct dependency graph; subtle faults may be missed."
    )
    mode = st.radio(
        "Input mode",
        ["Upload CSV", "Quick snapshot", "Simulate with hidden start time"],
        horizontal=True,
    )
    target_false_alarm = st.slider(
        "Target false-alarm rate",
        min_value=0.0001,
        max_value=0.05,
        value=0.001,
        step=0.0001,
        format="%.4f",
        help="Sets empirical healthy-score quantiles; this is a calibration target, not a guarantee.",
    )

    if mode == "Quick snapshot":
        defaults = _snapshot_defaults()
        with st.form("snapshot_form"):
            st.write("Enter one reading in the simulator's metric units.")
            columns = st.columns(2)
            row: dict[str, float] = {}
            for index, node in enumerate(NODES):
                with columns[index % len(columns)]:
                    row[node] = st.number_input(
                        node,
                        value=defaults[node],
                        format="%.4f",
                        key=f"snapshot_{node}",
                    )
            submitted = st.form_submit_button("Score this snapshot")
        if submitted:
            try:
                healthy = _default_healthy_data()
                _, detector = _detection_model(healthy, target_false_alarm)
                result = detector.snapshot_scores(row)
                if result["has_anomaly"]:
                    st.warning(
                        "Potential anomaly in this single reading: "
                        + ", ".join(result["affected_nodes"])
                    )
                else:
                    st.success(
                        "No per-metric threshold was exceeded in this single reading."
                    )
                st.caption(result["confidence_note"])
                st.subheader("Standardized residuals")
                st.dataframe(result["z_scores"], hide_index=True, width="stretch")
                st.subheader("Local anomaly ranking")
                st.dataframe(
                    _ranking_style(result["ranking"]),
                    hide_index=True,
                    width="stretch",
                )
            except (ValueError, KeyError) as error:
                st.error(f"Could not score this snapshot: {error}")
        return

    if mode == "Simulate with hidden start time":
        seed = int(st.number_input("Simulation seed", min_value=0, value=41, step=1))
        st.caption(
            "A deterministic shift or variance fault is simulated; "
            "its start and cause are hidden."
        )
        if st.button("Detect simulated incident", type="primary"):
            try:
                with st.spinner("Simulating and checking the hidden-start incident..."):
                    hidden_start = int(
                        np.random.default_rng(seed + 4242).integers(180, 401)
                    )
                    healthy, incident, _ = make_scenario(
                        seed, fault_start=hidden_start
                    )
                    _, detector = _detection_model(healthy, target_false_alarm)
                    result = detector.diagnose(incident)
                _render_detection_result(incident, result)
            except (ValueError, KeyError) as error:
                st.error(f"Could not analyze the simulated incident: {error}")
        return

    with st.form("incident_upload_form"):
        incident_file = st.file_uploader(
            "Incident CSV (one row per time; service metric columns)",
            type="csv",
            key="detection_incident",
        )
        baseline_file = st.file_uploader(
            "Optional healthy baseline CSV",
            type="csv",
            key="detection_baseline",
        )
        baseline_percent = 30
        if baseline_file is None:
            baseline_percent = st.slider(
                "Use the first N% of incident rows as baseline",
                min_value=10,
                max_value=70,
                value=30,
                step=5,
            )
        submitted = st.form_submit_button("Detect incident", type="primary")
    if not submitted:
        return
    if incident_file is None:
        st.error("Upload an incident CSV to continue.")
        return

    try:
        incident, incident_warnings = load_metrics_csv(
            incident_file, NODES, "Incident CSV"
        )
        for warning in incident_warnings:
            st.warning(warning)
        if baseline_file is not None:
            baseline, baseline_warnings = load_metrics_csv(
                baseline_file, NODES, "Baseline CSV"
            )
            for warning in baseline_warnings:
                st.warning(warning)
        else:
            baseline_rows = int(len(incident) * baseline_percent / 100)
            if baseline_rows < 8:
                raise ValueError(
                    "The selected baseline fraction must contain at least 8 rows."
                )
            baseline = incident.iloc[:baseline_rows].copy()
            st.info(
                f"Calibrating from the first {baseline_rows} rows "
                f"({baseline_percent}% of the incident CSV)."
            )
        with st.spinner("Calibrating from healthy history and detecting..."):
            _, detector = _detection_model(baseline, target_false_alarm)
            result = detector.diagnose(incident)
        _render_detection_result(incident, result)
    except (ValueError, KeyError) as error:
        st.error(f"Could not analyze these CSV files: {error}")


def _show_benchmark() -> None:
    _page_header(
        "Benchmark",
        "Compare held-out simulated RCA and detection results, with failures and limits in view.",
    )
    _page_guide(
        "Compare methods by family, then review failure pairs, confidence reliability, "
        "detection misses, and graph robustness. All reported benchmark cases are "
        "simulated; results are not production estimates."
    )
    results = ROOT / "results"
    paths = {
        "summary": results / "benchmark_summary.csv",
        "by_family": results / "benchmark_by_family.csv",
        "failure_pairs": results / "failure_pairs.csv",
        "by_kind": results / "benchmark_by_kind.csv",
        "by_node": results / "benchmark_by_node.csv",
        "by_magnitude": results / "benchmark_by_magnitude.csv",
        "robustness": results / "robustness.csv",
        "detection": results / "detection.csv",
        "detection_by_magnitude": results / "detection_by_magnitude.csv",
        "detection_by_kind": results / "detection_by_kind.csv",
        "ablation": results / "ablation.csv",
        "calibration_ablation": results / "ablation_calibration.csv",
        "detection_start_ablation": results / "detection_start_ablation.csv",
        "detection_variance_development": results / "detection_variance_development.csv",
        "detection_variance_by_kind": results / "detection_variance_by_kind.csv",
        "detection_by_family": results / "detection_by_family.csv",
        "confidence_reliability": results / "confidence_reliability.csv",
        "hardening_ablation": results / "ablation_hardening_development.csv",
        "confidence_thresholds": results / "confidence_thresholds_development.csv",
        "detection_thresholds": results / "detection_thresholds_development.csv",
    }
    missing = [path.name for path in paths.values() if not path.exists()]
    if missing:
        st.warning(
            "Benchmark files are missing. Run "
            "`python scripts/run_benchmark.py` from the project folder first."
        )
        return
    summary = pd.read_csv(paths["summary"])
    by_family = pd.read_csv(paths["by_family"])
    failure_pairs = pd.read_csv(paths["failure_pairs"])
    by_kind = pd.read_csv(paths["by_kind"])
    by_node = pd.read_csv(paths["by_node"])
    by_magnitude = pd.read_csv(paths["by_magnitude"])
    robustness = pd.read_csv(paths["robustness"])
    detection = pd.read_csv(paths["detection"])
    detection_by_magnitude = pd.read_csv(paths["detection_by_magnitude"])
    detection_by_kind = pd.read_csv(paths["detection_by_kind"])
    ablation = pd.read_csv(paths["ablation"])
    calibration_ablation = pd.read_csv(paths["calibration_ablation"])
    detection_start_ablation = pd.read_csv(paths["detection_start_ablation"])
    detection_variance_development = pd.read_csv(
        paths["detection_variance_development"]
    )
    detection_variance_by_kind = pd.read_csv(paths["detection_variance_by_kind"])
    detection_by_family = pd.read_csv(paths["detection_by_family"])
    confidence_reliability = pd.read_csv(paths["confidence_reliability"])
    hardening_ablation = pd.read_csv(paths["hardening_ablation"])
    confidence_thresholds = pd.read_csv(paths["confidence_thresholds"])
    detection_thresholds = pd.read_csv(paths["detection_thresholds"])
    st.caption(
        "Held-out results use seeds 2000-2499 (500 deterministic scenarios per "
        "family). Data are "
        "simulated; the primary graph is known, while discovery requires a supplied "
        "causal order. These are not production-service guarantees."
    )
    st.subheader("Held-out RCA by scenario family")
    st.info(
        "Causal local asks which node is abnormal given its parents. Calibrated "
        "counterfactual asks which node best explains the downstream damage. "
        "They provide complementary evidence rather than interchangeable rankings."
    )
    st.plotly_chart(
        _benchmark_dots(
            by_family,
            "family",
            "top1_accuracy",
            "Held-out top-1 accuracy by scenario family",
            series="method",
        ),
        width="stretch",
    )
    st.caption(
        "Each row is a scenario family. Exact values are labeled; open circles are "
        "simple baselines and filled circles are causal methods."
    )
    st.dataframe(by_family, hide_index=True, width="stretch")
    for family in by_family["family"].drop_duplicates().tolist():
        family_results = by_family.loc[by_family["family"] == family].copy()
        if family_results.empty:
            continue
        winner = family_results.loc[family_results["top1_accuracy"].idxmax()]
        causal_rows = family_results.loc[
            family_results["method"].isin(
                ["causal_local", "causal_counterfactual"]
            )
        ]
        best_baseline = family_results.loc[
            family_results["method"].isin(
                ["loudest", "most_upstream_anomalous"]
            )
        ].sort_values("top1_accuracy", ascending=False).iloc[0]
        causal_summary = ", ".join(
            f"{row['method']} {row['top1_accuracy']:.3f}"
            for _, row in causal_rows.iterrows()
        )
        st.caption(
            f"Top-1 leader: {winner['method']} ({winner['top1_accuracy']:.3f}). "
            f"Best simple baseline: {best_baseline['method']} "
            f"({best_baseline['top1_accuracy']:.3f}); causal methods: "
            f"{causal_summary}."
        )
        if family == "double_fault" and "both_causes_in_top2" in family_results:
            cf_result = family_results.loc[
                family_results["method"] == "causal_counterfactual"
            ].iloc[0]
            st.caption(
                "For double faults, causal counterfactual finds both causes in the "
                f"top two in {cf_result['both_causes_in_top2']:.3f} of cases."
            )
    st.subheader("Where it works and where it fails")
    for family in by_family["family"].drop_duplicates().tolist():
        family_results = by_family.loc[by_family["family"] == family]
        best_score = family_results["top1_accuracy"].max()
        leaders = family_results.loc[
            family_results["top1_accuracy"] == best_score, "method"
        ].tolist()
        st.write(
            f"{family.replace('_', ' ').title()}: {', '.join(leaders)} lead "
            f"({best_score:.3f} top-1)."
        )
    st.subheader("Most common root-cause ranking failures")
    st.caption(
        "Each row counts a held-out case where the top-ranked node differed from "
        "the simulated cause; this table reports errors, not causal proof."
    )
    st.dataframe(failure_pairs, hide_index=True, width="stretch")
    st.subheader("Development-only calibration ablation")
    st.caption(
        "Original four families, development seeds 5000-5499 per family. These "
        "comparisons cover uncalibrated scores, "
        "healthy-score ratios, and healthy-score z-scores across both mechanisms and "
        "normalizations. Selected default: healthy_ratio + residual + linear_gb "
        "(four-family development mean top-1 0.935 vs. 0.480 for the previous "
        "default); held-out results are shown above."
    )
    st.dataframe(calibration_ablation, hide_index=True, width="stretch")
    st.subheader("Nine-family development ablation")
    st.caption(
        "Ranking-method comparisons use seeds 5000-5499. Confidence cutoffs were "
        "selected from development margins and accuracy, then frozen before held-out "
        "evaluation."
    )
    st.dataframe(hardening_ablation, hide_index=True, width="stretch")
    st.dataframe(confidence_thresholds, hide_index=True, width="stretch")
    st.subheader("Held-out confidence reliability")
    st.dataframe(confidence_reliability, hide_index=True, width="stretch")
    st.caption("Earlier uncalibrated mechanism/normalization comparison.")
    st.dataframe(ablation, hide_index=True, width="stretch")
    st.caption("Standard-family aggregate, retained for compatibility.")
    st.dataframe(summary, hide_index=True, width="stretch")
    st.caption("Accuracy is broken down by simulated fault type and target node.")
    left, right = st.columns(2)
    with left:
        st.plotly_chart(
            _benchmark_dots(
                by_kind,
                "fault_kind",
                "top1_accuracy",
                "Top-1 accuracy by fault kind",
                series="method",
            ),
            width="stretch",
        )
    with right:
        st.plotly_chart(
            _benchmark_dots(
                by_node,
                "fault_node",
                "top1_accuracy",
                "Top-1 accuracy by target node",
                series="method",
            ),
            width="stretch",
        )
    st.plotly_chart(
        _benchmark_dots(
            by_magnitude,
            "magnitude",
            "top1_accuracy",
            "Top-1 accuracy by magnitude bin",
            series="method",
        ),
        width="stretch",
    )
    st.caption(
        "Learned and 10/20/30% perturbed graph variants are evaluated on 200 "
        "held-out scenarios each for standard and subtle-amplified."
    )
    st.plotly_chart(
        _small_multiple_robustness(robustness),
        width="stretch",
    )
    st.dataframe(robustness, hide_index=True, width="stretch")
    st.subheader("Incident detection")
    st.caption(
        "Detection rate counts only alarms at or after fault onset. Misses and early "
        "alarms are separate; timing and root-cause metrics are conditional on timely "
        "detections. The healthy-window target remains 0.1%."
    )
    st.dataframe(detection, hide_index=True, width="stretch")
    st.subheader("Detection by scenario family")
    st.caption(
        "Each family uses its matching healthy SCM for training and 300 separate "
        "healthy windows for false-alarm checks. Thresholds are set from development "
        "healthy windows only; nominal false-alarm target is 0.1%."
    )
    st.dataframe(detection_by_family, hide_index=True, width="stretch")
    st.plotly_chart(
        _benchmark_dots(
            detection_by_family,
            "family",
            "detection_rate",
            "Timely detection rate by family",
        ),
        width="stretch",
    )
    st.dataframe(detection_thresholds, hide_index=True, width="stretch")
    st.subheader("Development spread-detector validation")
    st.caption(
        "The candidate detector adds a CUSUM on the maximum node-wise log squared "
        "standardized residual, with three consecutive extreme readings from the "
        "same node, to the existing alarm. It passed the development healthy-window "
        "screen: 0 false alarms in 300 windows (target 0.1%)."
    )
    st.dataframe(detection_variance_development, hide_index=True, width="stretch")
    st.dataframe(detection_variance_by_kind, hide_index=True, width="stretch")
    st.plotly_chart(
        _small_multiple_detection(
            detection_by_kind, "Timely detection by fault kind and family"
        ),
        width="stretch",
    )
    st.plotly_chart(
        _small_multiple_detection(
            detection_by_magnitude, "Timely detection by magnitude and family"
        ),
        width="stretch",
    )
    st.subheader("Development change-point comparison")
    st.caption(
        "The cumulative-excess argmax and current start estimates are compared on "
        "development seeds; alarm decisions are unchanged, and subtle faults are "
        "still frequently missed."
    )
    st.dataframe(detection_start_ablation, hide_index=True, width="stretch")


def _show_user_data() -> None:
    _page_header(
        "Your data",
        "Analyze local CSV telemetry using a supplied or inferred dependency graph.",
    )
    _page_guide(
        "Download a template, upload healthy and incident CSVs, and provide either "
        "a DAG edge list or a causal order. The report records the estimated window, "
        "ranking, damage explanation, warnings, and assumptions."
    )
    st.write(
        "Upload a healthy reference, an incident timeline, and either a dependency "
        "edge list or a causal order. Files are processed locally in this app."
    )
    with st.expander("How to prepare your files"):
        st.markdown(
            "- Use one row per time point and numeric columns for each metric.\n"
            "- Healthy and incident CSVs must have the same metric columns.\n"
            "- A numeric, strictly increasing `t` column is recommended; if omitted, "
            "row numbers become time.\n"
            "- The healthy series should represent normal operation and include enough "
            "rows to estimate a baseline."
        )
    healthy_template, incident_template, edge_template, order_template = (
        _download_templates()
    )
    template_columns = st.columns(4)
    for column, label, frame, filename in zip(
        template_columns,
        ("Healthy CSV", "Incident CSV", "Edge-list CSV", "Causal-order CSV"),
        (healthy_template, incident_template, edge_template, order_template),
        ("healthy_template.csv", "incident_template.csv", "edges_template.csv", "order_template.csv"),
    ):
        with column:
            st.download_button(
                f"Download {label}",
                frame.to_csv(index=False).encode("utf-8"),
                file_name=filename,
                mime="text/csv",
                key=f"download_{filename}",
            )
    st.caption(
        "Runnable examples are also available under `data/samples/` after running "
        "`python scripts/build_samples.py`."
    )
    healthy_file = st.file_uploader(
        "Healthy-history CSV (t + metrics)",
        type="csv",
        key="healthy",
        help="One row per time point. This file must represent normal operation.",
    )
    incident_file = st.file_uploader(
        "Incident CSV (t + matching metrics)",
        type="csv",
        key="incident",
        help="Use the same numeric metric columns as the healthy-history file.",
    )
    mode = st.radio(
        "Graph source",
        ["Edge-list CSV", "Learn graph from my causal order"],
        help="A graph or causal order is an assumption; observational data alone do not prove direction.",
    )
    edges_file = None
    order_text = ""
    if mode == "Edge-list CSV":
        edges_file = st.file_uploader(
            "Edges CSV (parent, child)",
            type="csv",
            key="edges",
            help="Each row is one directed edge in an acyclic graph.",
        )
    else:
        order_text = st.text_input(
            "Causal order, comma-separated",
            help="List every metric exactly once from upstream to downstream.",
        )

    if not st.button("Analyze uploaded data", type="primary"):
        return
    if healthy_file is None or incident_file is None:
        st.error(
            "Upload both a healthy-history CSV and an incident CSV. Use the template "
            "downloads above to check the required columns."
        )
        return
    try:
        healthy_source = pd.read_csv(healthy_file)
        incident_source = pd.read_csv(incident_file)
        metrics = [column for column in healthy_source.columns if column != "t"]
        if not metrics:
            raise ValueError("Healthy CSV must contain at least one metric column.")
        if set(metrics) != set(incident_source.columns) - {"t"}:
            raise ValueError("Healthy and incident files must have matching metric columns.")
        healthy, healthy_warnings = validate_metrics_frame(
            healthy_source, metrics, "Healthy CSV"
        )
        incident, incident_warnings = validate_metrics_frame(
            incident_source, metrics, "Incident CSV"
        )
        for warning in healthy_warnings + incident_warnings:
            st.warning(warning)
        if mode == "Edge-list CSV":
            if edges_file is None:
                raise ValueError("Upload an edge-list CSV with parent and child columns.")
            edges = pd.read_csv(edges_file)
            if not {"parent", "child"}.issubset(edges.columns):
                raise ValueError("Edge-list CSV must have `parent` and `child` columns.")
            graph = nx.DiGraph()
            graph.add_nodes_from(metrics)
            for row in edges.itertuples(index=False):
                parent = getattr(row, "parent", None)
                child = getattr(row, "child", None)
                if parent not in metrics or child not in metrics:
                    raise ValueError("Every edge endpoint must be a metric column.")
                graph.add_edge(parent, child)
            if not nx.is_directed_acyclic_graph(graph):
                raise ValueError("The uploaded edges contain a cycle.")
        else:
            order = [item.strip() for item in order_text.split(",") if item.strip()]
            if set(order) != set(metrics) or len(order) != len(metrics):
                raise ValueError("Provide each metric exactly once in the causal order.")
            graph = learn_graph(healthy, order)
        with st.spinner("Fitting healthy mechanisms and checking for an incident..."):
            engine, detector = _uploaded_model(
                healthy, tuple(graph.nodes), tuple(graph.edges)
            )
            detection = detector.detect(incident)
            incident_start = (
                detection["incident_start"]
                if detection["has_incident"]
                else int(incident["t"].min())
            )
            local = engine.rank_local(incident, incident_start)
            counterfactual = engine.rank_counterfactual(incident, incident_start)
            confidence = engine.confidence(counterfactual)
            damage, damage_sentence = engine.explain_damage(
                incident, incident_start, str(counterfactual.iloc[0]["node"])
            )
        if detection["has_incident"]:
            st.error(
                f"Incident detected · estimated window starts at "
                f"{detection['incident_start']} · alarm confirmed at "
                f"{detection['alarm_time']}"
            )
        else:
            st.warning(
                "No incident alarm was confirmed. Cause rankings below are provisional "
                "for the full uploaded window."
            )
        st.metric(
            f"Counterfactual confidence · {confidence['confidence_bin']}",
            f"{confidence['confidence']:.2f}",
        )
        st.progress(
            float(confidence["confidence"]),
            text=(
                f"Margin {confidence['confidence']:.2f} · "
                f"{confidence['confidence_bin']} confidence; not a probability"
            ),
        )
        if confidence["ambiguous"]:
            st.warning(
                "Ambiguous between "
                f"{confidence['ambiguous_between']}; treat the ranking as tentative."
            )
        st.subheader("Causal residual ranking")
        st.dataframe(_ranking_style(local), hide_index=True, width="stretch")
        st.subheader("Counterfactual ranking")
        st.dataframe(
            _ranking_style(counterfactual), hide_index=True, width="stretch"
        )
        st.subheader("Damage explained")
        st.caption(damage_sentence)
        st.dataframe(damage, hide_index=True, width="stretch")
        st.plotly_chart(
            _graph_figure(
                graph,
                counterfactual,
                highlight_candidate=str(counterfactual.iloc[0]["node"]),
                highlighted_paths=_paths_for_damage(
                    damage, str(counterfactual.iloc[0]["node"])
                ),
            ),
            width="stretch",
        )
        report = build_incident_report(
            detection=detection,
            ranking=counterfactual,
            confidence=confidence,
            damage=damage,
            healthy_rows=len(healthy),
            incident_rows=len(incident),
            incident_end=incident["t"].iloc[-1],
            graph_source=mode,
            warnings=healthy_warnings + incident_warnings,
        )
        st.download_button(
            "Download Markdown incident report",
            report,
            file_name="whybroke_incident_report.md",
            mime="text/markdown",
            key="download_incident_report",
        )
    except (
        OSError,
        UnicodeDecodeError,
        ValueError,
        KeyError,
        nx.NetworkXException,
        pd.errors.ParserError,
        pd.errors.EmptyDataError,
    ) as error:
        st.error(f"Could not analyze these files: {error}")


def _show_about() -> None:
    _page_header(
        "About and limits",
        "Methods, assumptions, and limitations behind WhyBroke.",
    )
    _page_guide(
        "Read the method definitions and limitations before interpreting a ranking. "
        "A known graph is an assumption, and simulation accuracy does not establish "
        "production performance."
    )
    st.markdown(
        """
        **WhyBroke** learns each service metric's healthy mechanism and uses a supplied
        or approximated directed graph to test counterfactual interventions.

        **Two complementary rankings:** causal local asks which node is abnormal given
        its parents; calibrated counterfactual asks which node best explains the
        downstream damage. Candidate baselines come from overlapping 300-row windows
        at stride 50 in the last 25% of healthy history. Both baseline and incident
        scores are averaged per row.

        **Nine deterministic scenario families:** standard, subtle, amplified,
        subtle-amplified, autocorrelated noise, a hidden common cause, edge-mechanism
        shifts, two staggered faults, and missing-at-random dropouts with measurement
        noise. For mechanism shifts, the changed edge's child is the labeled cause.
        Missing metric values are linearly interpolated and then forward/back-filled;
        result objects expose the number imputed.

        **Where it works and where it fails:** held-out family-specific results and
        confidence reliability are shown on the Benchmark page. The benchmark includes
        only one stylized latent-confounder pattern; it is not broad evidence that
        arbitrary hidden confounding is handled.

        **Assumptions and limits:** results are simulated; the primary ranking graph
        is known, and graph discovery requires a supplied causal order. Healthy history
        should represent the service and mechanisms should remain reasonably stable.
        The benchmark does not establish production accuracy or false-alarm rates.

        **It cannot:** prove causation from observational telemetry, guarantee that a
        proposed fix is safe, or replace an engineer's operational judgment. The
        simulated variance-detector improvement is not evidence of production
        performance, especially for smaller or changing variance faults.

        **Glossary:** A *residual* is the difference between an observed metric and
        its healthy-model prediction. A *counterfactual* is a replay asking what the
        graph would predict if one candidate's inferred noise were removed.
        *Calibration* compares a score with a healthy-history reference.
        *CUSUM* accumulates evidence of sustained change over time.

        **Related work:** Microsoft's PyRCA provides root-cause analysis methods and
        tooling; DoWhy's graph-causal-model tools include root-cause analysis
        workflows; and academic causal-RCA research studies structural and
        counterfactual diagnosis. WhyBroke is an independent, small simulated demo,
        not an implementation or endorsement of those projects.

        **Technology and tools:** Python, NumPy, pandas, scikit-learn, NetworkX,
        Plotly, Streamlit, pytest, and Streamlit AppTest. GitHub Copilot assisted
        implementation and documentation. No LLM or external API is called by the app.
        Causal AI appears in Gartner's Hype Cycle for AI 2026 with a stated 5-to-10-year
        horizon. This is a text-only mention, not a Gartner endorsement.
        """
    )


def main() -> None:
    st.sidebar.title("WhyBroke")
    page = st.sidebar.radio(
        "Navigate",
        [
            "The problem",
            "Guided demo",
            "Investigate an incident",
            "Benchmark",
            "Detect from your data",
            "Your data",
            "About and limits",
        ],
    )
    {
        "The problem": _show_problem,
        "Guided demo": _show_guided_demo,
        "Investigate an incident": _show_investigation,
        "Benchmark": _show_benchmark,
        "Detect from your data": _show_detection,
        "Your data": _show_user_data,
        "About and limits": _show_about,
    }[page]()


if __name__ == "__main__":
    main()
