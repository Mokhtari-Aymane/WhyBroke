"""Simple correlation-oriented baselines for causal RCA comparisons."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _window(df: pd.DataFrame, incident_start: int) -> pd.Series:
    if "t" in df:
        selected = df["t"] >= incident_start
    else:
        selected = pd.Series(np.arange(len(df)) >= incident_start, index=df.index)
    if not selected.any():
        raise ValueError("The incident window contains no rows.")
    return selected


def rank_random(nodes: list[str] | tuple[str, ...], seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    scores = rng.random(len(nodes))
    return (
        pd.DataFrame({"node": list(nodes), "score": scores})
        .sort_values("score", ascending=False, ignore_index=True)
    )


def rank_loudest(
    normal_df: pd.DataFrame, faulty_df: pd.DataFrame, incident_start: int
) -> pd.DataFrame:
    selected = _window(faulty_df, incident_start)
    nodes = [node for node in normal_df.columns if node != "t"]
    mean = normal_df[nodes].mean()
    std = normal_df[nodes].std(ddof=0).clip(lower=1e-6)
    marginal_z = (faulty_df.loc[selected, nodes] - mean) / std
    scores = marginal_z.pow(2).mean()
    return (
        scores.rename_axis("node")
        .reset_index(name="score")
        .sort_values("score", ascending=False, ignore_index=True)
    )


def rank_most_upstream_anomalous(
    normal_df: pd.DataFrame,
    faulty_df: pd.DataFrame,
    incident_start: int,
    order: list[str] | tuple[str, ...],
    threshold: float = 4.0,
) -> pd.DataFrame:
    loud = rank_loudest(normal_df, faulty_df, incident_start)
    eligible = set(loud.loc[loud["score"] >= threshold, "node"])
    upstream = next((node for node in order if node in eligible), None)
    if upstream is None:
        return loud
    ordered = [upstream] + [
        node for node in loud["node"].tolist() if node != upstream
    ]
    score_map = dict(zip(loud["node"], loud["score"]))
    return pd.DataFrame(
        {"node": ordered, "score": [score_map[node] for node in ordered]}
    )
