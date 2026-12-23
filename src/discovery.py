"""Learn candidate causal edges when a trusted topological order is available."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.linear_model import LassoCV


def _features(values: np.ndarray) -> np.ndarray:
    return np.column_stack((values, np.maximum(values, 0.0), np.tanh(values)))


def _standardize(values: np.ndarray) -> np.ndarray:
    centered = values - values.mean()
    spread = float(centered.std())
    return centered / spread if spread > 0 else np.zeros_like(centered)


def learn_graph(
    normal_df: pd.DataFrame,
    order: list[str] | tuple[str, ...],
    threshold: float = 0.02,
) -> nx.DiGraph:
    """Select predecessor parents using LassoCV over three simple transforms.

    Metrics are standardized first, so the threshold and the penalty do not depend
    on the units each metric is recorded in.
    """
    if len(set(order)) != len(order):
        raise ValueError("order must not contain duplicate nodes.")
    missing = set(order).difference(normal_df.columns)
    if missing:
        raise ValueError(f"Data is missing ordered nodes: {sorted(missing)}")
    scaled = {
        node: _standardize(normal_df[node].to_numpy(dtype=float)) for node in order
    }
    graph = nx.DiGraph()
    graph.add_nodes_from(order)
    for child_index, child in enumerate(order):
        predecessors = list(order[:child_index])
        if not predecessors:
            continue
        features = np.column_stack(
            [_features(scaled[parent]) for parent in predecessors]
        )
        model = LassoCV(cv=5, random_state=0, max_iter=10000)
        model.fit(features, scaled[child])
        coefficients = model.coef_.reshape(len(predecessors), 3)
        for parent, group in zip(predecessors, coefficients):
            strength = float(np.max(np.abs(group)))
            if strength > threshold:
                graph.add_edge(parent, child, weight=strength, shape="learned")
    return graph


def edge_precision_recall(
    learned_graph: nx.DiGraph, true_graph: nx.DiGraph
) -> tuple[float, float]:
    """Return edge precision and recall, defining empty denominators as zero."""
    learned = set(learned_graph.edges)
    truth = set(true_graph.edges)
    true_positives = len(learned & truth)
    precision = true_positives / len(learned) if learned else 0.0
    recall = true_positives / len(truth) if truth else 0.0
    return precision, recall


def perturb_graph(
    true_graph: nx.DiGraph,
    remove_frac: float,
    add_frac: float,
    seed: int,
) -> nx.DiGraph:
    """Remove a fraction of true edges and add forward-consistent false edges."""
    if not 0 <= remove_frac <= 1 or add_frac < 0:
        raise ValueError("remove_frac must be in [0, 1] and add_frac nonnegative.")
    if not nx.is_directed_acyclic_graph(true_graph):
        raise ValueError("true_graph must be a DAG.")
    rng = np.random.default_rng(seed)
    result = true_graph.copy()
    original_edges = list(true_graph.edges(data=True))
    remove_count = int(round(len(original_edges) * remove_frac))
    if remove_count:
        indices = rng.choice(len(original_edges), size=remove_count, replace=False)
        for index in indices:
            parent, child, _ = original_edges[int(index)]
            result.remove_edge(parent, child)

    order = list(nx.topological_sort(true_graph))
    positions = {node: index for index, node in enumerate(order)}
    possible = [
        (parent, child)
        for parent in order
        for child in order
        if positions[parent] < positions[child] and not result.has_edge(parent, child)
    ]
    add_count = min(int(round(len(original_edges) * add_frac)), len(possible))
    if add_count:
        chosen = rng.choice(len(possible), size=add_count, replace=False)
        result.add_edges_from(
            (possible[int(index)][0], possible[int(index)][1], {"weight": 1.0, "shape": "learned"})
            for index in chosen
        )
    return result
