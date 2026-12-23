"""Causal residual and counterfactual root-cause rankings."""

from __future__ import annotations

from itertools import islice
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression

_MAX_PATHS_PER_NODE = 10
_WINDOW_THRESHOLD_Z = 2.326  # One-sided 99% normal quantile.
# Strong faults leave a small model-fit residue after removal. Chosen on development
# seeds: stopping here keeps second causes while avoiding most spurious extra ones.
_NEGLIGIBLE_EXCESS = 0.10


def window_mean_threshold(healthy_values: np.ndarray, window_length: int) -> float:
    """Upper 99% limit for the mean of a healthy window of the given length.

    A window mean varies far less than a single row, so it must not be compared
    with a single-row quantile. Autocorrelation widens the limit, and the finite
    healthy sample adds its own uncertainty.
    """
    values = np.asarray(healthy_values, dtype=float)
    count = len(values)
    mean = float(values.mean())
    centered = values - mean
    variance = float(np.mean(centered**2))
    if variance <= 0.0:
        return mean
    inflation = 1.0
    for lag in range(1, count // 4 + 1):
        correlation = float(np.sum(centered[lag:] * centered[:-lag])) / (
            count * variance
        )
        if correlation <= 0.0:
            break
        inflation += 2.0 * correlation
    spread = np.sqrt(variance * inflation * (1.0 / window_length + 1.0 / count))
    return mean + _WINDOW_THRESHOLD_Z * float(spread)


class CausalRCA:
    """Learn healthy node mechanisms and rank incident causes under a DAG."""

    def __init__(
        self,
        graph: nx.DiGraph | Any,
        normalization: str = "residual",
        mechanism: str = "linear_gb",
        calibration: str = "healthy_ratio",
        calibration_window_length: int = 300,
        calibration_stride: int = 50,
    ) -> None:
        self.graph = graph if isinstance(graph, nx.DiGraph) else graph.graph
        if not isinstance(self.graph, nx.DiGraph) or not nx.is_directed_acyclic_graph(
            self.graph
        ):
            raise ValueError("graph must be a directed acyclic graph.")
        if normalization not in {"marginal", "residual"}:
            raise ValueError("normalization must be 'marginal' or 'residual'.")
        if mechanism not in {"gb", "linear_gb"}:
            raise ValueError("mechanism must be 'gb' or 'linear_gb'.")
        if calibration not in {"none", "healthy_ratio", "healthy_z"}:
            raise ValueError(
                "calibration must be 'none', 'healthy_ratio', or 'healthy_z'."
            )
        for name, value in (
            ("calibration_window_length", calibration_window_length),
            ("calibration_stride", calibration_stride),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        self.normalization = normalization
        self.mechanism = mechanism
        self.calibration = calibration
        self.calibration_window_length = calibration_window_length
        self.calibration_stride = calibration_stride
        self.nodes = tuple(nx.topological_sort(self.graph))
        self.ancestors = {
            node: set(nx.ancestors(self.graph, node)) for node in self.nodes
        }
        self.roots = {node for node in self.nodes if self.graph.in_degree(node) == 0}
        self.models: dict[str, HistGradientBoostingRegressor] = {}
        self.linear_models: dict[str, LinearRegression] = {}
        self.root_mean: dict[str, float] = {}
        self.healthy_mean: dict[str, float] = {}
        self.residual_std: dict[str, float] = {}
        self.healthy_std: dict[str, float] = {}
        self.healthy_counterfactual_mean: dict[str, dict[str, float]] = {}
        self.healthy_counterfactual_std: dict[str, dict[str, float]] = {}
        self.healthy_row_scores = np.empty(0)
        self.warning_count = 0
        self.confidence_high_threshold = 0.4
        self.confidence_ambiguity_threshold = 0.08
        self.fitted = False

    def _parents(self, node: str) -> list[str]:
        return list(self.graph.predecessors(node))

    def fit(self, normal_df: pd.DataFrame) -> "CausalRCA":
        normal_df, self.warning_count = self._prepare_frame(normal_df)
        missing = set(self.nodes).difference(normal_df.columns)
        if missing:
            raise ValueError(f"Healthy data is missing node columns: {sorted(missing)}")
        if len(normal_df) < 8:
            raise ValueError("At least 8 healthy rows are required.")
        split = int(len(normal_df) * 0.75)
        train = normal_df.iloc[:split]
        validation = normal_df.iloc[split:]
        for node in self.nodes:
            self.healthy_mean[node] = float(train[node].mean())
            self.healthy_std[node] = max(float(train[node].std(ddof=0)), 1e-6)
            parents = self._parents(node)
            if not parents:
                self.root_mean[node] = float(train[node].mean())
                self.residual_std[node] = max(float(train[node].std(ddof=0)), 1e-6)
                continue
            target = train[node].to_numpy()
            if self.mechanism == "linear_gb":
                linear_model = LinearRegression()
                linear_model.fit(train[parents], target)
                self.linear_models[node] = linear_model
                target = target - linear_model.predict(train[parents])
            model = HistGradientBoostingRegressor(random_state=0)
            model.fit(train[parents], target)
            self.models[node] = model
            residual = validation[node].to_numpy() - self._predict_node(
                node, validation[parents]
            )
            self.residual_std[node] = max(float(np.std(residual)), 1e-6)
        healthy_residuals = self._residuals_prepared(validation)
        self.healthy_row_scores = healthy_residuals.pow(2).sum(axis=1).to_numpy()
        self.fitted = True
        self._fit_counterfactual_calibration(validation)
        return self

    def _prepare_frame(self, df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
        missing = set(self.nodes).difference(df.columns)
        if missing:
            raise ValueError(f"Data is missing node columns: {sorted(missing)}")
        count = int(df.loc[:, self.nodes].isna().to_numpy().sum())
        if not count:
            return df, 0
        prepared = df.copy()
        metrics = prepared.loc[:, self.nodes].apply(pd.to_numeric, errors="raise")
        metrics = metrics.interpolate(
            method="linear", limit_direction="both"
        ).ffill().bfill()
        still_missing = metrics.columns[metrics.isna().any()].tolist()
        if still_missing:
            raise ValueError(
                "Cannot interpolate metrics that contain no observed values: "
                f"{still_missing}"
            )
        prepared.loc[:, self.nodes] = metrics
        return prepared, count

    def _fit_counterfactual_calibration(self, validation: pd.DataFrame) -> None:
        """Calibrate each candidate from overlapping windows in healthy validation."""
        if not self.nodes:
            self.healthy_counterfactual_mean = {"marginal": {}, "residual": {}}
            self.healthy_counterfactual_std = {"marginal": {}, "residual": {}}
            return
        window_length = min(self.calibration_window_length, len(validation))
        starts = range(
            0, len(validation) - window_length + 1, self.calibration_stride
        )
        windows: dict[str, list[np.ndarray]] = {
            "marginal": [],
            "residual": [],
        }
        inferred_residuals = self._infer_residuals(validation)
        for start in starts:
            selected = np.zeros(len(validation), dtype=bool)
            selected[start : start + window_length] = True
            counterfactual = self._replay_counterfactuals(
                validation, selected, self.nodes, inferred_residuals
            )
            for normalization in windows:
                windows[normalization].append(
                    self._counterfactual_scores(
                        validation, selected, normalization, counterfactual
                    )
                )
        for normalization, window_scores in windows.items():
            scores = np.stack(window_scores)
            self.healthy_counterfactual_mean[normalization] = {
                node: float(np.mean(scores[:, index]))
                for index, node in enumerate(self.nodes)
            }
            self.healthy_counterfactual_std[normalization] = {
                node: max(float(np.std(scores[:, index])), 1e-6)
                for index, node in enumerate(self.nodes)
            }

    def healthy_window_threshold(self, window_length: int) -> float:
        """Return the healthy limit for the mean anomaly score of a window."""
        self._require_fit()
        return window_mean_threshold(self.healthy_row_scores, window_length)

    def _causal_paths(self, source: str, target: str) -> tuple[list[str], bool]:
        """List up to the path limit, and whether further paths were left out."""
        # Keeping only nodes between the endpoints means no search branch is a dead
        # end, so the limit bounds the work even in dense graphs.
        between = (self.ancestors[target] & nx.descendants(self.graph, source)) | {
            source,
            target,
        }
        found = list(
            islice(
                nx.all_simple_paths(self.graph.subgraph(between), source, target),
                _MAX_PATHS_PER_NODE + 1,
            )
        )
        paths = [" -> ".join(map(str, path)) for path in found[:_MAX_PATHS_PER_NODE]]
        return paths, len(found) > _MAX_PATHS_PER_NODE

    def _require_fit(self) -> None:
        if not self.fitted:
            raise RuntimeError("Call fit(normal_df) before ranking incidents.")

    def _predict_node(self, node: str, parent_values: pd.DataFrame) -> np.ndarray:
        prediction = self.models[node].predict(parent_values)
        if self.mechanism == "linear_gb":
            prediction = prediction + self.linear_models[node].predict(parent_values)
        return prediction

    def residuals(self, df: pd.DataFrame) -> pd.DataFrame:
        self._require_fit()
        prepared, warning_count = self._prepare_frame(df)
        result = self._residuals_prepared(prepared)
        if warning_count:
            result.attrs["warning_count"] = warning_count
        return result

    def _residuals_prepared(self, df: pd.DataFrame) -> pd.DataFrame:
        missing = set(self.nodes).difference(df.columns)
        if missing:
            raise ValueError(f"Incident data is missing node columns: {sorted(missing)}")
        result: dict[str, np.ndarray] = {}
        for node in self.nodes:
            parents = self._parents(node)
            if node in self.roots:
                raw = df[node].to_numpy() - self.root_mean[node]
            else:
                raw = df[node].to_numpy() - self._predict_node(node, df[parents])
            result[node] = raw / self.residual_std[node]
        return pd.DataFrame(result, index=df.index)

    @staticmethod
    def _window(df: pd.DataFrame, incident_start: int) -> pd.Series:
        if "t" in df:
            selected = df["t"] >= incident_start
        else:
            selected = pd.Series(
                np.arange(len(df)) >= incident_start, index=df.index
            )
        if not selected.any():
            raise ValueError("The incident window contains no rows.")
        return selected

    def rank_local(self, faulty_df: pd.DataFrame, incident_start: int) -> pd.DataFrame:
        prepared, warning_count = self._prepare_frame(faulty_df)
        selected = self._window(prepared, incident_start)
        scores = self._residuals_prepared(prepared).loc[selected].pow(2).mean()
        ranking = (
            scores.rename_axis("node")
            .reset_index(name="score")
            .sort_values("score", ascending=False, ignore_index=True)
        )
        if warning_count:
            ranking.attrs["warning_count"] = warning_count
        return ranking

    def _counterfactual_values(
        self,
        faulty_df: pd.DataFrame,
        incident_start: int,
        intervention: str,
    ) -> pd.DataFrame:
        self._require_fit()
        if intervention not in self.graph:
            raise ValueError(f"Unknown intervention node: {intervention}")
        prepared, warning_count = self._prepare_frame(faulty_df)
        selected = self._window(prepared, incident_start)
        result = self._replay_counterfactual(
            prepared,
            selected.to_numpy(),
            intervention,
            self._infer_residuals_prepared(prepared),
        )
        if warning_count:
            result.attrs["warning_count"] = warning_count
        return result

    def _infer_residuals(self, faulty_df: pd.DataFrame) -> dict[str, np.ndarray]:
        prepared, _ = self._prepare_frame(faulty_df)
        return self._infer_residuals_prepared(prepared)

    def _infer_residuals_prepared(
        self, faulty_df: pd.DataFrame
    ) -> dict[str, np.ndarray]:
        return {
            node: (
                faulty_df[node].to_numpy() - self.root_mean[node]
                if node in self.roots
                else faulty_df[node].to_numpy()
                - self._predict_node(node, faulty_df[self._parents(node)])
            )
            for node in self.nodes
        }

    def _replay_counterfactual(
        self,
        faulty_df: pd.DataFrame,
        selected: np.ndarray,
        intervention: str,
        inferred_residuals: dict[str, np.ndarray],
    ) -> pd.DataFrame:
        residual = dict(inferred_residuals)
        # Abduction: infer the unobserved noise that could have produced each metric.
        # Action: remove only the chosen node's inferred noise in the incident window.
        residual[intervention] = residual[intervention].copy()
        residual[intervention][selected] = 0.0
        counterfactual: dict[str, np.ndarray] = {}
        # Prediction: replay the graph in order, carrying the other inferred noise forward.
        for node in self.nodes:
            parents = self._parents(node)
            if node in self.roots:
                replayed = self.root_mean[node] + residual[node]
            else:
                replayed = self._predict_node(
                    node,
                    pd.DataFrame(
                        {parent: counterfactual[parent] for parent in parents}
                    ),
                ) + residual[node]
            observed = faulty_df[node].to_numpy()
            replayed = np.where(selected, replayed, observed)
            counterfactual[node] = replayed
        time_values = (
            faulty_df["t"].to_numpy()
            if "t" in faulty_df
            else np.arange(len(faulty_df))
        )
        return pd.DataFrame({"t": time_values, **counterfactual})

    def _replay_counterfactuals(
        self,
        faulty_df: pd.DataFrame,
        selected: np.ndarray,
        interventions: tuple[str, ...],
        inferred_residuals: dict[str, np.ndarray],
    ) -> dict[str, np.ndarray]:
        scenario_count = len(interventions)
        row_count = len(faulty_df)
        residuals = {
            node: np.broadcast_to(values, (scenario_count, row_count)).copy()
            for node, values in inferred_residuals.items()
        }
        for index, intervention in enumerate(interventions):
            residuals[intervention][index, selected] = 0.0

        counterfactual: dict[str, np.ndarray] = {}
        observed = {node: faulty_df[node].to_numpy() for node in self.nodes}
        for node in self.nodes:
            affected_candidates = [
                index
                for index, candidate in enumerate(interventions)
                if candidate == node or candidate in self.ancestors[node]
            ]
            replayed_values = np.broadcast_to(
                observed[node], (scenario_count, row_count)
            ).copy()
            parents = self._parents(node)
            if node in self.roots:
                replayed_values[affected_candidates] = (
                    self.root_mean[node] + residuals[node][affected_candidates]
                )
            else:
                parent_values = {
                    parent: counterfactual[parent][affected_candidates].reshape(-1)
                    for parent in parents
                }
                predictions = self._predict_node(
                    node, pd.DataFrame(parent_values)
                ).reshape(len(affected_candidates), row_count)
                replayed_values[affected_candidates] = (
                    predictions + residuals[node][affected_candidates]
                )
            replayed_values[:, ~selected] = observed[node][np.newaxis, ~selected]
            counterfactual[node] = replayed_values
        return counterfactual

    def rank_counterfactual(
        self,
        faulty_df: pd.DataFrame,
        incident_start: int,
        normalization: str | None = None,
        calibration: str | None = None,
    ) -> pd.DataFrame:
        selected_normalization = (
            self.normalization if normalization is None else normalization
        )
        rankings = self.rank_counterfactual_options(
            faulty_df, incident_start, (selected_normalization,), calibration
        )
        return rankings[selected_normalization]

    def rank_counterfactual_options(
        self,
        faulty_df: pd.DataFrame,
        incident_start: int,
        normalizations: tuple[str, ...] = ("marginal", "residual"),
        calibration: str | None = None,
    ) -> dict[str, pd.DataFrame]:
        """Rank normalization alternatives from one shared counterfactual replay."""
        selected_calibration = self.calibration if calibration is None else calibration
        variants = self.rank_counterfactual_calibration_options(
            faulty_df,
            incident_start,
            normalizations,
            (selected_calibration,),
        )
        return {
            normalization: variants[(normalization, selected_calibration)]
            for normalization in dict.fromkeys(normalizations)
        }

    def rank_counterfactual_calibration_options(
        self,
        faulty_df: pd.DataFrame,
        incident_start: int,
        normalizations: tuple[str, ...] = ("marginal", "residual"),
        calibrations: tuple[str, ...] = ("none", "healthy_ratio", "healthy_z"),
    ) -> dict[tuple[str, str], pd.DataFrame]:
        """Rank calibration and normalization alternatives from one replay."""
        self._require_fit()
        if not normalizations:
            raise ValueError("At least one normalization option is required.")
        if any(value not in {"marginal", "residual"} for value in normalizations):
            raise ValueError("normalization must be 'marginal' or 'residual'.")
        if not calibrations:
            raise ValueError("At least one calibration option is required.")
        if any(
            value not in {"none", "healthy_ratio", "healthy_z"}
            for value in calibrations
        ):
            raise ValueError(
                "calibration must be 'none', 'healthy_ratio', or 'healthy_z'."
            )
        requested_normalizations = tuple(dict.fromkeys(normalizations))
        requested_calibrations = tuple(dict.fromkeys(calibrations))
        prepared, warning_count = self._prepare_frame(faulty_df)
        selected = self._window(prepared, incident_start).to_numpy()
        inferred_residuals = self._infer_residuals_prepared(prepared)
        if not self.nodes:
            empty = pd.DataFrame(columns=["node", "score"])
            return {
                (normalization, calibration): empty.copy()
                for normalization in requested_normalizations
                for calibration in requested_calibrations
            }
        counterfactual = self._replay_counterfactuals(
            prepared, selected, self.nodes, inferred_residuals
        )
        raw_scores = {
            normalization: self._counterfactual_scores(
                prepared, selected, normalization, counterfactual
            )
            for normalization in requested_normalizations
        }
        rankings: dict[tuple[str, str], pd.DataFrame] = {}
        for selected_normalization, scores in raw_scores.items():
            for selected_calibration in requested_calibrations:
                calibrated_scores = scores.copy()
                if selected_calibration == "healthy_ratio":
                    calibrated_scores = calibrated_scores / np.array(
                        [
                            max(
                                self.healthy_counterfactual_mean[
                                    selected_normalization
                                ][node],
                                np.finfo(float).eps,
                            )
                            for node in self.nodes
                        ]
                    )
                elif selected_calibration == "healthy_z":
                    calibrated_scores = (
                        calibrated_scores
                        - np.array(
                            [
                                self.healthy_counterfactual_mean[
                                    selected_normalization
                                ][node]
                                for node in self.nodes
                            ]
                        )
                    ) / np.array(
                        [
                            self.healthy_counterfactual_std[
                                selected_normalization
                            ][node]
                            for node in self.nodes
                        ]
                    )
                score_data = list(zip(self.nodes, calibrated_scores.tolist()))
                rankings[(selected_normalization, selected_calibration)] = (
                    pd.DataFrame(score_data, columns=["node", "score"])
                    .sort_values("score", ascending=False, ignore_index=True)
                )
                if warning_count:
                    rankings[
                        (selected_normalization, selected_calibration)
                    ].attrs["warning_count"] = warning_count
        return rankings

    def _counterfactual_scores(
        self,
        faulty_df: pd.DataFrame,
        selected: np.ndarray,
        normalization: str,
        counterfactual: dict[str, np.ndarray],
    ) -> np.ndarray:
        counterfactual_values = np.stack(
            [counterfactual[node][:, selected] for node in self.nodes], axis=2
        )
        observed_values = faulty_df.loc[selected, self.nodes].to_numpy()[
            np.newaxis, :, :
        ]
        scale = self.healthy_std if normalization == "marginal" else self.residual_std
        differences = (observed_values - counterfactual_values) / np.array(
            [scale[node] for node in self.nodes]
        )
        # Mean over rows keeps scores comparable for different incident durations.
        return np.mean(np.sum(differences**2, axis=2), axis=1)

    def counterfactual_trace(
        self, faulty_df: pd.DataFrame, incident_start: int, node: str
    ) -> pd.DataFrame:
        """Return the full timeline after intervening on one node in the window."""
        return self._counterfactual_values(faulty_df, incident_start, node)

    def explain_damage(
        self, faulty_df: pd.DataFrame, incident_start: int, candidate: str
    ) -> tuple[pd.DataFrame, str]:
        """Estimate how much each node's observed deviation candidate removal explains."""
        self._require_fit()
        if candidate not in self.graph:
            raise ValueError(f"Unknown candidate node: {candidate}")
        prepared, warning_count = self._prepare_frame(faulty_df)
        selected = self._window(prepared, incident_start).to_numpy()
        inferred = self._infer_residuals_prepared(prepared)
        zeroed = {
            node: values.copy() for node, values in inferred.items()
        }
        for values in zeroed.values():
            values[selected] = 0.0
        healthy_baseline = self._replay_counterfactual(
            prepared, selected, candidate, zeroed
        )
        candidate_removed = self._replay_counterfactual(
            prepared, selected, candidate, inferred
        )
        rows: list[dict[str, Any]] = []
        paths_truncated = False
        for node in self.nodes:
            scale = max(self.healthy_std[node], 1e-6)
            observed = prepared.loc[selected, node].to_numpy()
            baseline = healthy_baseline.loc[selected, node].to_numpy()
            remaining = candidate_removed.loc[selected, node].to_numpy()
            observed_anomaly = float(np.mean(np.abs(observed - baseline)) / scale)
            remaining_anomaly = float(np.mean(np.abs(remaining - baseline)) / scale)
            fraction = (
                float(np.clip(1.0 - remaining_anomaly / observed_anomaly, 0.0, 1.0))
                if observed_anomaly > np.finfo(float).eps
                else 0.0
            )
            if candidate in self.ancestors[node]:
                paths, truncated = self._causal_paths(candidate, node)
                paths_truncated = paths_truncated or truncated
            else:
                paths = [candidate] if node == candidate else []
            rows.append(
                {
                    "node": node,
                    "observed_anomaly": observed_anomaly,
                    "remaining_anomaly": remaining_anomaly,
                    "explained_fraction": fraction,
                    "causal_paths": paths,
                }
            )
        explanation = pd.DataFrame(rows)
        if paths_truncated:
            explanation.attrs["paths_truncated"] = True
        if warning_count:
            explanation.attrs["warning_count"] = warning_count
        impacted = sorted(
            (
                row
                for row in rows
                if row["node"] != candidate and row["causal_paths"]
            ),
            key=lambda row: (
                row["observed_anomaly"] * row["explained_fraction"],
                row["observed_anomaly"],
            ),
            reverse=True,
        )[:3]
        if impacted:
            path_text = "; ".join(
                f"{row['node']} ({', '.join(row['causal_paths'])})"
                for row in impacted
            )
            sentence = (
                f"Removing {candidate}'s inferred noise explains the most downstream "
                f"damage at {path_text}."
            )
        else:
            sentence = (
                f"Removing {candidate}'s inferred noise explains no measurable "
                "downstream damage along the fitted graph."
            )
        return explanation, sentence

    def rank_causes_sequential(
        self,
        faulty_df: pd.DataFrame,
        incident_start: int,
        max_causes: int = 3,
    ) -> list[dict[str, Any]]:
        """Remove leading candidates until little of the anomaly remains."""
        self._require_fit()
        if isinstance(max_causes, bool) or not isinstance(max_causes, int) or max_causes < 1:
            raise ValueError("max_causes must be a positive integer.")
        current, _ = self._prepare_frame(faulty_df)
        selected = self._window(current, incident_start).to_numpy()

        def anomaly_score(frame: pd.DataFrame) -> float:
            return float(
                self._residuals_prepared(frame)
                .iloc[selected]
                .pow(2)
                .sum(axis=1)
                .mean()
            )

        healthy_limit = self.healthy_window_threshold(int(selected.sum()))
        initial_score = anomaly_score(current)
        if initial_score <= healthy_limit:
            return []
        healthy_mean = float(self.healthy_row_scores.mean())
        stop_score = max(
            healthy_limit,
            healthy_mean + _NEGLIGIBLE_EXCESS * (initial_score - healthy_mean),
        )
        remaining_nodes = set(self.nodes)
        results: list[dict[str, Any]] = []
        for _ in range(min(max_causes, len(self.nodes))):
            ranking = self.rank_counterfactual(current, incident_start)
            remaining_ranking = ranking[ranking["node"].isin(remaining_nodes)]
            if remaining_ranking.empty:
                break
            selected_candidate = str(remaining_ranking.iloc[0]["node"])
            current = self._counterfactual_values(
                current, incident_start, selected_candidate
            )
            remaining_score = anomaly_score(current)
            results.append(
                {
                    "node": selected_candidate,
                    "score": float(remaining_ranking.iloc[0]["score"]),
                    "remaining_anomaly_score": remaining_score,
                    "remaining_anomaly_fraction": float(
                        np.clip(remaining_score / initial_score, 0.0, 1.0)
                    ),
                }
            )
            remaining_nodes.remove(selected_candidate)
            if remaining_score <= stop_score:
                break
        return results

    def confidence(self, ranking: pd.DataFrame) -> dict[str, Any]:
        """Summarize top-two separation in calibrated counterfactual scores."""
        if "node" not in ranking or "score" not in ranking or ranking.empty:
            raise ValueError("ranking must contain at least one node and score.")
        if not np.isfinite(ranking["score"].to_numpy(dtype=float)).all():
            raise ValueError("ranking scores must be finite.")
        top = ranking.iloc[0]
        if len(ranking) == 1:
            confidence_value = 1.0
            second_node = None
        else:
            second = ranking.iloc[1]
            top_score = float(top["score"])
            second_score = float(second["score"])
            confidence_value = float(
                np.clip(
                    (top_score - second_score)
                    / max(abs(top_score) + abs(second_score), np.finfo(float).eps),
                    0.0,
                    1.0,
                )
            )
            second_node = str(second["node"])
        ambiguous = confidence_value < self.confidence_ambiguity_threshold
        confidence_bin = (
            "high"
            if confidence_value >= self.confidence_high_threshold
            else (
                "low"
                if ambiguous
                else "medium"
            )
        )
        return {
            "confidence": confidence_value,
            "margin": confidence_value,
            "high_confidence": confidence_value >= self.confidence_high_threshold,
            "ambiguous": ambiguous,
            "confidence_bin": confidence_bin,
            "ambiguous_between": (
                f"{top['node']} and {second_node}" if ambiguous and second_node else None
            ),
        }

    def explain(self, ranking: pd.DataFrame) -> str:
        if ranking.empty:
            raise ValueError("Cannot explain an empty ranking.")
        cause = str(ranking.iloc[0]["node"])
        downstream = sorted(nx.descendants(self.graph, cause))
        if downstream:
            return (
                f"The strongest causal candidate is {cause}; its downstream service "
                f"metrics are {', '.join(downstream)}."
            )
        return f"The strongest causal candidate is {cause}; it has no downstream metrics."
