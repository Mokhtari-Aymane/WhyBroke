"""Statistical incident detection and single-reading anomaly snapshots."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

from .engine import CausalRCA, window_mean_threshold

_VARIANCE_MIN_CONSECUTIVE = 3
RECOMMENDED_HEALTHY_ROWS = 200


def short_baseline_warning(healthy_rows: int) -> str | None:
    """Warn when a healthy baseline is too short for trustworthy thresholds."""
    if healthy_rows >= RECOMMENDED_HEALTHY_ROWS:
        return None
    return (
        f"The healthy baseline has only {healthy_rows} rows. Use at least "
        f"{RECOMMENDED_HEALTHY_ROWS}: shorter baselines often raise false alarms, "
        "so treat any alarm and ranking below as unreliable."
    )


class IncidentDetector:
    """Detect sustained incidents using healthy residual-score calibration."""

    def __init__(
        self,
        engine: CausalRCA,
        start_estimator: str = "cusum_argmax",
        variance_detection: bool = True,
    ) -> None:
        if start_estimator not in {"current", "cusum_argmax"}:
            raise ValueError("start_estimator must be 'current' or 'cusum_argmax'.")
        if not isinstance(variance_detection, bool):
            raise ValueError("variance_detection must be a boolean.")
        self.engine = engine
        self.start_estimator = start_estimator
        self.variance_detection = variance_detection
        self.fitted = False

    def fit(
        self, normal_df: pd.DataFrame, target_false_alarm: float = 0.001
    ) -> "IncidentDetector":
        try:
            target_false_alarm = float(target_false_alarm)
        except (TypeError, ValueError) as error:
            raise ValueError("target_false_alarm must be between 0 and 1.") from error
        if not np.isfinite(target_false_alarm) or not 0 < target_false_alarm < 1:
            raise ValueError("target_false_alarm must be between 0 and 1.")
        if len(normal_df) < 8:
            raise ValueError("At least 8 healthy rows are required.")
        normal_df, self.fit_warning_count = self.engine._prepare_frame(normal_df)
        if not self.engine.fitted:
            self.engine.fit(normal_df)

        calibration_start = int(len(normal_df) * 0.75)
        calibration = normal_df.iloc[calibration_start:]
        if calibration.empty:
            raise ValueError("Healthy data has no held-out calibration rows.")
        healthy_z = self.engine.residuals(calibration)
        healthy_scores = healthy_z.pow(2).sum(axis=1).to_numpy()
        if not np.isfinite(healthy_scores).all():
            raise ValueError("Healthy data produced non-finite anomaly scores.")

        self.target_false_alarm = float(target_false_alarm)
        self.healthy_mean_score = float(np.mean(healthy_scores))
        quantile = 1.0 - self.target_false_alarm
        self.score_threshold = float(
            np.quantile(healthy_scores, quantile, method="higher")
        )
        self.cusum_drift = float(
            np.mean(healthy_scores) + 0.5 * np.std(healthy_scores)
        )
        healthy_cusum, _ = self._cusum(healthy_scores)
        self.cusum_threshold = float(
            np.quantile(healthy_cusum, quantile, method="higher")
        )
        self.cusum_threshold = max(self.cusum_threshold, np.finfo(float).eps)
        self.healthy_log_squared_mean = np.log(
            healthy_z.pow(2).to_numpy() + 1e-12
        ).mean(axis=0)
        healthy_spread_scores = (
            np.log(healthy_z.pow(2).to_numpy() + 1e-12)
            - self.healthy_log_squared_mean
        ).max(axis=1)
        self.variance_score_threshold = float(
            np.quantile(healthy_spread_scores, quantile, method="higher")
        )
        self.variance_cusum_drift = float(
            np.mean(healthy_spread_scores)
            + 0.5 * np.std(healthy_spread_scores)
        )
        healthy_variance_cusum, _ = self._cusum(
            healthy_spread_scores, self.variance_cusum_drift
        )
        self.variance_cusum_threshold = max(
            float(np.quantile(healthy_variance_cusum, quantile, method="higher")),
            np.finfo(float).eps,
        )
        self.node_thresholds = {
            node: float(np.quantile(healthy_z[node].to_numpy() ** 2, 0.99, method="higher"))
            for node in self.engine.nodes
        }
        self.healthy_node_z2 = healthy_z.pow(2)
        self.calibration_rows = len(calibration)
        self.fitted = True
        return self

    def _require_fit(self) -> None:
        if not self.fitted:
            raise RuntimeError("Call fit(normal_df) before detection.")

    def _cusum(
        self, scores: np.ndarray, drift: float | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        values = np.zeros(len(scores), dtype=float)
        starts = np.full(len(scores), -1, dtype=int)
        current_start = -1
        selected_drift = self.cusum_drift if drift is None else drift
        for index, score in enumerate(scores):
            previous = values[index - 1] if index else 0.0
            values[index] = max(0.0, previous + score - selected_drift)
            if values[index] == 0.0:
                current_start = -1
            elif previous == 0.0:
                current_start = index
            starts[index] = current_start
        return values, starts

    def detect(
        self,
        df: pd.DataFrame,
        min_consecutive: int = 5,
        start_estimator: str | None = None,
    ) -> dict[str, Any]:
        self._require_fit()
        selected_estimator = (
            self.start_estimator if start_estimator is None else start_estimator
        )
        if selected_estimator not in {"current", "cusum_argmax"}:
            raise ValueError(
                "start_estimator must be 'current' or 'cusum_argmax'."
            )
        if isinstance(min_consecutive, bool):
            raise ValueError("min_consecutive must be a positive integer.")
        try:
            min_consecutive_int = int(min_consecutive)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("min_consecutive must be a positive integer.") from error
        if min_consecutive_int < 1 or min_consecutive_int != min_consecutive:
            raise ValueError("min_consecutive must be a positive integer.")
        if df.empty:
            raise ValueError("Incident data must contain at least one row.")

        prepared, warning_count = self.engine._prepare_frame(df)
        z_scores = self.engine._residuals_prepared(prepared)
        if not np.isfinite(z_scores.to_numpy()).all():
            raise ValueError("Incident data produced non-finite anomaly scores.")
        scores = z_scores.pow(2).sum(axis=1).to_numpy()
        cusum, cusum_starts = self._cusum(scores)
        node_spread_scores = (
            np.log(z_scores.pow(2).to_numpy() + 1e-12)
            - self.healthy_log_squared_mean
        )
        spread_scores = node_spread_scores.max(axis=1)
        spread_cusum, spread_cusum_starts = self._cusum(
            spread_scores, self.variance_cusum_drift
        )
        consecutive = 0
        spread_run = 0
        spread_run_node = -1
        abnormal_start: int | None = None
        alarm_index: int | None = None
        detected_by_variance = False
        for index, score in enumerate(scores):
            if score > self.score_threshold:
                if consecutive == 0:
                    abnormal_start = index
                consecutive += 1
            else:
                consecutive = 0
                abnormal_start = None
            base_alarm = (
                consecutive >= min_consecutive_int
                and cusum[index] >= self.cusum_threshold
            )
            spread_node = int(np.argmax(node_spread_scores[index]))
            if spread_scores[index] > self.variance_score_threshold:
                spread_run = spread_run + 1 if spread_node == spread_run_node else 1
                spread_run_node = spread_node
            else:
                spread_run = 0
                spread_run_node = -1
            variance_alarm = (
                self.variance_detection
                and spread_cusum[index] >= self.variance_cusum_threshold
                and spread_run >= _VARIANCE_MIN_CONSECUTIVE
            )
            if base_alarm or variance_alarm:
                alarm_index = index
                detected_by_variance = variance_alarm and not base_alarm
                break

        time_values = (
            prepared["t"].to_numpy()
            if "t" in prepared
            else np.arange(len(prepared), dtype=int)
        )
        if alarm_index is None:
            return {
                "has_incident": False,
                "incident_start": None,
                "alarm_time": None,
                "severity": 0.0,
                "affected_nodes": [],
                "first_change_time": {},
                "node_mean_z2": {},
                "score_threshold": self.score_threshold,
                "confidence_note": self._confidence_note(),
                "warning_count": warning_count,
            }

        if detected_by_variance:
            segment_start = int(spread_cusum_starts[alarm_index])
            if segment_start < 0:
                segment_start = 0
            reversed_deviations = (
                spread_scores[segment_start : alarm_index + 1][::-1]
                - self.variance_cusum_drift
            )
            reverse_cumulative = np.cumsum(reversed_deviations)
            change_index = alarm_index - int(np.argmax(reverse_cumulative))
        elif selected_estimator == "current":
            change_index = alarm_index
            while change_index > 0 and cusum[change_index - 1] > 0:
                change_index -= 1
            if abnormal_start is not None:
                change_index = max(change_index, abnormal_start)
        else:
            segment_start = int(cusum_starts[alarm_index])
            if segment_start < 0:
                segment_start = 0
            reversed_deviations = (
                scores[segment_start : alarm_index + 1][::-1]
                - self.healthy_mean_score
            )
            reverse_cumulative = np.cumsum(reversed_deviations)
            change_index = alarm_index - int(np.argmax(reverse_cumulative))

        incident_scores = scores[change_index:]
        node_mean_z2 = {
            node: float((z_scores[node].to_numpy()[change_index:] ** 2).mean())
            for node in self.engine.nodes
        }
        affected = [
            node
            for node in self.engine.nodes
            if node_mean_z2[node]
            > window_mean_threshold(
                self.healthy_node_z2[node].to_numpy(), len(incident_scores)
            )
        ]
        first_change_time: dict[str, Any] = {}
        for node in affected:
            node_z2 = z_scores[node].to_numpy() ** 2
            first_index = next(
                (
                    index
                    for index in range(change_index, len(node_z2))
                    if node_z2[index] > self.node_thresholds[node]
                ),
                change_index,
            )
            first_change_time[node] = self._as_python_value(time_values[first_index])
        affected.sort(
            key=lambda node: (
                first_change_time[node],
                self.engine.nodes.index(node),
            )
        )
        threshold = max(self.score_threshold, np.finfo(float).eps)
        return {
            "has_incident": True,
            "incident_start": self._as_python_value(time_values[change_index]),
            "alarm_time": self._as_python_value(time_values[alarm_index]),
            "severity": float(incident_scores.mean() / threshold),
            "affected_nodes": affected,
            "first_change_time": first_change_time,
            "node_mean_z2": node_mean_z2,
            "score_threshold": self.score_threshold,
            "warning_count": warning_count,
            "cusum_statistic": float(cusum[alarm_index]),
            "variance_statistic": (
                float(spread_cusum[alarm_index]) if detected_by_variance else None
            ),
            "confidence_note": self._confidence_note(),
        }

    def diagnose(self, df: pd.DataFrame) -> dict[str, Any]:
        result = self.detect(df)
        if not result["has_incident"]:
            return {
                **result,
                "ranking": None,
                "explanation": "No incident was detected in this window.",
            }
        ranking = self.engine.rank_counterfactual(df, result["incident_start"])
        return {
            **result,
            "ranking": ranking,
            "explanation": self.engine.explain(ranking),
        }

    def snapshot_scores(self, row_dict: Mapping[str, Any]) -> dict[str, Any]:
        self._require_fit()
        missing = set(self.engine.nodes).difference(row_dict)
        if missing:
            raise ValueError(f"Snapshot is missing metrics: {sorted(missing)}")
        values: dict[str, float] = {}
        warning_count = 0
        for node in self.engine.nodes:
            try:
                value = float(row_dict[node])
            except (TypeError, ValueError) as error:
                raise ValueError(f"Snapshot metric {node!r} must be numeric.") from error
            if np.isinf(value):
                raise ValueError(f"Snapshot metric {node!r} must be finite.")
            if np.isnan(value):
                warning_count += 1
                value = self.engine.healthy_mean[node]
            values[node] = value
        snapshot, interpolation_warnings = self.engine._prepare_frame(
            pd.DataFrame([{"t": 0, **values}])
        )
        warning_count += interpolation_warnings
        residuals = self.engine.residuals(snapshot).iloc[0]
        affected = [
            node
            for node in self.engine.nodes
            if residuals[node] ** 2 > self.node_thresholds[node]
        ]
        z_scores = pd.DataFrame(
            {"node": list(self.engine.nodes), "z": [residuals[node] for node in self.engine.nodes]}
        )
        ranking = self.engine.rank_local(snapshot, 0)
        return {
            "z_scores": z_scores,
            "ranking": ranking,
            "has_anomaly": bool(affected),
            "affected_nodes": affected,
            "confidence_note": (
                "A single reading provides less evidence than a time window and "
                "cannot establish when a change began."
            ),
            "warning_count": warning_count,
        }

    def _confidence_note(self) -> str:
        resolution = ""
        if self.target_false_alarm < 1.0 / self.calibration_rows:
            resolution = (
                f" That many rows cannot resolve rates below 1 in "
                f"{self.calibration_rows}, so the highest healthy score is the "
                "threshold and lower targets change nothing."
            )
        return (
            f"Heuristic alarm calibrated on {self.calibration_rows} held-out healthy "
            "rows. It assumes a representative, roughly stable baseline and a correct "
            f"dependency graph; subtle faults may be missed.{resolution}"
        )

    @staticmethod
    def _as_python_value(value: Any) -> Any:
        return value.item() if isinstance(value, np.generic) else value
