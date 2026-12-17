"""CSV loading and validation helpers for metric time series."""

from __future__ import annotations

from pathlib import Path
from typing import IO, Any, Sequence

import numpy as np
import pandas as pd


def load_metrics_csv(
    source: str | Path | IO[Any],
    required_nodes: Sequence[str],
    label: str = "CSV",
) -> tuple[pd.DataFrame, list[str]]:
    """Load a user CSV and return the validated frame plus user-facing warnings."""
    try:
        if hasattr(source, "seek"):
            source.seek(0)
        frame = pd.read_csv(source)
    except (OSError, UnicodeDecodeError, pd.errors.ParserError, ValueError) as error:
        raise ValueError(f"{label}: could not read CSV: {error}") from error
    return validate_metrics_frame(frame, required_nodes, label)


def validate_metrics_frame(
    frame: pd.DataFrame,
    required_nodes: Sequence[str],
    label: str = "CSV",
) -> tuple[pd.DataFrame, list[str]]:
    """Validate numeric service metrics, generating time and forward-filling gaps."""
    if frame.empty:
        raise ValueError(f"{label}: the CSV contains no data rows.")
    if frame.columns.duplicated().any():
        raise ValueError(f"{label}: column names must be unique.")

    missing = sorted(set(required_nodes).difference(frame.columns))
    if missing:
        raise ValueError(f"{label}: missing required metric columns: {missing}")

    result = frame.copy()
    warnings: list[str] = []
    if "t" not in result.columns:
        result.insert(0, "t", np.arange(len(result), dtype=int))
        warnings.append(f"{label}: no 't' column; generated row numbers as time.")

    for column in result.columns:
        original = result[column]
        converted = pd.to_numeric(original, errors="coerce")
        invalid = original.notna() & converted.isna()
        if invalid.any():
            raise ValueError(f"{label}: column {column!r} contains non-numeric values.")
        if not np.isfinite(converted.dropna().to_numpy(dtype=float)).all():
            raise ValueError(f"{label}: column {column!r} contains non-finite values.")
        result[column] = converted

    if result["t"].isna().any() or not np.isfinite(result["t"].to_numpy()).all():
        raise ValueError(f"{label}: 't' must contain finite numeric values.")
    if len(result) > 1 and (result["t"].diff().iloc[1:] <= 0).any():
        raise ValueError(f"{label}: 't' values must be strictly increasing.")

    metric_columns = [column for column in result.columns if column != "t"]
    missing_values = result[metric_columns].isna()
    if missing_values.any().any():
        affected = sorted(
            column for column in metric_columns if missing_values[column].any()
        )
        result[metric_columns] = result[metric_columns].ffill()
        if result[metric_columns].isna().any().any():
            leading = sorted(
                column for column in metric_columns if result[column].isna().any()
            )
            raise ValueError(
                f"{label}: leading missing values cannot be forward-filled in {leading}."
            )
        warnings.append(
            f"{label}: forward-filled missing values in metric columns {affected}."
        )
    return result, warnings
