from io import StringIO

import pandas as pd
import pytest

from src.io_utils import load_metrics_csv, validate_metrics_frame
from src.simulator import NODES


def test_metrics_validation_generates_time_and_forward_fills_missing_values() -> None:
    frame = pd.DataFrame({node: [1.0, None, 3.0] for node in NODES})

    result, messages = validate_metrics_frame(frame, NODES, "incident")

    assert result["t"].tolist() == [0, 1, 2]
    assert result["traffic"].tolist() == [1.0, 1.0, 3.0]
    assert any("generated row numbers" in message for message in messages)
    assert any("forward-filled" in message for message in messages)


def test_load_metrics_csv_reads_and_validates_user_content() -> None:
    source = StringIO(",".join(NODES) + "\n" + ",".join(["0.0"] * len(NODES)))

    frame, messages = load_metrics_csv(source, NODES, "uploaded file")

    assert frame["t"].tolist() == [0]
    assert len(frame) == 1
    assert any("generated row numbers" in message for message in messages)


def test_metrics_validation_reports_missing_required_nodes() -> None:
    frame = pd.DataFrame({node: [0.0] for node in NODES[:-1]})

    with pytest.raises(ValueError, match="missing required metric columns"):
        validate_metrics_frame(frame, NODES, "incident")


def test_metrics_validation_rejects_non_numeric_and_leading_missing_values() -> None:
    non_numeric = pd.DataFrame(
        {node: [0.0, "bad" if node == "api" else 1.0] for node in NODES}
    )
    with pytest.raises(ValueError, match="non-numeric"):
        validate_metrics_frame(non_numeric, NODES)

    leading_missing = pd.DataFrame({node: [None, 1.0] for node in NODES})
    with pytest.raises(ValueError, match="leading missing values"):
        validate_metrics_frame(leading_missing, NODES)
