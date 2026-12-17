import pandas as pd

from scripts.build_samples import build_samples
from src.simulator import NODES


def test_sample_builder_creates_uploadable_csvs(tmp_path) -> None:
    paths = build_samples(tmp_path)

    assert {path.name for path in paths} == {
        "healthy.csv",
        "incident.csv",
        "edges.csv",
        "order.csv",
    }
    healthy = pd.read_csv(tmp_path / "healthy.csv")
    incident = pd.read_csv(tmp_path / "incident.csv")
    edges = pd.read_csv(tmp_path / "edges.csv")

    assert set(healthy.columns) == {"t", *NODES}
    assert set(incident.columns) == {"t", *NODES}
    assert list(edges.columns) == ["parent", "child"]
    assert len(healthy) >= 8
    assert len(incident) > 0
