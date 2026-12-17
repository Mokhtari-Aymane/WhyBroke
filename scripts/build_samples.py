"""Generate local sample CSVs for the Your data page."""

from __future__ import annotations

from pathlib import Path
import sys

import networkx as nx
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.simulator import Fault, ServiceSCM, make_scenario


def build_samples(output_dir: Path | None = None) -> list[Path]:
    root = Path(__file__).resolve().parents[1]
    target = output_dir or root / "data" / "samples"
    target.mkdir(parents=True, exist_ok=True)

    healthy, incident, _ = make_scenario(
        7,
        fault=Fault("api", "shift", 3.0, 300),
    )
    graph = ServiceSCM().graph
    order = tuple(nx.topological_sort(graph))
    frames = {
        "healthy.csv": healthy,
        "incident.csv": incident,
        "edges.csv": pd.DataFrame(list(graph.edges), columns=["parent", "child"]),
        "order.csv": pd.DataFrame(
            {"position": range(1, len(order) + 1), "node": order}
        ),
    }
    paths: list[Path] = []
    for filename, frame in frames.items():
        path = target / filename
        frame.to_csv(path, index=False)
        paths.append(path)
    return paths


def main() -> None:
    paths = build_samples()
    print("Wrote sample inputs:")
    for path in paths:
        print(f"  {path.relative_to(Path(__file__).resolve().parents[1])}")


if __name__ == "__main__":
    main()
