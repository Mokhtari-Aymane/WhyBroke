"""Deterministic structural causal simulator for a web service."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Literal

import networkx as nx
import numpy as np
import pandas as pd

NODES = ("traffic", "gateway", "auth", "api", "cache", "queue", "worker", "db")
ROOT_NODES = {"traffic"}
SCENARIO_FAMILIES = (
    "standard",
    "subtle",
    "amplified",
    "subtle_amplified",
    "autocorrelated",
    "latent_confounder",
    "mechanism_shift",
    "double_fault",
    "dropouts",
)
NOISE_STD = {
    "traffic": 1.0,
    "gateway": 0.35,
    "auth": 0.35,
    "api": 0.40,
    "cache": 0.35,
    "queue": 0.35,
    "worker": 0.35,
    "db": 0.35,
}
EDGES = (
    ("traffic", "gateway", 0.90, "linear"),
    ("gateway", "auth", 0.80, "linear"),
    ("gateway", "api", 0.80, "relu"),
    ("api", "cache", 0.70, "tanh"),
    ("api", "queue", 0.70, "linear"),
    ("queue", "worker", 0.80, "relu"),
    ("auth", "db", 0.50, "linear"),
    ("api", "db", 0.40, "relu"),
    ("cache", "db", -0.50, "tanh"),
    ("worker", "db", 0.50, "linear"),
)


@dataclass(frozen=True)
class Fault:
    """Intervene on noise or an edge; mechanism_shift labels the child as cause."""

    node: str
    kind: Literal["shift", "variance", "mechanism_shift"]
    magnitude: float
    start: int
    parent: str | None = None

    def to_dict(self) -> dict[str, str | float | int | None]:
        values = asdict(self)
        if self.parent is None:
            values.pop("parent")
        return values


@dataclass(frozen=True)
class FaultSet:
    """Ground truth for incidents with multiple simultaneous faults."""

    faults: tuple[Fault, ...]

    def __post_init__(self) -> None:
        if len(self.faults) < 2:
            raise ValueError("A FaultSet must contain at least two faults.")
        if len({fault.node for fault in self.faults}) != len(self.faults):
            raise ValueError("FaultSet faults must target different nodes.")
        if len({fault.start for fault in self.faults}) != len(self.faults):
            raise ValueError("FaultSet faults must have different start times.")

    @property
    def nodes(self) -> tuple[str, ...]:
        return tuple(fault.node for fault in self.faults)

    def to_dict(self) -> dict[str, list[dict[str, str | float | int | None]]]:
        return {"faults": [fault.to_dict() for fault in self.faults]}


GroundTruth = Fault | FaultSet


def _shape(value: np.ndarray, name: str) -> np.ndarray:
    if name == "linear":
        return value
    if name == "relu":
        return np.maximum(value, 0.0)
    if name == "tanh":
        return np.tanh(value)
    raise ValueError(f"Unknown edge shape: {name}")


def random_fault(
    rng: np.random.Generator, start: int, family: str = "standard"
) -> GroundTruth:
    """Sample a fault using only the supplied random generator."""
    if family == "double_fault":
        first = _random_noise_fault(rng, start, "standard")
        second_start = start + int(rng.integers(50, 151))
        second = _random_noise_fault(
            rng, second_start, "standard", excluded_nodes={first.node}
        )
        return FaultSet((first, second))
    if family == "mechanism_shift":
        parent, node, _, _ = EDGES[int(rng.integers(len(EDGES)))]
        if rng.random() < 0.5:
            factor = float(rng.uniform(0.0, 0.3))
        else:
            factor = float(rng.uniform(2.0, 3.0))
        return Fault(node, "mechanism_shift", factor, start, parent)
    return _random_noise_fault(rng, start, family)


def _random_noise_fault(
    rng: np.random.Generator,
    start: int,
    family: str,
    excluded_nodes: set[str] | None = None,
) -> Fault:
    candidates = [node for node in NODES if node not in (excluded_nodes or set())]
    node = str(rng.choice(candidates))
    if rng.random() < 0.5:
        if family in {"subtle", "subtle_amplified"}:
            magnitude = float(
                rng.uniform(0.8, 1.6) * rng.choice((-1.0, 1.0))
            )
            return Fault(node, "shift", magnitude, start)
        magnitude = float(rng.uniform(2.0, 4.0) * rng.choice((-1.0, 1.0)))
        return Fault(node, "shift", magnitude, start)
    if family in {"subtle", "subtle_amplified"}:
        return Fault(node, "variance", float(rng.uniform(1.5, 2.5)), start)
    return Fault(node, "variance", float(rng.uniform(3.0, 6.0)), start)


class ServiceSCM:
    """Structural causal model whose edge functions are explicit and inspectable."""

    def __init__(self, family: str = "standard") -> None:
        if family not in SCENARIO_FAMILIES:
            raise ValueError(
                f"Unknown scenario family {family!r}; expected one of "
                f"{SCENARIO_FAMILIES}."
            )
        self.family = family
        self.autocorrelation = 0.7 if family == "autocorrelated" else 0.0
        self.confounder_nodes = (
            {"auth", "worker"} if family == "latent_confounder" else set()
        )
        self.confounder_strength = 0.6
        self.measurement_noise_std = 0.1 if family == "dropouts" else 0.0
        self.dropout_rate = 0.05 if family == "dropouts" else 0.0
        self.graph = nx.DiGraph()
        self.graph.add_nodes_from(NODES)
        amplify = family in {"amplified", "subtle_amplified"}
        for parent, child, weight, shape in EDGES:
            adjusted_weight = (
                weight * 1.8 if amplify and parent not in ROOT_NODES else weight
            )
            self.graph.add_edge(
                parent, child, weight=adjusted_weight, shape=shape
            )
        self.noise_std = {
            node: (
                0.15 if amplify and node not in ROOT_NODES else NOISE_STD[node]
            )
            for node in NODES
        }
        if not nx.is_directed_acyclic_graph(self.graph):
            raise AssertionError("The service graph must be a DAG.")
        self.order = tuple(nx.topological_sort(self.graph))
        self.nodes = tuple(self.graph.nodes)

    def parents(self, node: str) -> tuple[str, ...]:
        return tuple(self.graph.predecessors(node))

    def descendants(self, node: str) -> tuple[str, ...]:
        return tuple(nx.descendants(self.graph, node))

    def sample(
        self,
        n: int,
        rng: np.random.Generator,
        fault: GroundTruth | None = None,
    ) -> pd.DataFrame:
        if n < 1:
            raise ValueError("n must be positive.")
        faults = () if fault is None else (
            fault.faults if isinstance(fault, FaultSet) else (fault,)
        )
        for selected_fault in faults:
            if selected_fault.node not in self.graph:
                raise ValueError(f"Unknown fault node: {selected_fault.node}")
            if selected_fault.kind == "mechanism_shift" and (
                selected_fault.parent is None
                or not self.graph.has_edge(selected_fault.parent, selected_fault.node)
            ):
                raise ValueError(
                    "A mechanism-shift fault must identify an existing parent edge."
                )
        values: dict[str, np.ndarray] = {}
        t = np.arange(n)
        confounder = (
            rng.normal(0.0, 1.0, size=n)
            if self.confounder_nodes
            else np.zeros(n)
        )
        for node in self.order:
            std = self.noise_std[node]
            innovations = rng.normal(0.0, std, size=n)
            if self.autocorrelation:
                noise = np.empty(n, dtype=float)
                noise[0] = innovations[0]
                innovation_scale = np.sqrt(1.0 - self.autocorrelation**2)
                for index in range(1, n):
                    noise[index] = (
                        self.autocorrelation * noise[index - 1]
                        + innovation_scale * innovations[index]
                    )
            else:
                noise = innovations
            if node in self.confounder_nodes:
                noise = noise + self.confounder_strength * confounder
            for selected_fault in faults:
                if selected_fault.node != node:
                    continue
                active = t >= selected_fault.start
                if selected_fault.kind == "variance":
                    noise[active] *= selected_fault.magnitude
                elif selected_fault.kind == "shift":
                    noise = noise + active * selected_fault.magnitude
            result = noise
            for parent in self.parents(node):
                attributes = self.graph.edges[parent, node]
                weight = attributes["weight"]
                for selected_fault in faults:
                    if (
                        selected_fault.kind == "mechanism_shift"
                        and selected_fault.parent == parent
                        and selected_fault.node == node
                    ):
                        weight = np.where(
                            t >= selected_fault.start,
                            weight * selected_fault.magnitude,
                            weight,
                        )
                result = result + attributes["weight"] * _shape(
                    values[parent], attributes["shape"]
                )
                if any(
                    selected_fault.kind == "mechanism_shift"
                    and selected_fault.parent == parent
                    and selected_fault.node == node
                    for selected_fault in faults
                ):
                    result = result + (weight - attributes["weight"]) * _shape(
                        values[parent], attributes["shape"]
                    )
            values[node] = result
        if self.measurement_noise_std:
            values = {
                node: value + rng.normal(0.0, self.measurement_noise_std, size=n)
                for node, value in values.items()
            }
        frame = pd.DataFrame({"t": t, **values})
        if self.dropout_rate:
            observed = frame.loc[:, self.nodes].to_numpy(copy=True)
            missing = rng.random(observed.shape) < self.dropout_rate
            observed[missing] = np.nan
            frame.loc[:, self.nodes] = observed
        return frame


def make_scenario(
    seed: int,
    n_normal: int = 2000,
    n_fault: int = 600,
    fault_start: int = 300,
    fault: GroundTruth | None = None,
    family: str = "standard",
) -> tuple[pd.DataFrame, pd.DataFrame, GroundTruth]:
    """Return healthy history, incident observations, and incident ground truth."""
    if family not in SCENARIO_FAMILIES:
        raise ValueError(
            f"Unknown scenario family {family!r}; expected one of "
            f"{SCENARIO_FAMILIES}."
        )
    rng = np.random.default_rng(seed)
    if family == "double_fault" and isinstance(fault, Fault):
        second = _random_noise_fault(
            rng,
            fault.start + int(rng.integers(50, 151)),
            "standard",
            excluded_nodes={fault.node},
        )
        selected_fault: GroundTruth = FaultSet((fault, second))
    elif family == "double_fault" and fault is not None:
        if not isinstance(fault, FaultSet):
            raise TypeError("double_fault ground truth must be a Fault or FaultSet.")
        selected_fault = fault
    elif isinstance(fault, FaultSet):
        raise TypeError("FaultSet ground truth is only supported by double_fault.")
    else:
        selected_fault = fault if fault is not None else random_fault(
            rng, fault_start, family
        )
    scm = ServiceSCM(family=family)
    normal_df = scm.sample(n_normal, rng)
    faulty_df = scm.sample(n_fault, rng, selected_fault)
    return normal_df, faulty_df, selected_fault


def main() -> None:
    """Write the reproducible example data and print its before/after summary."""
    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    example_fault = Fault("api", "shift", 3.0, 300)
    normal, faulty, fault = make_scenario(7, fault=example_fault)
    normal.to_csv(data_dir / "normal.csv", index=False)
    faulty.to_csv(data_dir / "faulty_example.csv", index=False)
    (data_dir / "ground_truth.json").write_text(
        json.dumps(fault.to_dict(), indent=2), encoding="utf-8"
    )
    before = normal[list(NODES)].mean()
    after = faulty.loc[faulty["t"] >= fault.start, list(NODES)].mean()
    print(f"Example fault: {fault}")
    print("Mean metric before vs after incident start:")
    for node in NODES:
        print(f"  {node:8s} {before[node]:8.3f} -> {after[node]:8.3f}")


if __name__ == "__main__":
    main()
