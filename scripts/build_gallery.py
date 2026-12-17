"""Select one deterministic held-out example from each ranking outcome class."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.baselines import rank_loudest
from src.engine import CausalRCA
from src.simulator import (
    Fault,
    SCENARIO_FAMILIES,
    ServiceSCM,
    make_scenario,
)

CASE_CATEGORIES = {
    "a_loudest_fails_causal_succeeds": "A",
    "b_loudest_succeeds_causal_fails": "B",
    "c_both_fail": "C",
}


def _case_category(loudest: str, counterfactual: str, truth: str) -> str | None:
    if loudest != truth and counterfactual == truth:
        return "a_loudest_fails_causal_succeeds"
    if loudest == truth and counterfactual != truth:
        return "b_loudest_succeeds_causal_fails"
    if loudest != truth and counterfactual != truth:
        return "c_both_fail"
    return None


def build_gallery(output_path: Path | None = None) -> pd.DataFrame:
    """Scan only held-out seeds and save one case per success/failure category."""
    root = Path(__file__).resolve().parents[1]
    target = output_path or root / "results" / "gallery.csv"
    selected: dict[str, dict[str, Any]] = {}

    for family in SCENARIO_FAMILIES:
        scm = ServiceSCM(family)
        normal = scm.sample(2000, np.random.default_rng(7))
        engine = CausalRCA(scm).fit(normal)
        for seed in range(2000, 2500):
            _, faulty, fault = make_scenario(
                seed, fault_start=300, family=family
            )
            if not isinstance(fault, Fault):
                continue
            loudest = str(rank_loudest(normal, faulty, fault.start).iloc[0]["node"])
            counterfactual_ranking = engine.rank_counterfactual(faulty, fault.start)
            counterfactual = str(counterfactual_ranking.iloc[0]["node"])
            category = _case_category(loudest, counterfactual, fault.node)
            if category is None or category in selected:
                continue
            confidence = engine.confidence(counterfactual_ranking)
            selected[category] = {
                "case_id": CASE_CATEGORIES[category],
                "category": category,
                "family": family,
                "seed": seed,
                "fault_node": fault.node,
                "fault_kind": fault.kind,
                "fault_magnitude": fault.magnitude,
                "fault_start": fault.start,
                "fault_parent": fault.parent or "",
                "loudest_top1": loudest,
                "counterfactual_top1": counterfactual,
                "confidence_margin": confidence["margin"],
            }
            if len(selected) == len(CASE_CATEGORIES):
                break
        if len(selected) == len(CASE_CATEGORIES):
            break

    missing = set(CASE_CATEGORIES).difference(selected)
    if missing:
        raise RuntimeError(
            "Could not find held-out gallery examples for: "
            f"{sorted(missing)}. No output file was written."
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame(selected.values()).sort_values(
        "case_id", ignore_index=True
    )
    result.to_csv(target, index=False)
    return result


def main() -> None:
    result = build_gallery()
    print(result.to_string(index=False))
    print(f"\nSaved {len(result)} held-out cases to results/gallery.csv")


if __name__ == "__main__":
    main()
