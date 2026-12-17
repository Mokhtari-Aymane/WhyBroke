"""Run the planted example and print causal rankings and explanation."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.engine import CausalRCA
from src.simulator import Fault, ServiceSCM, make_scenario


def main() -> None:
    normal, faulty, fault = make_scenario(
        7, fault=Fault("api", "shift", 3.0, 300)
    )
    engine = CausalRCA(ServiceSCM()).fit(normal)
    print(f"Ground truth: {fault}")
    print("\nLocal causal residual ranking:")
    print(engine.rank_local(faulty, fault.start).to_string(index=False))
    counterfactual = engine.rank_counterfactual(faulty, fault.start)
    print("\nCounterfactual causal ranking:")
    print(counterfactual.to_string(index=False))
    print("\n" + engine.explain(counterfactual))


if __name__ == "__main__":
    main()
