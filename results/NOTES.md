# Evaluation notes

## Protocol and guardrails

- Ranking/detection development seeds: 5000-5499 per family.
- Final held-out seeds: 2000-2499 per family, 500 scenarios each.
- Ranking calibration and detector fitting use healthy data only. Fault labels are
  used only by the benchmark after predictions to calculate metrics and to select
  development confidence bands.
- Healthy detector false-alarm checks use 300 held-out healthy windows per family;
  graph robustness uses 200 scenarios per variant.
- The primary graph is known. Discovered graphs use a supplied causal order.
- All results are deterministic simulations, not production estimates.

## Held-out ranking

The family/method top-1, top-3, MRR, and double-fault metrics are in
`benchmark_by_family.csv`. Counterfactual top-1 is 1.000 on standard, subtle,
autocorrelated, latent-confounder, double-fault, and dropout; 0.964 on
mechanism-shift; 0.916 on subtle-amplified; and 0.850 on amplified.

There is no uniform winner. The upstream baseline leads amplified at 0.860; causal
local leads subtle-amplified at 0.948; counterfactual leads mechanism-shift at 0.964.
For double faults, counterfactual gets both causes in its top two in 0.974 of
scenarios (causal local 0.978). `failure_pairs.csv` lists frequent confusions.

The nine-family development ranking-method comparison is in
`ablation_hardening_development.csv`. The original four-family calibration ablation
on development seeds selected healthy-only calibration with residual/per-row
scoring; mean top-1 there was 0.935 versus 0.480 for the previous default. Confidence
margins selected on development seeds give held-out top-1 of 0.924 low, 0.989
medium, and 1.000 high. See
`confidence_thresholds_development.csv` and `confidence_reliability.csv`.

## Detection

The family-wise held-out metrics are in `detection_by_family.csv`. Timely detection
ranges from 0.106 for mechanism shifts and 0.282 for subtle to 0.998 for double
faults. There were no early alarms and no false alarms among 300 held-out healthy
windows for each family at the nominal 0.1% target. Timing errors and root-cause
metrics are conditional on timely detections.

The spread CUSUM was added after the development-only four-family experiment showed
variance-fault detection rising from 48.1% to 92.5%, shift detection from 92.3% to
96.1%, and 0/300 false alarms on healthy development windows. This does not imply
that subtle or mechanism-shift detection is solved. The broader held-out detection
results are in `detection_by_family.csv`.

## Graph robustness

`robustness.csv` reports 200 scenarios for each graph variant on standard and
subtle-amplified. Standard counterfactual top-1 is 1.000 for learned and all
perturbed graphs. Subtle-amplified ranges from 0.805 to 0.895 top-1; the learned
graph result is 0.895.

## Interpretation and limitations

The detector can miss cases even when ranking quality is high conditional on
detection. A known/ordered graph is an assumption, not causal proof. The
latent-confounder family covers one stylized hidden common cause and does not
represent arbitrary confounding. The simulator is controlled and synthetic; these
numbers are not estimates of production accuracy or false-alarm rates. Counterfactual
rankings are hypotheses, not remediation recommendations.
