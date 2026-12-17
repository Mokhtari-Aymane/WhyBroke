# Development findings

The ablation uses only development seeds 5000-5499 (500 scenarios per family).
The selected default is `normalization="marginal", mechanism="linear_gb"`.
With marginal normalization, `linear_gb` improves top-1 over `gb` in every family:
standard 0.908 to 0.914, subtle 0.398 to 0.402, amplified 0.374 to 0.382, and
subtle-amplified 0.218 to 0.220. It does not reduce standard-family top-1.

Residual normalization was not selected. With `gb`, standard top-1 falls from 0.908
to 0.838. With `linear_gb`, it falls from 0.914 to 0.888, a 2.6 percentage-point
drop that exceeds the allowed 2-point regression. See `ablation.csv` for every
combination and family.

Failure inspection on development seeds 5000-5099 showed frequent false attribution
to `traffic` when the true fault was a downstream shift or variance change, most
often in the subtle and amplified families. For this subset, counterfactual top-1
for variance faults was 9.1% in both amplified families and 18.2% in subtle; standard
variance-fault top-1 was 79.5%. The ranking removes a candidate's inferred noise and
measures the propagated metric differences, so an ordinary but large traffic
residual can outweigh a subtle downstream fault. This is a limitation of the score,
not evidence that the simulator's fault labels belong in the engine; no ground-truth
information was added to fitting or ranking, and no corrective heuristic was added
without development evidence that it generalizes.

Counterfactual replay now skips predictions for candidate interventions that cannot
affect a given node in the DAG, reusing the observed values for those paths. The
individual-trace equivalence test passes. This reduces redundant prediction work
without changing the intervention or score definition.

## Detection change-point findings

The start-estimator comparison also uses development seeds 5000-5499 (500 per
family). The `cusum_argmax` estimator leaves alarm decisions unchanged and reduces
timely-detection start-time MAE from 39.88 to 1.62 in standard, 122.96 to 1.08 in
subtle, 23.12 to 2.64 in amplified, and 8.90 to 3.18 in subtle-amplified. Its
development timely detection rates were unchanged at 71.0%, 9.8%, 62.8%, and 45.0%.
There were no early alarms among these development cases. The new estimator is the
default; `current` remains available for comparison.

On the separate held-out standard evaluation (300 faulty and 300 healthy windows),
205 faults were detected at or after their start (68.3%), 95 were missed, and none
alarmed early. Start-time MAE among timely detections was 1.65 steps; mean
confirmation delay was 42.67 steps. Root-cause top-1 was 98.5% among those 205
detections. There were 0/300 alarms on healthy windows at a nominal 0.1% target.
Detection was substantially better for shifts (139/148, 93.9%) than for variance
faults (66/152, 43.4%); by magnitude bin it ranged from 49.1% to 91.3%. These are
fixed-seed simulated results, not a guarantee of real-world false-alarm behavior.

## Held-out family findings

On the 500-case-per-family held-out evaluation, causal local top-1 was 1.000 in
standard and subtle, 0.828 in amplified, and 0.926 in subtle-amplified. The
most-upstream baseline was better in amplified (0.862 versus 0.828), and
counterfactual top-1 was 0.430, 0.416, and 0.220 in the three non-standard families.
Frequent counterfactual errors still select `traffic` for downstream causes: for
example auth-to-traffic occurred 77 times in subtle, 72 in amplified, and 78 in
subtle-amplified; see `failure_pairs.csv` for all reported pairs. This shows the
selected mechanism is not a general fix for counterfactual attribution.
