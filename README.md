# WhyBroke

WhyBroke is a deterministic Python incident detector and causal root-cause analysis
demo for simulated software-service metrics. It calibrates detection from healthy
history, estimates incident start times, ranks likely causes, and compares observed
metrics with counterfactual replays.

## Design

The app uses a light **field report** direction: warm paper (`#F4F1EA`), ink
(`#1B1B1A`), muted text (`#6B675F`), hairline rules (`#D9D3C7`), vermilion
incident/blame marks (`#D6402B`), and slate-blue healthy/reference data
(`#2F5D7C`). Display, body, and data stacks prefer Georgia/Source Serif 4,
IBM Plex Sans/Segoe UI, and IBM Plex Mono/Consolas respectively, with safe local
fallbacks; no web font or external service is needed at runtime.
Slate is limited to healthy/reference views; incident and benchmark views use
vermilion with ink neutrals rather than combining the two signal colors.

Body text is at least 16 px and captions at least 14 px. Ink (15.28:1), muted
text (4.99:1), high-contrast vermilion text (`#B12F20`, 5.65:1), and slate
(6.25:1) on paper exceed 4.5:1 contrast.
The vermilion fill is reserved for non-text incident/blame marks; labels use the
darker same-hue text shade. A qualitative protanopia/deuteranopia check is
reinforced with direct labels, marker outlines and size, open-versus-filled
benchmark dots, and solid-versus-dashed counterfactual lines, so color is never
the only signal.

To capture all pages at a 1920x1080 viewport, install Playwright and run
`python scripts/screenshots.py`. The script uses an installed Chrome or Edge when
available and writes ignored captures to `screenshots/`.

## Architecture

```mermaid
flowchart LR
    A[Healthy service metrics] --> B[Fit node mechanisms]
    G[Service dependency DAG] --> B
    A --> V[Healthy validation windows]
    V --> K[Candidate-specific score baselines]
    B --> C[Infer node residuals]
    I[Incident metrics] --> C
    C --> D[Remove candidate residual]
    D --> E[Replay the DAG]
    E --> R[Mean per-row counterfactual damage]
    R --> F[Calibrated counterfactual ranking]
    K --> F
    C --> L[Causal local residual ranking]
    F --> H[Investigation and benchmark UI]
    L --> H
```

`src/simulator.py` defines nine scenario families. The additions include AR(1) noise
(`rho=0.7`), a hidden common cause of non-adjacent `auth` and `worker`, edge-weight
mechanism shifts, two staggered faults, and standard faults with 5% missing values
and 0.1 measurement noise. For an edge mechanism shift, the labeled cause is the
child whose incoming edge changed.

`src/engine.py` fits healthy node mechanisms and provides causal-local and calibrated
counterfactual rankings, damage explanations, sequential cause removal, and
confidence estimates. Missing values are linearly interpolated and then forward/back
filled; warning counts are exposed. Healthy counterfactual baselines use only the last
25% of healthy history. Both incident and baseline scores are averaged per row, so
their scale does not grow with window length. Causal local asks which node is abnormal
given its parents; calibrated counterfactual asks which node best explains downstream
damage. They are complementary. `src/detection.py` calibrates residual and spread
CUSUMs from healthy history; use at least 200 healthy rows, because shorter baselines
often raise false alarms. Graph discovery standardizes each metric and uses LassoCV
when an order is supplied, so the result does not depend on metric units.
Counterfactual baselines use overlapping 300-row windows at stride 50 from the last
25% of healthy history; both baseline and incident scores are per-row means.

## Live demo (run locally)

This repository does not include a hosted public URL. From the project root, install
the compatible requirements if needed, start Streamlit, and open the local address:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app\streamlit_app.py
```

Open [http://localhost:8501](http://localhost:8501), then choose **Guided demo** for
the six-step walkthrough or **Benchmark** for the measured tables. The app creates
small healthy defaults in memory and does not require generated `data/*.csv` files.
If benchmark outputs are absent, that page explains how to generate them rather
than failing at startup. Sample upload files can be created with
`python scripts\build_samples.py`; held-out gallery cases can be rebuilt with
`python scripts\build_gallery.py`.

The guided story uses a fixed held-out case where the loudest-metric heuristic says
`api`, while calibrated counterfactual ranking says `gateway`. **Investigate an
incident** adds a time scrubber, evolving confidence, damage-explained bars,
highlighted causal paths, sequential-cause analysis, a counterfactual intervention,
and a truth toggle. Its gallery intentionally includes causal wins, baseline wins,
and cases where both methods fail. **Your data** provides downloadable CSV
templates, local analysis, and a Markdown report.

## Install and run on Windows

Python 3.14 was used to build and verify this project.

```powershell
cd causal-rca
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python src\simulator.py
python scripts\try_engine.py
python scripts\run_benchmark.py --hardening-development-only
python scripts\run_benchmark.py --detection-family-development-only
python scripts\run_benchmark.py
# Optional 100-scenario run
python scripts\run_benchmark.py --quick
streamlit run app\streamlit_app.py
```

The full evaluation uses held-out seeds 2000-2499 (500 scenarios per family), 300
healthy windows per family for false alarms, and 200 graph-robustness scenarios per
graph variant. `--quick` runs 100 scenarios per family. Committed development
calibration files are reused by default and any missing ones are computed;
`--refresh-development` regenerates all of them. `--detection-only` writes separate
`detection_only*.csv` files that the app does not read. Results are saved under
`results\`; the app reads these CSVs at runtime.

## Held-out ranking results

All figures below are top-1 accuracy on 500 held-out simulations in each family.
The primary graph is known. See
[`benchmark_by_family.csv`](results/benchmark_by_family.csv) for top-3 and MRR too.

| Family | Random | Loudest | Upstream | Causal local | Counterfactual |
|---|---:|---:|---:|---:|---:|
| Standard | 0.114 | 0.938 | 1.000 | 1.000 | 1.000 |
| Subtle | 0.114 | 0.910 | 0.910 | 1.000 | 1.000 |
| Amplified | 0.114 | 0.666 | **0.860** | 0.850 | 0.850 |
| Subtle-amplified | 0.114 | 0.540 | 0.584 | **0.948** | 0.916 |
| Autocorrelated | 0.114 | 0.920 | 0.988 | 1.000 | 1.000 |
| Latent confounder | 0.114 | 0.938 | 1.000 | 1.000 | 1.000 |
| Mechanism shift | 0.116 | 0.500 | 0.500 | 0.952 | **0.964** |
| Double fault | 0.218 | 0.952 | 1.000 | 1.000 | 1.000 |
| Dropouts | 0.114 | 0.938 | 1.000 | 1.000 | 1.000 |

For double faults, counterfactual ranking puts both causes in its top two in 97.4%
of cases (causal local: 97.8%); each puts at least one true cause first in 100%.
The most-upstream baseline also gets both in its top two in 77.6%.

**Where it works and where it fails:** causal methods are strongest on standard,
subtle, autocorrelated, latent-confounder, double-fault, dropout, and mechanism-shift
incidents. The upstream baseline narrowly leads amplified (0.860 vs. 0.850 for each
causal method); causal local leads subtle-amplified (0.948 vs. 0.916
counterfactual). Simple baselines struggle with mechanism shifts because an edge
change is not equivalent to a noise shift. Double-fault top-1 means at least one
correct cause ranks first; use the both-in-top-two metric for multi-cause coverage.
Common mistakes are listed in [`failure_pairs.csv`](results/failure_pairs.csv).

Ranking calibration and confidence thresholds were tuned on development seeds
5000-5499 only. The healthy-ratio configuration uses residual mechanisms and
per-row score normalization. In the original four-family calibration ablation, its
development mean top-1 was 0.935 versus 0.480 for the previous default. The separate
nine-family development ranking comparison is in
[`ablation_hardening_development.csv`](results/ablation_hardening_development.csv).
In held-out confidence bins, top-1 is 92.4% for low, 98.9% for medium, and 100% for
high confidence (51.6% of cases are high). See
[`confidence_thresholds_development.csv`](results/confidence_thresholds_development.csv),
and [`confidence_reliability.csv`](results/confidence_reliability.csv).

Graph robustness uses 200 scenarios per variant for standard and subtle-amplified.
Standard counterfactual top-1 is 1.000 with the learned graph and all 10/20/30%
perturbations. Subtle-amplified ranges from 0.805 to 0.895 top-1 (0.895 with the
learned graph). See [`robustness.csv`](results/robustness.csv).

## Detection results

Detection rates count alarms at or after fault onset. Timing measures and root-cause
rankings are conditional on timely detections.

| Family | Timely detections | Start MAE | Mean delay | Early alarms | Healthy false alarms |
|---|---:|---:|---:|---:|---:|
| Standard | 474/500 (94.8%) | 1.78 | 25.52 | 0 | 0/300 |
| Subtle | 141/500 (28.2%) | 2.72 | 71.26 | 0 | 0/300 |
| Amplified | 486/500 (97.2%) | 1.94 | 27.77 | 0 | 0/300 |
| Subtle-amplified | 246/500 (49.2%) | 3.25 | 13.89 | 0 | 0/300 |
| Autocorrelated | 496/500 (99.2%) | 4.93 | 18.67 | 0 | 0/300 |
| Latent confounder | 486/500 (97.2%) | 1.52 | 26.87 | 0 | 0/300 |
| Mechanism shift | 53/500 (10.6%) | 3.75 | 82.45 | 0 | 0/300 |
| Double fault | 499/500 (99.8%) | 1.90 | 25.20 | 0 | 0/300 |
| Dropouts | 338/500 (67.6%) | 2.02 | 46.93 | 0 | 0/300 |

There were zero false alarms in 300 held-out healthy windows per family at a nominal
0.1% target. This is a finite simulated sample, not a guarantee of the real-world
false-alarm rate. Detection remains weak for mechanism shifts and subtle faults,
even when cause ranking is accurate once an incident is found. See
[`detection_by_family.csv`](results/detection_by_family.csv). The spread CUSUM was
kept after the development-only variance-fault experiment increased detection from
48.1% to 92.5% with 0/300 development healthy-window false alarms; those figures are
from the original four-family development experiment.

## Limitations

- Every benchmark result is simulated, not a production estimate or guarantee.
- Evaluation assumes a known or ordered graph. Graph discovery does not establish
  causal direction from observational data alone.
- The latent-confounder family tests one stylized hidden common cause, not arbitrary
  confounding. The rest of the simulator's mechanisms are intentionally controlled.
- Detection assumes representative healthy history and sufficiently stable
  mechanisms. It misses many subtle and mechanism-shift cases.
- Some methods lead only in specific families; no ranking method wins everywhere.
- Counterfactual outputs are model-based hypotheses, not safe-to-execute remediation.

## Built with

Python, NumPy, pandas, scikit-learn, NetworkX, Plotly, Streamlit, and pytest. All
runtime analysis is local and deterministic; no LLM, external API, or network call
is used by the app.

## License

MIT. See [LICENSE](LICENSE).
