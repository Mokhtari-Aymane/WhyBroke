# WhyBroke — Devpost project page

## Inspiration

When an incident makes many service metrics change together, a dashboard often
highlights the loudest symptom. We wanted to see whether an explicit causal model
could produce a more useful, testable root-cause hypothesis.

## What it does

WhyBroke simulates an eight-node service and evaluates nine scenario families:
standard, subtle, amplified, subtle-amplified, autocorrelated noise, a hidden
confounder, edge mechanism shifts, double faults, and missing-data dropouts. The
engine fits node behavior on healthy history, detects changes, ranks causes, and
replays counterfactuals.

The two causal rankings answer different questions. **Causal local** asks which node
is abnormal given its parents; **calibrated counterfactual** asks which node best
explains the downstream damage. They are complementary. The app also supports CSV
upload, missing-value handling, one-row snapshots, incident explanations, sequential
cause removal, confidence estimates, and simulations with hidden fault starts.

The Streamlit app includes a six-step deterministic guided demo, a time scrubber that
shows how evidence and confidence evolve, and a held-out case gallery with causal
wins, baseline wins, and shared failures. Users can download data templates, analyze
their own metrics locally, and download a Markdown incident report. The Benchmark
page reads committed results; it never reruns the expensive evaluation.

For mechanism shifts, the cause label is the child node whose incoming edge changes.
The hidden common cause is not an output metric. Double faults have two distinct
causes and staggered start times.

## How we built it

The project is Python-only. NetworkX stores the structural causal DAG; linear
regression plus a HistGradientBoostingRegressor on residuals models healthy node
mechanisms. Healthy-ratio counterfactual baselines are calculated from the last 25%
of healthy history using overlapping 300-row windows at stride 50. Both baseline
and incident scores are per-row means to make scores independent of window length.
Missing values are linearly interpolated and then forward/back filled.

The detector combines residual and spread CUSUM statistics calibrated from healthy
history. Ranking and detector thresholds are selected using development seeds
5000-5499; held-out metrics use separate seeds 2000-2499. Fault labels are not used
to fit mechanisms, calibrate candidate scores, or make ranking/detection decisions.
The simulator, benchmark, and app are deterministic and make no external API calls.

## Challenges

We had to separate a node's own inferred noise from effects propagated through its
children, while keeping replay predictions topological. Ordinary high-noise nodes
can distort uncalibrated scores, while subtler faults and edge changes challenge
detection independently from root-cause ranking.

## Accomplishments

- Built a simulator, causal ranking engine, graph-discovery option, and interactive
  app with explanation, sequential ranking, confidence, and NaN support.
- Compared five ranking methods on 500 held-out scenarios per family. Causal
  counterfactual and causal local tie at 1.000 top-1 in standard and subtle;
  causal local leads subtle-amplified (0.948); counterfactual leads mechanism shift
  (0.964); the upstream baseline leads amplified (0.860).
- For double faults, counterfactual places both causes in its top two in 97.4% of
  cases; causal local does so in 97.8%.
- Held-out detection is 94.8% standard, 97.2% amplified, 99.2% autocorrelated,
  99.8% double fault, and lower on subtle (28.2%), subtle-amplified (49.2%),
  mechanism shift (10.6%), and dropouts (67.6%). No early alarms or healthy-window
  false alarms were observed in 300 held-out healthy windows per family.
- Tested learned and 10/20/30% perturbed graphs on 200 standard and 200
  subtle-amplified scenarios per graph variant. Standard counterfactual top-1 stayed
  at 1.000; subtle-amplified ranged from 0.805 to 0.885.

## What we learned

There is no universal winner. Local asks which node is abnormal given its parents;
counterfactual asks which node explains downstream damage. The upstream baseline
does better on amplified incidents, local is best on subtle-amplified incidents,
and mechanism changes are difficult for automatic detection even though ranking
accuracy is high when detected. Detection and root-cause ranking must be reported
separately: an accurate ranking does not help when the detector misses the incident.

## What's next

These are simulated results, not production estimates. The primary evaluation uses
a known or ordered graph; a supplied order does not prove causal direction. The
hidden-confounder case is one stylized example, not a general solution to hidden
confounding. Detection depends on representative healthy history and stable
mechanisms. The 0/300 false-alarm observations are not a production guarantee.
External service traces and independently validated causal graphs are needed before
making operational claims; counterfactuals are hypotheses, not remediation commands.

The results also include three deliberately different gallery cases: loudest fails
while causal succeeds, the loudest baseline succeeds while counterfactual fails, and
both fail. This avoids presenting a selection of wins as universal performance.

## Built with

Python, NumPy, pandas, scikit-learn, NetworkX, Plotly, Streamlit, and pytest.

## Track

AI, Agentic Systems, Cybersecurity & Dev Tools

## Links

- Code: https://github.com/Mokhtari-Aymane/causal-rca-vf
- Live demo: [your Streamlit URL]
- Video: [your YouTube URL]

## Team

Aymane Mokhtari, Mouad Es-sadki

## Related work

Salesforce's PyRCA and DoWhy's root-cause tools already offer causal root-cause analysis. WhyBroke is a small, transparent, simulated implementation with an honest evaluation, not a new invention. Causal AI appears in Gartner's 2026 Hype Cycle for AI with a 5 to 10 year horizon (text mention only).

## AI tools used

An AI coding assistant (GitHub Copilot) assisted with implementation and documentation.
