# WhyBroke guided demo (3 minutes 15 seconds)

## Before recording

From the project root, run `streamlit run app\streamlit_app.py`, open
`http://localhost:8501`, and select **Guided demo**. The app uses a deterministic
held-out example; no full benchmark run is needed.

## 0:00–0:20 — Healthy baseline

Show **1. Healthy dashboard** and the normal variation across eight service metrics.

> "Before an incident, we need a healthy reference for each metric and its expected
> behavior given its upstream dependencies."

## 0:20–0:45 — Several metrics turn abnormal

Press **Next** to **2. Incident appears**. Point out that API, queue, worker, and
database readings move together; the planted cause is still hidden.

> "One incident can make many services look suspicious. A large symptom is not
> automatically the service that started the damage."

## 0:45–1:05 — Automatic detection

Press **Next** to **3. Automatic detection**. Show the estimated incident start at
316 and the alarm confirmation at 318.

> "The detector sees a timeline and a healthy baseline, not a fault label. It raises
> an alarm from sustained residual or spread evidence and estimates when the change
> began."

## 1:05–1:40 — Compare the explanations

Press **Next** to **4. Heuristic vs causal analysis**. Show that the loudest-metric
heuristic says `api`, while calibrated counterfactual ranking says `gateway`. Point
to the damage-explained bars and highlighted paths on the service graph; mention the
causal-local ranking and confidence.

> "Causal local asks which node is abnormal given its parents. Counterfactual asks
> which node best explains the downstream damage. These complementary methods can
> disagree with a loudness heuristic."

## 1:40–2:05 — Test an intervention

Press **Next** to **5. Intervention test**. Compare observed traces with the dashed
replay for `gateway`.

> "If gateway's inferred incident noise were removed, the model predicts these
> downstream traces. This is a hypothesis test, not a guaranteed or safe-to-run fix."

## 2:05–2:50 — Show the measured results

Press **Next** to **6. Benchmark and limits**. Explain that family results differ:
causal methods lead standard and subtle; the upstream baseline leads amplified at
86%; causal local leads subtle-amplified at 94.8%; and counterfactual leads mechanism
shifts at 96.4%. For double faults, counterfactual puts both causes in its top two
97.4% of the time.

> "There is no universal winner. The benchmark compares methods across nine
> simulated families, not production services."

## 2:50–3:15 — Close honestly

Mention that detection is separate from ranking: it finds 94.8% of standard cases but
only 10.6% of mechanism shifts and 28.2% of subtle cases. There were zero alarms in
300 held-out healthy windows per family, which is not a production false-alarm
guarantee.

> "The evaluation is simulated and assumes a known or ordered graph. Hidden
> confounding is represented by only one stylized case. Treat rankings as hypotheses,
> not proof of cause or remediation."

## Optional follow-up clicks

- On **Investigate an incident**, move the time scrubber to watch the visible data,
  alarm state, ranking, and confidence change. Open gallery cases that show a causal
  win, a baseline win, and a failure by both methods.
- On **Your data**, download CSV templates, upload a healthy baseline and incident,
  then download the Markdown report. Processing is local to the app.
- On **Benchmark**, browse family metrics, failure pairs, confidence reliability,
  detection, and graph-robustness results. The page reads saved CSVs and does not
  recompute the benchmark.

## Recording checklist

- [ ] Confirm the local app loads and the fixed guided case shows `api` vs `gateway`.
- [ ] Keep text readable and avoid showing private telemetry, credentials, or
      unrelated windows.
- [ ] Keep benchmark files in `results/` for the Benchmark page.
- [ ] Distinguish simulation results and illustrative examples from production facts.
- [ ] If sharing a recording publicly, verify the final video and embed links.
