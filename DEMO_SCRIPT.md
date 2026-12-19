# WhyBroke guided demo (2 minutes 45 seconds)

Run `streamlit run app\streamlit_app.py`, open http://localhost:8501, choose Guided demo.

0:00-0:15 Step 1, Healthy dashboard
"Eight service metrics, each with a normal range given the services that feed it."

0:15-0:35 Step 2, Incident appears
"One incident makes many services look abnormal. A big symptom is not necessarily the cause."

0:35-0:50 Step 3, Automatic detection
"The detector sees only the metrics and a healthy baseline. It estimates the start at 316 and confirms the alarm at 318."

0:50-1:25 Step 4, Heuristic vs causal
"The loudest-metric heuristic blames api. The calibrated counterfactual ranking says gateway. This case was hand-picked from held-out scenarios where the loudest metric is wrong. The app's gallery also shows cases where the causal methods fail."

1:25-1:50 Step 5, Intervention test
"If gateway's inferred incident noise were removed, the model predicts these traces. The planted cause in this simulated case was gateway. This is a hypothesis test, not a guaranteed fix."

1:50-2:25 Step 6, Benchmark
"Across nine simulated families there is no universal winner. Causal methods lead standard, subtle and mechanism shift (96%). The upstream baseline leads amplified at 86%. Causal local leads subtle-amplified at 95%."

2:25-2:45 Close
"Detection is separate from ranking: 95% of standard cases are caught, but only 11% of mechanism shifts and 28% of subtle ones. Everything is simulated with a known graph. Treat the rankings as hypotheses, not proof."

Checklist: text readable, no private data on screen, upload to YouTube with embedding on, test the link logged out.