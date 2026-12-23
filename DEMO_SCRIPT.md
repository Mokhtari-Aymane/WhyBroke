# WhyBroke demo video script

Target length: 2:00 to 2:30. Hard limit: 3:00.

Read only the quoted text aloud. Pause for about two seconds between scenes.

## 1. The problem

On screen: Eight service dashboards turn red, then the WhyBroke title.

> When a system breaks, every dashboard turns red at once. The loudest alert gets the blame, but it's often just a symptom. WhyBroke helps find what actually started it.

## 2. Healthy system

On screen: Guided demo, step 1.

> Here are eight metrics from a simulated web service. WhyBroke learns how each one normally behaves, given the services that feed it.

## 3. Incident

On screen: Guided demo, step 2.

> Now something fails. Several metrics move together, and it's hard to tell cause from effect.

## 4. Detection

On screen: Guided demo, step 3.

> WhyBroke compares the incident with healthy history, raises an alarm, and estimates when the problem began.

## 5. Finding the cause

On screen: Guided demo, step 4, ending on the dependency graph.

> The loudest metric points to the API. WhyBroke points to the gateway, and shows how the damage spread through the dependency graph. We chose this example because the loudest metric gets it wrong.

## 6. Testing the answer

On screen: Guided demo, step 5.

> Next, we ask: what if the gateway had behaved normally? The dashed lines show the model's estimate. In this simulation, the gateway really was the planted cause.

## 7. Benchmark

On screen: Benchmark page, accuracy by scenario family.

> We tested nine types of incident, with five hundred simulations each. When a relationship between services changes, WhyBroke ranks the true cause first ninety-six percent of the time, against fifty percent for the loudest-metric and upstream rules. But no method wins everywhere: the simple upstream rule narrowly wins on amplified faults.

## 8. Limits

On screen: Benchmark page, detection rate by scenario family.

> Detection is harder. We catch ninety-five percent of standard incidents, but only twenty-eight percent of subtle ones. And these are simulations with a known graph, so treat the results as hypotheses, not proof.

## 9. Your own data

On screen: Your data page analyzing a simulated online shop, then the closing card.

> You can also upload your own metrics and download an incident report. WhyBroke: don't just find what's loud. Find what broke.

## Before uploading

- Watch the whole video once with sound.
- Check that the text is readable and no private data is visible.
- Confirm that it is under three minutes.
- Allow embedding on YouTube, then test the link while logged out.
