# NearMiss Lab — MVP SPEC（軽量版・上限6時間、2026-12-02 前倒し）

Contest: AI OpenBuild (Devpost), deadline 2026-12-11 13:45 JST. Judging: AI integration 30% / Originality 25% / Usefulness & UX 25% / Testing & Communication 20%.
Concept (fixed, ChatGPT CHATGPT-20261127-AOB-IDEA-01 #1): predict a pedestrian's future path with a learned model, let the user intervene (robot speed), then verify with an independent ground-truth simulation. Predict → Intervene → Simulate → Compare.

## Scope (fixed — do not expand)
Static web app, NO build step, NO npm dependencies, NO external APIs, NO GPU. Python is used only at training time.

### 1. train.py (Python, run with the project venv: .venv/bin/python train.py)
- World: 2D, 100 x 60 units. A robot travels horizontally; a pedestrian crosses its path.
- Ground-truth pedestrian policy (this is what the ML model must learn; it is a function of OBSERVABLE state, so a learned model can beat constant-velocity):
  - Compute each agent's time-to-arrival at the crossing point.
  - If the robot arrives much earlier or much later than the pedestrian: pedestrian CONTINUES at constant speed.
  - If arrival times are close (conflict) and the pedestrian is still far from the crossing: pedestrian SLOWS (yields) — observable cue: deceleration begins early.
  - If arrival times are very close and the pedestrian is already near the crossing: pedestrian TURNS AWAY (changes heading away from the robot path).
  - Add small random noise to thresholds/speeds so the policy is learnable but not trivially a single if-statement; hold out whole scenarios (scenario-level split, no leakage of the same scenario into train and test).
- Sample frames at 10 Hz. For each decision point, build features from the last 4 frames + context:
  pedestrian vx, vy, speed, acceleration (mean of last frames), heading change, pedestrian distance to crossing, robot distance to crossing, time-to-arrival difference (ped - robot), relative distance between agents, robot speed.
- Label: pedestrian behavior over the next 2 seconds: continue / slow / turn.
- Model: sklearn RandomForestClassifier, n_estimators=30, max_depth=7, min_samples_leaf=5, random_state fixed. Export the forest to web/model.json as plain tree structures (feature index, threshold, left, right, class-probability values per leaf) so JavaScript can run the exact same forest. model.json must be ≤ 300 KB; if it exceeds that, reduce n_estimators/depth until it fits and note the final parameters in metrics.json.
- Baseline: constant-velocity (CV) extrapolation (assumes behavior = continue).
- Evaluation on held-out scenarios, written to web/metrics.json:
  - behavior classification accuracy (RF)
  - future-position RMSE at 2s horizon: RF expected position (probability-weighted over the 3 behavior rollouts) vs CV position
  - near-miss detection: predicted minimum robot-pedestrian distance < 4 units within the horizon; report recall and false-alarm rate for RF and for CV
  - dataset sizes (train/test scenario counts)
- Also export web/test_vectors.json: 50 held-out feature vectors with the Python RF predicted class probabilities and the Python 2-second expected position for each, for JS parity testing.
- Print a summary of all metrics to stdout. All numbers in the README/metrics must come from this run — never hard-code invented metrics.

### 2. web/ (index.html, style.css, app.js, forest.js, model.json, metrics.json, test_vectors.json)
- forest.js: pure JS Random Forest inference over model.json (traverse trees, average leaf probabilities). Must work in the browser AND be importable from Node (guarded export) for the parity test.
- Canvas 2D scene (no libraries): warehouse floor, robot (rectangle moving horizontally), pedestrian (circle crossing), crossing point marker.
- 3 preset scenarios (buttons): 
  - Case A "Avoidable conflict": default robot speed causes a near-miss; slowing the robot (or speeding it) avoids it and the AI prediction shows the risk beforehand.
  - Case B "No conflict": agents pass safely; AI shows low risk; over-slowing is unnecessary.
  - Case C "AI failure": use an actual held-out test scenario in which the RF mispredicts because the pedestrian makes an abrupt, cue-less turn (the data generator includes ~5% unobservable sudden-turn events with no kinematic precursor). Label it in the UI as an OOD stress case, separate from the headline metrics, and show a one-line diagnosis (no kinematic precursor → unpredictable from motion history alone).
- Controls and flow:
  - Predict: run the forest on the scenario's initial observable features; draw the 3 predicted future paths with their probabilities and show a risk badge (predicted minimum distance + near-miss yes/no). Also draw the CV baseline path (toggleable, on by default in Compare mode).
  - Intervene: robot speed slider (0–150% of baseline). Changing it re-runs prediction and updates the risk badge live.
  - Simulate: animate the ground-truth outcome (pedestrian follows the true policy — or the abrupt turn in Case C — robot follows the chosen speed). At the end show: actual minimum distance, outcome (collision / near-miss / safe), and whether the AI prediction was correct.
  - Compare panel: show RF vs CV numbers from metrics.json (RMSE, near-miss recall / false alarms) plus this run's predicted-vs-actual result.
- Header must state it is a research/education proof of concept on synthetic data, not a real safety system.
- All UI text in English.

### 3. test_inference.mjs (Node, no dependencies)
Loads web/model.json + web/test_vectors.json (50 vectors, including each vector's Python 2-second expected position), runs forest.js, asserts predicted probabilities AND 2-second expected positions match Python's within 1e-6 absolute. Prints PASS/FAIL and exits non-zero on failure.

### 4. README.md (English)
What it is, how to run (open web/index.html or any static server), how to retrain (venv + train.py), the model and features, measured metrics (copied from the actual metrics.json of the delivered run), the failure case (Case C + abrupt-turn limitation), AI assistance disclosure (built with AI coding assistance; model trained on synthetic data generated by train.py), limitations (synthetic data only; not a safety system), stack/credits (scikit-learn, vanilla JS).

## Neon amendments (NEON-20261202-AOB-MVP-01, conditional GO — these override anything above they conflict with)
1. Probabilistic ground truth: do NOT use hard thresholds only. Behavior choice uses soft (sigmoid/temperature) transitions over time-to-arrival difference and distance, plus per-pedestrian individual noise, small speed fluctuations (deceleration precursors), and approach angle as inputs. The UI must show the 3 class probabilities (bars) and the probability-weighted risk, not only an argmax path. README framing: this is a *controlled synthetic benchmark* for verifying counterfactual intervention (how the pedestrian re-reacts when robot speed changes), not a substitute for real data.
2. Training data must cover robot speed factors across the full slider range (0.2x–1.5x of baseline). Intervene: changing the slider re-runs RF inference with the new robot-speed feature and updates predicted paths/risk immediately. Simulate: the ground-truth simulator runs closed-loop at the SAME chosen robot speed.
3. Kinematics conversion (fixed, identical in Python and JS): from class probabilities, roll out each behavior for 20 steps of dt=0.1s using constant per-behavior kinematics (continue: same velocity; slow: decelerate at a fixed rate to 40% speed; turn: heading rotates away from the robot path at a fixed rate), then take the probability-weighted expected position/path. Put this rollout in ONE shared specification implemented in train.py (for metrics) and in forest.js/app.js (for the UI) with identical constants exported from model.json (a "rollout" config block) so both sides read the same numbers.
4. Parity gate: test_inference.mjs uses 50 test vectors and asserts JS vs Python class probabilities AND 2-second expected positions match within 1e-6. Export floats at full precision.
5. Layout: ONE single screen. Left: canvas + preset buttons + speed slider + Simulate button. Right: probability/risk panel, simulation result, Compare table (RF vs CV measured metrics). No page transitions.
6. Geometry is strictly fixed: one orthogonal crossing, one robot, one pedestrian. No obstacles, no pathfinding, no extra agents.

## Out of scope
React/TypeScript, servers, accounts, real sensor data, video production, Devpost submission text (later step), GitHub publishing (later step, needs Coordinator).
## Acceptance (Muse will verify)
1. `.venv/bin/python train.py` exits 0 and regenerates model.json/metrics.json/test_vectors.json; RF beats CV on held-out future-position RMSE and/or near-miss recall (report actual numbers either way).
2. `node test_inference.mjs` prints PASS.
3. web/index.html opens as a static page; all 3 presets, Predict, slider, Simulate, Compare are present in code and wired.
4. No external network calls, no API keys, no npm dependencies.
