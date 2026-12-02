/**
 * NearMiss Lab — Interactive UI, Canvas 2D renderer, and closed-loop simulator.
 * Zero external dependencies; reads model.json & metrics.json produced by train.py.
 */
(function () {
  "use strict";

  const F = window.NearMissForest;

  const state = {
    model: null,
    metrics: null,
    presets: null,
    activeCase: "A",
    speedPct: 100,
    showCV: true,
    prediction: null,
    sim: null, // { steps, currentStep, running, timerId, actualBehavior, actualMinDist, actualMinStep, outcome, isOOD }
  };

  // DOM references
  const els = {
    loadError: document.getElementById("load-error"),
    canvas: document.getElementById("scene-canvas"),
    simClock: document.getElementById("sim-clock"),
    scenarioDesc: document.getElementById("scenario-desc"),
    presetBtns: Array.from(document.querySelectorAll(".preset-btn")),
    speedSlider: document.getElementById("speed-slider"),
    speedReadout: document.getElementById("speed-readout"),
    btnPredict: document.getElementById("btn-predict"),
    btnSimulate: document.getElementById("btn-simulate"),
    btnResetSpeed: document.getElementById("btn-reset-speed"),
    toggleCv: document.getElementById("toggle-cv"),
    riskBadge: document.getElementById("risk-badge"),
    oodCallout: document.getElementById("ood-callout"),
    oodCalloutBody: document.getElementById("ood-callout-body"),
    kpiRfDist: document.getElementById("kpi-rf-dist"),
    kpiRfNm: document.getElementById("kpi-rf-nm"),
    kpiWeightedRisk: document.getElementById("kpi-weighted-risk"),
    kpiCvDist: document.getElementById("kpi-cv-dist"),
    barContinue: document.getElementById("bar-continue"),
    barSlow: document.getElementById("bar-slow"),
    barTurn: document.getElementById("bar-turn"),
    valContinue: document.getElementById("val-continue"),
    valSlow: document.getElementById("val-slow"),
    valTurn: document.getElementById("val-turn"),
    simOutcomeBadge: document.getElementById("sim-outcome-badge"),
    simEmpty: document.getElementById("sim-empty"),
    simResults: document.getElementById("sim-results"),
    simActualDist: document.getElementById("sim-actual-dist"),
    simActualBeh: document.getElementById("sim-actual-beh"),
    simRfErr: document.getElementById("sim-rf-err"),
    simCvErr: document.getElementById("sim-cv-err"),
    simVerdict: document.getElementById("sim-verdict"),
    datasetBadge: document.getElementById("dataset-badge"),
    cmpRfRmse: document.getElementById("cmp-rf-rmse"),
    cmpCvRmse: document.getElementById("cmp-cv-rmse"),
    cmpRfRecall: document.getElementById("cmp-rf-recall"),
    cmpCvRecall: document.getElementById("cmp-cv-recall"),
    cmpRfFar: document.getElementById("cmp-rf-far"),
    cmpCvFar: document.getElementById("cmp-cv-far"),
    cmpRfAcc: document.getElementById("cmp-rf-acc"),
    cmpCvAcc: document.getElementById("cmp-cv-acc"),
    thisRunCompare: document.getElementById("this-run-compare"),
    metricsFootnote: document.getElementById("metrics-footnote"),
  };

  /**
   * Build 4 initial 10 Hz history frames ending at t=0 for preset scenarios A & B.
   */
  function buildPresetFrames(pedX0, pedY0, pedSpeed0, approachAngle, robotX0, robotSpeed0, preAccel) {
    const dt = 0.1;
    const heading = Math.PI / 2.0 + approachAngle;
    const frames = [];
    let s = pedSpeed0 - preAccel * 0.3;
    let x = pedX0;
    let y = pedY0;
    let rx = robotX0;

    // Step backward from t=0 to find start at t=-0.3 so f[3] lands exactly on (pedX0, pedY0, robotX0)
    const speeds = [s, s + preAccel * dt, s + preAccel * 2 * dt, pedSpeed0];
    let dxTotal = 0;
    let dyTotal = 0;
    for (let i = 1; i < 4; i++) {
      dxTotal += speeds[i] * Math.cos(heading) * dt;
      dyTotal += speeds[i] * Math.sin(heading) * dt;
    }
    x = pedX0 - dxTotal;
    y = pedY0 - dyTotal;
    rx = robotX0 - robotSpeed0 * 0.3;

    for (let i = 0; i < 4; i++) {
      const si = Math.max(0.8, speeds[i]);
      if (i > 0) {
        x += si * Math.cos(heading) * dt;
        y += si * Math.sin(heading) * dt;
        rx += robotSpeed0 * dt;
      }
      frames.push({
        ped_x: x,
        ped_y: y,
        ped_vx: si * Math.cos(heading),
        ped_vy: si * Math.sin(heading),
        robot_x: rx,
        robot_y: 30.0,
        robot_speed: robotSpeed0,
      });
    }
    return frames;
  }

  function buildPresets(metrics) {
    const caseC = metrics.case_c_heldout;
    return {
      A: {
        id: "A",
        title: "Case A: Avoidable Conflict",
        description:
          "Default robot speed (100%) creates a close-arrival conflict leading to a near-miss. Slowing the robot (~40–50%) lets the pedestrian continue safely across — AI updates predicted behavior & risk live.",
        frames: buildPresetFrames(50.0, 23.2, 3.6, 0.0, 35.0, 8.0, -0.15),
        robotBaseSpeed: 8.0,
        cautionOffset: 0.0,
        distThreshOffset: 0.0,
        isOOD: false,
      },
      B: {
        id: "B",
        title: "Case B: No Conflict",
        description:
          "The robot clears the crossing well ahead of the pedestrian at 100% speed. AI shows low risk — unnecessary over-slowing (~40–50%) actually delays the robot into the pedestrian's arrival window.",
        frames: buildPresetFrames(50.0, 20.5, 3.2, 0.0, 42.0, 8.0, 0.0),
        robotBaseSpeed: 8.0,
        cautionOffset: 0.0,
        distThreshOffset: 0.0,
        isOOD: false,
      },
      C: {
        id: "C",
        title: "Case C: AI Failure (Held-Out OOD Stress Case)",
        description:
          "Actual held-out test scenario #" +
          caseC.scenario_id +
          " where the pedestrian makes an abrupt, cue-less turn at t=" +
          (caseC.ood_onset_step * 0.1).toFixed(1) +
          "s. Labeled as an OOD stress case, separate from headline metrics.",
        frames: caseC.frames,
        robotBaseSpeed: caseC.robot_base_speed,
        cautionOffset: 0.0,
        distThreshOffset: 0.0,
        isOOD: true,
        oodData: caseC,
      },
    };
  }

  function getActivePreset() {
    return state.presets[state.activeCase];
  }

  function getChosenRobotSpeed() {
    const preset = getActivePreset();
    return preset.robotBaseSpeed * (state.speedPct / 100.0);
  }

  /**
   * Stop any active animation timer.
   */
  function stopSimulationTimer() {
    if (state.sim && state.sim.timerId !== null) {
      window.clearInterval(state.sim.timerId);
      state.sim.timerId = null;
      state.sim.running = false;
    }
  }

  /**
   * Run RF inference + CV baseline on the current preset at the chosen robot speed.
   */
  function runPrediction(resetSim) {
    if (resetSim) {
      stopSimulationTimer();
      state.sim = null;
      els.simOutcomeBadge.textContent = "Not Run";
      els.simOutcomeBadge.className = "badge badge-neutral";
      els.simEmpty.classList.remove("hidden");
      els.simResults.classList.add("hidden");
      els.simClock.textContent = "t = 0.0 s (Prediction Snapshot)";
      els.thisRunCompare.innerHTML =
        "This run: click <strong>Simulate</strong> to compare predicted vs actual distance.";
    }

    const preset = getActivePreset();
    const rSpeed = getChosenRobotSpeed();
    els.speedReadout.textContent =
      state.speedPct + "% (" + rSpeed.toFixed(1) + " u/s)";

    const pred = F.evaluatePrediction(state.model, preset.frames, rSpeed);
    state.prediction = pred;

    updatePredictionUI(preset, pred);
    renderCanvas();
  }

  function updatePredictionUI(preset, pred) {
    const nmThresh = state.model.rollout.near_miss_threshold;
    const colThresh = state.model.rollout.collision_threshold;

    // Risk badge
    if (pred.rfMinDist < colThresh) {
      els.riskBadge.textContent = "HIGH COLLISION RISK";
      els.riskBadge.className = "badge badge-danger";
    } else if (pred.rfNearMiss) {
      els.riskBadge.textContent = "NEAR-MISS RISK";
      els.riskBadge.className = "badge badge-danger";
    } else if (pred.weightedNearMissRisk >= 0.25) {
      els.riskBadge.textContent = "ELEVATED RISK";
      els.riskBadge.className = "badge badge-warn";
    } else {
      els.riskBadge.textContent = "LOW RISK";
      els.riskBadge.className = "badge badge-safe";
    }

    // OOD Callout for Case C
    if (preset.isOOD) {
      els.oodCallout.classList.remove("hidden");
      els.oodCalloutBody.textContent =
        "Held-out test scenario #" +
        preset.oodData.scenario_id +
        " — Diagnosis: " +
        preset.oodData.diagnosis;
    } else {
      els.oodCallout.classList.add("hidden");
    }

    els.kpiRfDist.textContent = pred.rfMinDist.toFixed(2) + " u";
    els.kpiRfNm.textContent = pred.rfNearMiss ? "YES (<" + nmThresh.toFixed(0) + "u)" : "NO";
    els.kpiRfNm.style.color = pred.rfNearMiss ? "#fca5a5" : "#86efac";
    els.kpiWeightedRisk.textContent = (pred.weightedNearMissRisk * 100).toFixed(0) + "%";
    els.kpiCvDist.textContent =
      pred.cvMinDist.toFixed(2) + " u" + (pred.cvNearMiss ? " (NM)" : "");

    const pct0 = pred.probs[0] * 100;
    const pct1 = pred.probs[1] * 100;
    const pct2 = pred.probs[2] * 100;

    els.barContinue.style.width = pct0.toFixed(1) + "%";
    els.barSlow.style.width = pct1.toFixed(1) + "%";
    els.barTurn.style.width = pct2.toFixed(1) + "%";

    els.valContinue.textContent = pct0.toFixed(1) + "%";
    els.valSlow.textContent = pct1.toFixed(1) + "%";
    els.valTurn.textContent = pct2.toFixed(1) + "%";
  }

  /**
   * Closed-loop ground-truth simulator at the user's chosen robot speed.
   * For Case A & B: pedestrian re-evaluates the true soft policy using the chosen robot speed.
   * For Case C: pedestrian executes the held-out scenario's cue-less abrupt turn.
   */
  function computeGroundTruthTrajectory(preset, chosenRobotSpeed) {
    const cfg = state.model.rollout;
    const world = state.model.world;
    const steps = cfg.steps;
    const dt = cfg.dt;
    const f3 = preset.frames[3];

    let px = f3.ped_x;
    let py = f3.ped_y;
    let speed = Math.hypot(f3.ped_vx, f3.ped_vy);
    let heading = Math.atan2(f3.ped_vy, f3.ped_vx);
    const minSlowSpeed = speed * cfg.slow_min_ratio;
    let rx = f3.robot_x;
    const ry = world.crossing_y;

    let chosenBehaviorIdx = 0;
    let behaviorLabel = "continue";

    if (preset.isOOD) {
      chosenBehaviorIdx = 2;
      behaviorLabel = "turn (abrupt OOD)";
    } else {
      // Closed-loop policy evaluation at the user's chosen robot speed
      const cs0 = F.computeCrossingState(
        px,
        py,
        speed * Math.cos(heading),
        speed * Math.sin(heading),
        rx,
        chosenRobotSpeed,
        world
      );
      const gtProbs = F.policyProbabilities(
        cs0,
        state.model.policy,
        preset.cautionOffset,
        preset.distThreshOffset
      );
      // Deterministic mode of the ground-truth soft policy so counterfactual comparison is crisp & reproducible
      chosenBehaviorIdx = 0;
      if (gtProbs[1] > gtProbs[chosenBehaviorIdx]) chosenBehaviorIdx = 1;
      if (gtProbs[2] > gtProbs[chosenBehaviorIdx]) chosenBehaviorIdx = 2;
      behaviorLabel = state.model.classes[chosenBehaviorIdx];
    }

    const frames = [
      {
        t: 0.0,
        ped_x: px,
        ped_y: py,
        heading: heading,
        speed: speed,
        robot_x: rx,
        robot_y: ry,
        dist: Math.hypot(px - rx, py - ry),
      },
    ];

    let minDist = frames[0].dist;
    let minStep = 0;

    for (let k = 1; k <= steps; k++) {
      if (preset.isOOD) {
        if (k >= preset.oodData.ood_onset_step) {
          heading += preset.oodData.ood_sharp_turn_rate * dt;
        }
      } else {
        // Re-check closed-loop crossing state at each step so pedestrian reacts smoothly
        const csK = F.computeCrossingState(
          px,
          py,
          speed * Math.cos(heading),
          speed * Math.sin(heading),
          rx,
          chosenRobotSpeed,
          world
        );
        const stepProbs = F.policyProbabilities(
          csK,
          state.model.policy,
          preset.cautionOffset,
          preset.distThreshOffset
        );
        // Apply closed-loop control consistent with dominant policy mode
        if (chosenBehaviorIdx === 1 || (chosenBehaviorIdx === 0 && stepProbs[1] > 0.65)) {
          speed = Math.max(minSlowSpeed, speed - cfg.slow_decel * dt);
        } else if (chosenBehaviorIdx === 2) {
          heading += cfg.turn_rate * dt;
        }
      }

      px += speed * Math.cos(heading) * dt;
      py += speed * Math.sin(heading) * dt;
      rx += chosenRobotSpeed * dt;

      const dist = Math.hypot(px - rx, py - ry);
      if (dist < minDist) {
        minDist = dist;
        minStep = k;
      }

      frames.push({
        t: k * dt,
        ped_x: px,
        ped_y: py,
        heading: heading,
        speed: speed,
        robot_x: rx,
        robot_y: ry,
        dist: dist,
      });
    }

    let outcome = "safe";
    if (minDist < cfg.collision_threshold) {
      outcome = "collision";
    } else if (minDist < cfg.near_miss_threshold) {
      outcome = "near-miss";
    }

    return {
      frames: frames,
      actualBehaviorIdx: chosenBehaviorIdx,
      actualBehaviorLabel: behaviorLabel,
      actualMinDist: minDist,
      actualMinStep: minStep,
      actualNearMiss: minDist < cfg.near_miss_threshold,
      outcome: outcome,
    };
  }

  function startSimulation() {
    stopSimulationTimer();
    const preset = getActivePreset();
    const rSpeed = getChosenRobotSpeed();

    // Ensure prediction matches current slider
    if (!state.prediction || Math.abs(state.prediction.robotSpeed - rSpeed) > 1e-9) {
      runPrediction(false);
    }

    const gt = computeGroundTruthTrajectory(preset, rSpeed);
    state.sim = {
      gt: gt,
      currentStep: 0,
      running: true,
      timerId: null,
    };

    els.simOutcomeBadge.textContent = "Running...";
    els.simOutcomeBadge.className = "badge badge-neutral";
    els.simEmpty.classList.add("hidden");
    els.simResults.classList.add("hidden");
    els.btnSimulate.textContent = "Simulating...";

    renderCanvas();

    state.sim.timerId = window.setInterval(function () {
      state.sim.currentStep += 1;
      const frame = state.sim.gt.frames[state.sim.currentStep];
      els.simClock.textContent =
        "t = " + frame.t.toFixed(1) + " s (Dist: " + frame.dist.toFixed(2) + " u)";
      renderCanvas();

      if (state.sim.currentStep >= state.sim.gt.frames.length - 1) {
        stopSimulationTimer();
        els.btnSimulate.textContent = "Simulate";
        finishSimulationUI(preset, state.prediction, state.sim.gt);
      }
    }, 85);
  }

  function finishSimulationUI(preset, pred, gt) {
    els.simResults.classList.remove("hidden");

    if (gt.outcome === "collision") {
      els.simOutcomeBadge.textContent = "COLLISION";
      els.simOutcomeBadge.className = "badge badge-danger";
    } else if (gt.outcome === "near-miss") {
      els.simOutcomeBadge.textContent = "NEAR-MISS";
      els.simOutcomeBadge.className = "badge badge-warn";
    } else {
      els.simOutcomeBadge.textContent = "SAFE";
      els.simOutcomeBadge.className = "badge badge-safe";
    }

    const gtEnd = gt.frames[gt.frames.length - 1];
    const rfEnd = pred.expectedPos2s;
    const cvEnd = pred.behaviorPaths[0][pred.behaviorPaths[0].length - 1];
    const rfErr = Math.hypot(rfEnd[0] - gtEnd.ped_x, rfEnd[1] - gtEnd.ped_y);
    const cvErr = Math.hypot(cvEnd[0] - gtEnd.ped_x, cvEnd[1] - gtEnd.ped_y);

    els.simActualDist.textContent = gt.actualMinDist.toFixed(2) + " u";
    els.simActualBeh.textContent = gt.actualBehaviorLabel;
    els.simRfErr.textContent = rfErr.toFixed(2) + " u";
    els.simCvErr.textContent = cvErr.toFixed(2) + " u";

    const rfTopIdx =
      pred.probs[0] >= pred.probs[1] && pred.probs[0] >= pred.probs[2]
        ? 0
        : pred.probs[1] >= pred.probs[2]
        ? 1
        : 2;
    const rfTopName = state.model.classes[rfTopIdx];

    const riskMatched = pred.rfNearMiss === gt.actualNearMiss;
    const behaviorMatched = rfTopIdx === gt.actualBehaviorIdx;

    if (preset.isOOD) {
      els.simVerdict.className = "sim-verdict miss";
      els.simVerdict.innerHTML =
        "<strong>AI Misprediction (Expected OOD Stress Case):</strong> RF predicted <code>" +
        rfTopName +
        "</code> (" +
        (pred.probs[rfTopIdx] * 100).toFixed(1) +
        "%), but pedestrian made a cue-less abrupt turn (2s error: " +
        rfErr.toFixed(2) +
        " u). " +
        preset.oodData.diagnosis;
    } else if (riskMatched && behaviorMatched) {
      els.simVerdict.className = "sim-verdict ok";
      els.simVerdict.innerHTML =
        "<strong>AI Prediction Correct:</strong> RF correctly predicted <code>" +
        rfTopName +
        "</code> and " +
        (gt.actualNearMiss ? "near-miss risk" : "safe passage") +
        " (pred " +
        pred.rfMinDist.toFixed(2) +
        " u vs actual " +
        gt.actualMinDist.toFixed(2) +
        " u).";
    } else if (riskMatched) {
      els.simVerdict.className = "sim-verdict ok";
      els.simVerdict.innerHTML =
        "<strong>Risk Assessment Correct:</strong> Predicted " +
        (pred.rfNearMiss ? "near-miss" : "safe") +
        " matched actual outcome (" +
        gt.actualMinDist.toFixed(2) +
        " u), though top class was <code>" +
        rfTopName +
        "</code> vs actual <code>" +
        gt.actualBehaviorLabel +
        "</code>.";
    } else {
      els.simVerdict.className = "sim-verdict miss";
      els.simVerdict.innerHTML =
        "<strong>AI Risk Mismatch:</strong> RF predicted " +
        (pred.rfNearMiss ? "near-miss" : "safe") +
        " (" +
        pred.rfMinDist.toFixed(2) +
        " u), actual outcome was " +
        gt.outcome.toUpperCase() +
        " (" +
        gt.actualMinDist.toFixed(2) +
        " u).";
    }

    els.thisRunCompare.innerHTML =
      "<strong>This Run:</strong> Actual min dist <code>" +
      gt.actualMinDist.toFixed(2) +
      " u</code> | RF pred <code>" +
      pred.rfMinDist.toFixed(2) +
      " u</code> (2s err " +
      rfErr.toFixed(2) +
      " u) | CV pred <code>" +
      pred.cvMinDist.toFixed(2) +
      " u</code> (2s err " +
      cvErr.toFixed(2) +
      " u)";
  }

  function populateCompareTable(metrics) {
    const rf = metrics.rf;
    const cv = metrics.cv;
    const ds = metrics.dataset;
    const mp = metrics.model;

    els.datasetBadge.textContent = ds.test_scenarios + " held-out scenarios";

    els.cmpRfRmse.textContent = rf.rmse_2s.toFixed(3) + " u";
    els.cmpCvRmse.textContent = cv.rmse_2s.toFixed(3) + " u";
    if (rf.rmse_2s < cv.rmse_2s) els.cmpRfRmse.classList.add("better");

    els.cmpRfRecall.textContent = (rf.near_miss_recall * 100).toFixed(1) + "%";
    els.cmpCvRecall.textContent = (cv.near_miss_recall * 100).toFixed(1) + "%";
    if (rf.near_miss_recall >= cv.near_miss_recall) els.cmpRfRecall.classList.add("better");

    els.cmpRfFar.textContent = (rf.near_miss_false_alarm_rate * 100).toFixed(1) + "%";
    els.cmpCvFar.textContent = (cv.near_miss_false_alarm_rate * 100).toFixed(1) + "%";
    if (rf.near_miss_false_alarm_rate < cv.near_miss_false_alarm_rate) {
      els.cmpRfFar.classList.add("better");
    }

    els.cmpRfAcc.textContent = (rf.classification_accuracy * 100).toFixed(1) + "%";
    els.cmpCvAcc.textContent = (cv.classification_accuracy * 100).toFixed(1) + "%";
    if (rf.classification_accuracy > cv.classification_accuracy) {
      els.cmpRfAcc.classList.add("better");
    }

    els.metricsFootnote.textContent =
      "Split: " +
      ds.train_scenarios +
      " train / " +
      ds.test_scenarios +
      " held-out test (" +
      ds.test_ood_sudden_turn_count +
      " OOD abrupt-turn; RF in-dist acc " +
      (rf.in_distribution_accuracy * 100).toFixed(1) +
      "%). Forest: " +
      mp.params.n_estimators +
      " trees, depth " +
      mp.params.max_depth +
      ", model.json " +
      (mp.model_json_bytes / 1024).toFixed(1) +
      " KB.";
  }

  // ---------------------------------------------------------------------------
  // Canvas 2D Warehouse Crossing Renderer
  // ---------------------------------------------------------------------------
  function renderCanvas() {
    if (!state.model || !state.presets || !state.prediction) return;

    const canvas = els.canvas;
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const cssW = Math.max(300, Math.round(rect.width));
    const cssH = Math.max(180, Math.round(rect.height));

    if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {
      canvas.width = Math.round(cssW * dpr);
      canvas.height = Math.round(cssH * dpr);
    }

    const ctx = canvas.getContext("2d");
    ctx.save();
    ctx.scale(dpr, dpr);

    const world = state.model.world;
    const sx = cssW / world.width;
    const sy = cssH / world.height;

    // World coordinates: x right [0..100], y up [0..60] -> canvas y inverted
    function toX(wx) {
      return wx * sx;
    }
    function toY(wy) {
      return (world.height - wy) * sy;
    }

    // 1. Warehouse floor background & subtle grid
    ctx.fillStyle = "#0b1322";
    ctx.fillRect(0, 0, cssW, cssH);

    ctx.strokeStyle = "rgba(148, 163, 184, 0.08)";
    ctx.lineWidth = 1;
    for (let gx = 0; gx <= world.width; gx += 10) {
      ctx.beginPath();
      ctx.moveTo(toX(gx), 0);
      ctx.lineTo(toX(gx), cssH);
      ctx.stroke();
    }
    for (let gy = 0; gy <= world.height; gy += 10) {
      ctx.beginPath();
      ctx.moveTo(0, toY(gy));
      ctx.lineTo(cssW, toY(gy));
      ctx.stroke();
    }

    // 2. Robot horizontal travel aisle (y = 30 +/- 4)
    const laneTop = toY(world.crossing_y + 4.2);
    const laneH = 8.4 * sy;
    ctx.fillStyle = "rgba(56, 189, 248, 0.06)";
    ctx.fillRect(0, laneTop, cssW, laneH);

    ctx.strokeStyle = "rgba(56, 189, 248, 0.25)";
    ctx.setLineDash([8, 6]);
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(0, laneTop);
    ctx.lineTo(cssW, laneTop);
    ctx.moveTo(0, laneTop + laneH);
    ctx.lineTo(cssW, laneTop + laneH);
    ctx.stroke();
    ctx.setLineDash([]);

    // 3. Pedestrian vertical crosswalk (x = 50 +/- 4)
    const crossLeft = toX(world.crossing_x - 3.8);
    const crossW = 7.6 * sx;
    ctx.fillStyle = "rgba(248, 250, 252, 0.04)";
    ctx.fillRect(crossLeft, 0, crossW, cssH);

    // Crosswalk stripes near intersection
    ctx.fillStyle = "rgba(248, 250, 252, 0.10)";
    for (let syWorld = 24; syWorld <= 35; syWorld += 2.2) {
      ctx.fillRect(crossLeft + 4, toY(syWorld + 0.7), crossW - 8, 1.0 * sy);
    }

    // 4. Crossing point marker (50, 30)
    const cx = toX(world.crossing_x);
    const cy = toY(world.crossing_y);
    ctx.strokeStyle = "rgba(250, 204, 21, 0.65)";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(cx, cy, 8, 0, Math.PI * 2);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(cx - 12, cy);
    ctx.lineTo(cx + 12, cy);
    ctx.moveTo(cx, cy - 12);
    ctx.lineTo(cx, cy + 12);
    ctx.stroke();

    ctx.fillStyle = "rgba(250, 204, 21, 0.8)";
    ctx.font = "600 10px sans-serif";
    ctx.fillText("CROSSING (50,30)", cx + 12, cy - 10);

    const preset = getActivePreset();
    const pred = state.prediction;
    const f3 = preset.frames[3];

    // 5. Robot projected 2s path
    const rSpeed = pred.robotSpeed;
    const rEndX = f3.robot_x + rSpeed * (state.model.rollout.steps * state.model.rollout.dt);
    ctx.strokeStyle = "rgba(56, 189, 248, 0.35)";
    ctx.lineWidth = 2;
    ctx.setLineDash([5, 5]);
    ctx.beginPath();
    ctx.moveTo(toX(f3.robot_x), toY(world.crossing_y));
    ctx.lineTo(toX(rEndX), toY(world.crossing_y));
    ctx.stroke();
    ctx.setLineDash([]);

    // 6. Pedestrian 4-frame history trail
    ctx.strokeStyle = "rgba(226, 232, 240, 0.55)";
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (let i = 0; i < preset.frames.length; i++) {
      const fr = preset.frames[i];
      if (i === 0) ctx.moveTo(toX(fr.ped_x), toY(fr.ped_y));
      else ctx.lineTo(toX(fr.ped_x), toY(fr.ped_y));
    }
    ctx.stroke();

    // 7. Three predicted behavior rollouts (scaled by probability)
    const behColors = [
      { rgb: "56, 189, 248", name: "Continue" },
      { rgb: "245, 158, 11", name: "Slow" },
      { rgb: "168, 85, 247", name: "Turn" },
    ];

    for (let b = 0; b < 3; b++) {
      const prob = pred.probs[b];
      const path = pred.behaviorPaths[b];
      const alpha = 0.22 + 0.72 * prob;
      ctx.strokeStyle = "rgba(" + behColors[b].rgb + ", " + alpha.toFixed(2) + ")";
      ctx.lineWidth = 1.5 + 3.0 * prob;
      ctx.beginPath();
      ctx.moveTo(toX(f3.ped_x), toY(f3.ped_y));
      for (let k = 0; k < path.length; k++) {
        ctx.lineTo(toX(path[k][0]), toY(path[k][1]));
      }
      ctx.stroke();

      // End dot + probability tag
      const tip = path[path.length - 1];
      const tx = toX(tip[0]);
      const ty = toY(tip[1]);
      ctx.fillStyle = "rgba(" + behColors[b].rgb + ", " + Math.min(1, alpha + 0.15).toFixed(2) + ")";
      ctx.beginPath();
      ctx.arc(tx, ty, 3 + 2.5 * prob, 0, Math.PI * 2);
      ctx.fill();

      if (prob >= 0.08) {
        ctx.font = "600 10.5px sans-serif";
        const label = behColors[b].name + " " + Math.round(prob * 100) + "%";
        const offsetX = b === 2 ? 7 : b === 1 ? -64 : 7;
        const offsetY = b === 0 ? -6 : b === 1 ? 4 : 12;
        ctx.fillText(label, tx + offsetX, ty + offsetY);
      }
    }

    // 8. CV Baseline path (toggleable, ON by default)
    if (state.showCV) {
      const cvPath = pred.behaviorPaths[0];
      ctx.strokeStyle = "rgba(148, 163, 184, 0.85)";
      ctx.lineWidth = 1.8;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(toX(f3.ped_x), toY(f3.ped_y));
      for (let k = 0; k < cvPath.length; k++) {
        ctx.lineTo(toX(cvPath[k][0]), toY(cvPath[k][1]));
      }
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // 9. RF Probability-Weighted Expected Path
    ctx.strokeStyle = "#22c55e";
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(toX(f3.ped_x), toY(f3.ped_y));
    for (let k = 0; k < pred.expectedPath.length; k++) {
      ctx.lineTo(toX(pred.expectedPath[k][0]), toY(pred.expectedPath[k][1]));
    }
    ctx.stroke();

    // Expected 2s target diamond
    const ex = toX(pred.expectedPos2s[0]);
    const ey = toY(pred.expectedPos2s[1]);
    ctx.fillStyle = "#22c55e";
    ctx.beginPath();
    ctx.moveTo(ex, ey - 5.5);
    ctx.lineTo(ex + 5.5, ey);
    ctx.lineTo(ex, ey + 5.5);
    ctx.lineTo(ex - 5.5, ey);
    ctx.closePath();
    ctx.fill();

    // 10. Ground-Truth Simulation Trail & Agents
    let curPedX = f3.ped_x;
    let curPedY = f3.ped_y;
    let curPedHeading = Math.atan2(f3.ped_vy, f3.ped_vx);
    let curRobotX = f3.robot_x;
    const curRobotY = world.crossing_y;

    if (state.sim) {
      const frames = state.sim.gt.frames;
      const step = state.sim.currentStep;

      // Ground-truth pedestrian path so far
      ctx.strokeStyle = "#f43f5e";
      ctx.lineWidth = 3;
      ctx.beginPath();
      for (let i = 0; i <= step; i++) {
        if (i === 0) ctx.moveTo(toX(frames[i].ped_x), toY(frames[i].ped_y));
        else ctx.lineTo(toX(frames[i].ped_x), toY(frames[i].ped_y));
      }
      ctx.stroke();

      const cur = frames[step];
      curPedX = cur.ped_x;
      curPedY = cur.ped_y;
      curPedHeading = cur.heading;
      curRobotX = cur.robot_x;

      // Once simulation finishes, highlight closest-approach line
      if (!state.sim.running && step >= frames.length - 1) {
        const minF = frames[state.sim.gt.actualMinStep];
        ctx.strokeStyle = state.sim.gt.actualNearMiss ? "#fb7185" : "#4ade80";
        ctx.lineWidth = 1.8;
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.moveTo(toX(minF.robot_x), toY(minF.robot_y));
        ctx.lineTo(toX(minF.ped_x), toY(minF.ped_y));
        ctx.stroke();
        ctx.setLineDash([]);

        const mx = (toX(minF.robot_x) + toX(minF.ped_x)) * 0.5;
        const my = (toY(minF.robot_y) + toY(minF.ped_y)) * 0.5;
        ctx.fillStyle = "#0f172a";
        ctx.fillRect(mx - 34, my - 10, 68, 17);
        ctx.strokeStyle = state.sim.gt.actualNearMiss ? "#fb7185" : "#4ade80";
        ctx.strokeRect(mx - 34, my - 10, 68, 17);
        ctx.fillStyle = "#f8fafc";
        ctx.font = "700 10.5px monospace";
        ctx.textAlign = "center";
        ctx.fillText("min " + minF.dist.toFixed(2) + "u", mx, my + 2);
        ctx.textAlign = "left";
      }
    }

    // 11. Draw Near-Miss Safety Halo (4-unit radius) around robot
    const rxPx = toX(curRobotX);
    const ryPx = toY(curRobotY);
    ctx.strokeStyle = pred.rfNearMiss
      ? "rgba(239, 68, 68, 0.32)"
      : "rgba(56, 189, 248, 0.22)";
    ctx.fillStyle = pred.rfNearMiss
      ? "rgba(239, 68, 68, 0.07)"
      : "rgba(56, 189, 248, 0.04)";
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.ellipse(
      rxPx,
      ryPx,
      state.model.rollout.near_miss_threshold * sx,
      state.model.rollout.near_miss_threshold * sy,
      0,
      0,
      Math.PI * 2
    );
    ctx.fill();
    ctx.stroke();

    // 12. Draw Robot (rectangle moving horizontally +x)
    const robW = 3.2 * sx;
    const robH = 2.0 * sy;
    ctx.fillStyle = "#0ea5e9";
    ctx.strokeStyle = "#e0f2fe";
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    ctx.rect(rxPx - robW / 2, ryPx - robH / 2, robW, robH);
    ctx.fill();
    ctx.stroke();

    // Robot front bumper arrow
    ctx.fillStyle = "#fef08a";
    ctx.fillRect(rxPx + robW / 2 - 3, ryPx - robH / 2 + 2, 3, robH - 4);

    ctx.fillStyle = "#bae6fd";
    ctx.font = "700 11px sans-serif";
    ctx.fillText("ROBOT", rxPx - 18, ryPx - robH / 2 - 6);

    // 13. Draw Pedestrian (circle + heading arrow)
    const pxPx = toX(curPedX);
    const pyPx = toY(curPedY);
    const pedR = Math.max(6, 0.95 * sx);
    ctx.fillStyle = "#f97316";
    ctx.strokeStyle = "#ffedd5";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(pxPx, pyPx, pedR, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    // Heading indicator
    const hx = pxPx + Math.cos(curPedHeading) * (pedR + 8);
    const hy = pyPx - Math.sin(curPedHeading) * (pedR + 8);
    ctx.strokeStyle = "#ffedd5";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(pxPx, pyPx);
    ctx.lineTo(hx, hy);
    ctx.stroke();

    ctx.fillStyle = "#fed7aa";
    ctx.font = "700 11px sans-serif";
    ctx.fillText("PED", pxPx + pedR + 5, pyPx + 4);

    ctx.restore();
  }

  function selectCase(caseId) {
    state.activeCase = caseId;
    state.speedPct = 100;
    els.speedSlider.value = "100";

    els.presetBtns.forEach(function (btn) {
      btn.classList.toggle("active", btn.dataset.case === caseId);
    });

    const preset = getActivePreset();
    els.scenarioDesc.textContent = preset.description;
    runPrediction(true);
  }

  function bindEvents() {
    els.presetBtns.forEach(function (btn) {
      btn.addEventListener("click", function () {
        selectCase(btn.dataset.case);
      });
    });

    els.speedSlider.addEventListener("input", function () {
      state.speedPct = Number(els.speedSlider.value);
      runPrediction(true);
    });

    els.btnPredict.addEventListener("click", function () {
      runPrediction(true);
    });

    els.btnSimulate.addEventListener("click", function () {
      startSimulation();
    });

    els.btnResetSpeed.addEventListener("click", function () {
      state.speedPct = 100;
      els.speedSlider.value = "100";
      runPrediction(true);
    });

    els.toggleCv.addEventListener("change", function () {
      state.showCV = els.toggleCv.checked;
      renderCanvas();
    });

    window.addEventListener("resize", function () {
      renderCanvas();
    });
  }

  async function init() {
    bindEvents();
    try {
      const [modelRes, metricsRes] = await Promise.all([
        fetch("./model.json"),
        fetch("./metrics.json"),
      ]);
      if (!modelRes.ok || !metricsRes.ok) {
        throw new Error(
          "HTTP error loading model.json (" +
            modelRes.status +
            ") or metrics.json (" +
            metricsRes.status +
            ")"
        );
      }
      state.model = await modelRes.json();
      state.metrics = await metricsRes.json();
      state.presets = buildPresets(state.metrics);

      populateCompareTable(state.metrics);
      selectCase("A");
    } catch (err) {
      els.loadError.classList.remove("hidden");
      const fileHint =
        window.location.protocol === "file:"
          ? " Browsers block fetch() on file:// URLs — serve this folder locally with: python3 -m http.server --directory web 8000 (then open http://localhost:8000)."
          : "";
      els.loadError.textContent =
        "Failed to load model.json / metrics.json: " + err.message + "." + fileHint;
    }
  }

  init();
})();
