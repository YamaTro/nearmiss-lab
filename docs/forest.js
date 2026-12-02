/**
 * NearMiss Lab — Pure JavaScript Random Forest inference & shared kinematics rollout.
 * Works both in the browser (<script src="forest.js">) and in Node (guarded CommonJS export).
 * No external dependencies.
 */
(function (root) {
  "use strict";

  function sigmoid(x) {
    if (x >= 0.0) {
      const z = Math.exp(-x);
      return 1.0 / (1.0 + z);
    }
    const z = Math.exp(x);
    return z / (1.0 + z);
  }

  function softmax3(z0, z1, z2, temp) {
    const m = Math.max(z0, z1, z2);
    const e0 = Math.exp((z0 - m) / temp);
    const e1 = Math.exp((z1 - m) / temp);
    const e2 = Math.exp((z2 - m) / temp);
    const s = e0 + e1 + e2;
    return [e0 / s, e1 / s, e2 / s];
  }

  function wrapAngle(a) {
    return ((((a + Math.PI) % (2.0 * Math.PI)) + 2.0 * Math.PI) % (2.0 * Math.PI)) - Math.PI;
  }

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  /**
   * Traverse one exported sklearn decision tree node.
   * Matches sklearn's float32 cast on input features before threshold comparison.
   */
  function predictTree(node, features) {
    let cur = node;
    while (cur.v === undefined) {
      if (Math.fround(features[cur.f]) <= cur.t) {
        cur = cur.l;
      } else {
        cur = cur.r;
      }
    }
    return cur.v;
  }

  /**
   * Predict class probabilities [P(continue), P(slow), P(turn)] using exported model.json.
   */
  function predictProba(model, features) {
    const nClasses = model.classes.length;
    const sums = new Array(nClasses).fill(0.0);
    const trees = model.trees;
    for (let i = 0; i < trees.length; i++) {
      const leaf = predictTree(trees[i], features);
      for (let c = 0; c < nClasses; c++) {
        sums[c] += leaf[c];
      }
    }
    const inv = 1.0 / trees.length;
    for (let c = 0; c < nClasses; c++) {
      sums[c] *= inv;
    }
    return sums;
  }

  /**
   * Compute crossing geometry features at a single frame.
   */
  function computeCrossingState(pedX, pedY, pedVx, pedVy, robotX, robotSpeed, world) {
    const cx = world.crossing_x;
    const cy = world.crossing_y;
    const pedSpeed = Math.hypot(pedVx, pedVy);
    const heading = Math.atan2(pedVy, pedVx);
    const approachAngle = wrapAngle(heading - Math.PI / 2.0);

    const distEuclid = Math.hypot(cx - pedX, cy - pedY);
    const pedDistCrossing = pedY <= cy ? distEuclid : -distEuclid;
    const robotDistCrossing = cx - robotX;

    const ttaPed = clamp(pedDistCrossing / Math.max(pedSpeed, 0.1), -10.0, 15.0);
    const ttaRobot = clamp(robotDistCrossing / Math.max(robotSpeed, 0.1), -10.0, 15.0);
    const ttaDiff = ttaPed - ttaRobot;
    const relDist = Math.hypot(pedX - robotX, pedY - cy);

    return {
      ped_speed: pedSpeed,
      heading: heading,
      approach_angle: approachAngle,
      ped_dist_crossing: pedDistCrossing,
      robot_dist_crossing: robotDistCrossing,
      tta_ped: ttaPed,
      tta_robot: ttaRobot,
      tta_diff: ttaDiff,
      rel_dist: relDist,
    };
  }

  /**
   * Extract the 11-feature vector from the last 4 frames (10 Hz) + optional robot speed override.
   */
  function extractFeatures(frames, model, robotSpeedOverride) {
    const dt = model.rollout.dt;
    const f0 = frames[0];
    const f3 = frames[3];

    const s0 = Math.hypot(f0.ped_vx, f0.ped_vy);
    const s3 = Math.hypot(f3.ped_vx, f3.ped_vy);
    const h0 = Math.atan2(f0.ped_vy, f0.ped_vx);
    const h3 = Math.atan2(f3.ped_vy, f3.ped_vx);

    const pedAccel = (s3 - s0) / (3.0 * dt);
    const pedHeadingChange = wrapAngle(h3 - h0);

    const rSpeed =
      robotSpeedOverride === undefined || robotSpeedOverride === null
        ? f3.robot_speed
        : robotSpeedOverride;

    const cs = computeCrossingState(
      f3.ped_x,
      f3.ped_y,
      f3.ped_vx,
      f3.ped_vy,
      f3.robot_x,
      rSpeed,
      model.world
    );

    return [
      f3.ped_vx,
      f3.ped_vy,
      cs.ped_speed,
      pedAccel,
      pedHeadingChange,
      cs.approach_angle,
      cs.ped_dist_crossing,
      cs.robot_dist_crossing,
      cs.tta_diff,
      cs.rel_dist,
      rSpeed,
    ];
  }

  /**
   * Shared deterministic kinematics rollout (20 steps of dt=0.1s).
   * Identical constants and update order to train.py.
   */
  function rolloutBehavior(x0, y0, vx0, vy0, behaviorIdx, cfg) {
    const steps = cfg.steps;
    const dt = cfg.dt;
    const slowDecel = cfg.slow_decel;
    const slowMinRatio = cfg.slow_min_ratio;
    const turnRate = cfg.turn_rate;

    const speed0 = Math.hypot(vx0, vy0);
    let heading = Math.atan2(vy0, vx0);
    let speed = speed0;
    const minSpeed = speed0 * slowMinRatio;
    let x = x0;
    let y = y0;

    const path = [];
    for (let k = 0; k < steps; k++) {
      if (behaviorIdx === 1) {
        speed = Math.max(minSpeed, speed - slowDecel * dt);
      } else if (behaviorIdx === 2) {
        heading += turnRate * dt;
      }
      x += speed * Math.cos(heading) * dt;
      y += speed * Math.sin(heading) * dt;
      path.push([x, y]);
    }
    return path;
  }

  /**
   * Compute all 3 behavior rollouts and the probability-weighted expected path.
   */
  function expectedRollout(x0, y0, vx0, vy0, probs, cfg) {
    const behaviorPaths = [
      rolloutBehavior(x0, y0, vx0, vy0, 0, cfg),
      rolloutBehavior(x0, y0, vx0, vy0, 1, cfg),
      rolloutBehavior(x0, y0, vx0, vy0, 2, cfg),
    ];
    const p0 = probs[0];
    const p1 = probs[1];
    const p2 = probs[2];
    const steps = cfg.steps;
    const expectedPath = [];
    for (let k = 0; k < steps; k++) {
      const ex =
        p0 * behaviorPaths[0][k][0] +
        p1 * behaviorPaths[1][k][0] +
        p2 * behaviorPaths[2][k][0];
      const ey =
        p0 * behaviorPaths[0][k][1] +
        p1 * behaviorPaths[1][k][1] +
        p2 * behaviorPaths[2][k][1];
      expectedPath.push([ex, ey]);
    }
    return {
      expectedPath: expectedPath,
      expectedPos2s: expectedPath[steps - 1],
      behaviorPaths: behaviorPaths,
    };
  }

  /**
   * Minimum robot-pedestrian distance over the horizon (including t=0).
   */
  function minDistanceToRobot(pedPath, robotX0, robotY0, robotSpeed, dt, pedStart) {
    let best = Infinity;
    let bestStep = 0;
    if (pedStart) {
      best = Math.hypot(pedStart[0] - robotX0, pedStart[1] - robotY0);
    }
    for (let k = 0; k < pedPath.length; k++) {
      const rx = robotX0 + robotSpeed * ((k + 1) * dt);
      const d = Math.hypot(pedPath[k][0] - rx, pedPath[k][1] - robotY0);
      if (d < best) {
        best = d;
        bestStep = k + 1;
      }
    }
    return { minDist: best, minStep: bestStep };
  }

  /**
   * Ground-truth soft probabilistic policy (mirrors train.py policy_probabilities).
   */
  function policyProbabilities(state, policyCfg, cautionOffset, distThreshOffset) {
    const p = policyCfg;
    const cOff = cautionOffset || 0.0;
    const dOff = distThreshOffset || 0.0;

    const ttaDiff = state.tta_diff;
    const ttaRobot = state.tta_robot;
    const ttaPed = state.tta_ped;
    const pedDist = state.ped_dist_crossing;
    const robotDist = state.robot_dist_crossing;
    const approachAngle = state.approach_angle;

    const cTta = sigmoid((p.tta_width + cOff - Math.abs(ttaDiff - p.tta_center)) / p.tta_temp);
    const cRSoon = sigmoid((p.max_tta_robot - ttaRobot) / 0.75);
    const cPSoon = sigmoid((5.5 - ttaPed) / 0.75);
    const cRBefore = sigmoid((robotDist + 1.5) / 1.0);
    const cPBefore = sigmoid((pedDist - 0.5) / 0.8);
    const conflict = cTta * cRSoon * cPSoon * cRBefore * cPBefore;

    const nearFactor = sigmoid((p.near_dist_threshold + dOff - pedDist) / p.near_dist_temp);
    const urgentFactor = sigmoid((p.urgent_tta_width + 0.5 * cOff - Math.abs(ttaDiff)) / p.urgent_tta_temp);

    const angleTurnBias = -0.45 * approachAngle;

    const zContinue = 2.6 * (1.0 - 1.55 * conflict);
    const zSlow =
      2.55 * conflict * (1.0 - nearFactor) +
      0.55 * conflict * (1.0 - urgentFactor) -
      0.25 * angleTurnBias;
    const zTurn =
      2.85 * conflict * nearFactor * (0.45 + 0.55 * urgentFactor) +
      0.40 * angleTurnBias;

    return softmax3(zContinue, zSlow, zTurn, p.softmax_temp);
  }

  /**
   * Full prediction bundle for UI & evaluation: RF probabilities, expected path,
   * CV baseline path, minimum distances, and probability-weighted near-miss risk.
   */
  function evaluatePrediction(model, frames, robotSpeedOverride) {
    const f3 = frames[3];
    const rSpeed =
      robotSpeedOverride === undefined || robotSpeedOverride === null
        ? f3.robot_speed
        : robotSpeedOverride;
    const features = extractFeatures(frames, model, rSpeed);
    const probs = predictProba(model, features);
    const rollout = expectedRollout(
      f3.ped_x,
      f3.ped_y,
      f3.ped_vx,
      f3.ped_vy,
      probs,
      model.rollout
    );

    const cy = model.world.crossing_y;
    const dt = model.rollout.dt;
    const nmThresh = model.rollout.near_miss_threshold;
    const startPt = [f3.ped_x, f3.ped_y];

    const rfMin = minDistanceToRobot(rollout.expectedPath, f3.robot_x, cy, rSpeed, dt, startPt);
    const cvMin = minDistanceToRobot(rollout.behaviorPaths[0], f3.robot_x, cy, rSpeed, dt, startPt);

    const behaviorMinDists = rollout.behaviorPaths.map(function (bp) {
      return minDistanceToRobot(bp, f3.robot_x, cy, rSpeed, dt, startPt).minDist;
    });

    // Probability-weighted near-miss risk (sum of probabilities of behaviors with min_dist < 4)
    let weightedNearMissRisk = 0.0;
    let expectedMinDistWeighted = 0.0;
    for (let b = 0; b < 3; b++) {
      expectedMinDistWeighted += probs[b] * behaviorMinDists[b];
      if (behaviorMinDists[b] < nmThresh) {
        weightedNearMissRisk += probs[b];
      }
    }

    return {
      features: features,
      probs: probs,
      expectedPath: rollout.expectedPath,
      expectedPos2s: rollout.expectedPos2s,
      behaviorPaths: rollout.behaviorPaths,
      behaviorMinDists: behaviorMinDists,
      rfMinDist: rfMin.minDist,
      rfMinStep: rfMin.minStep,
      rfNearMiss: rfMin.minDist < nmThresh,
      cvMinDist: cvMin.minDist,
      cvMinStep: cvMin.minStep,
      cvNearMiss: cvMin.minDist < nmThresh,
      weightedNearMissRisk: weightedNearMissRisk,
      expectedMinDistWeighted: expectedMinDistWeighted,
      robotSpeed: rSpeed,
    };
  }

  const api = {
    predictTree: predictTree,
    predictProba: predictProba,
    computeCrossingState: computeCrossingState,
    extractFeatures: extractFeatures,
    rolloutBehavior: rolloutBehavior,
    expectedRollout: expectedRollout,
    minDistanceToRobot: minDistanceToRobot,
    policyProbabilities: policyProbabilities,
    evaluatePrediction: evaluatePrediction,
  };

  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
  if (root) {
    root.NearMissForest = api;
  }
})(typeof globalThis !== "undefined" ? globalThis : this);
