#!/usr/bin/env node
/**
 * NearMiss Lab — Python vs JavaScript Inference Parity Gate.
 * Loads web/model.json + web/test_vectors.json (50 held-out vectors),
 * runs web/forest.js, and asserts class probabilities AND 2-second expected
 * positions match Python's outputs within 1e-6 absolute tolerance.
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { createRequire } from "node:module";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const require = createRequire(import.meta.url);

const forest = require(path.join(__dirname, "web", "forest.js"));

const TOLERANCE = 1e-6;
const modelPath = path.join(__dirname, "web", "model.json");
const vectorsPath = path.join(__dirname, "web", "test_vectors.json");

const model = JSON.parse(fs.readFileSync(modelPath, "utf-8"));
const payload = JSON.parse(fs.readFileSync(vectorsPath, "utf-8"));
const vectors = payload.vectors;

if (!Array.isArray(vectors) || vectors.length < 50) {
  console.error(`FAIL: expected at least 50 test vectors, got ${vectors ? vectors.length : 0}`);
  process.exit(1);
}

let maxProbErr = 0.0;
let maxPosErr = 0.0;
let failures = 0;

for (let i = 0; i < vectors.length; i++) {
  const v = vectors[i];
  const jsProbs = forest.predictProba(model, v.features);

  for (let c = 0; c < v.expected_probs.length; c++) {
    const err = Math.abs(jsProbs[c] - v.expected_probs[c]);
    if (err > maxProbErr) maxProbErr = err;
    if (err > TOLERANCE) {
      failures++;
      console.error(
        `FAIL [vec ${i}, scenario ${v.scenario_id}] prob[${c}]: JS=${jsProbs[c]} vs Py=${v.expected_probs[c]} (err=${err})`
      );
    }
  }

  const rollout = forest.expectedRollout(
    v.state.ped_x,
    v.state.ped_y,
    v.state.ped_vx,
    v.state.ped_vy,
    jsProbs,
    model.rollout
  );
  const jsPos = rollout.expectedPos2s;

  for (let axis = 0; axis < 2; axis++) {
    const err = Math.abs(jsPos[axis] - v.expected_pos_2s[axis]);
    if (err > maxPosErr) maxPosErr = err;
    if (err > TOLERANCE) {
      failures++;
      console.error(
        `FAIL [vec ${i}, scenario ${v.scenario_id}] pos2s[${axis}]: JS=${jsPos[axis]} vs Py=${v.expected_pos_2s[axis]} (err=${err})`
      );
    }
  }
}

if (failures > 0) {
  console.error(
    `FAIL: ${failures} parity violations across ${vectors.length} vectors (maxProbErr=${maxProbErr.toExponential(3)}, maxPosErr=${maxPosErr.toExponential(3)})`
  );
  process.exit(1);
}

console.log(
  `PASS: ${vectors.length}/${vectors.length} vectors matched within ${TOLERANCE} ` +
    `(maxProbErr=${maxProbErr.toExponential(3)}, maxPosErr=${maxPosErr.toExponential(3)})`
);
