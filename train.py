#!/usr/bin/env python3
"""NearMiss Lab — Synthetic data generator, Random Forest trainer, and exporter.

Generates controlled synthetic pedestrian-robot orthogonal crossing scenarios,
trains a scikit-learn RandomForestClassifier, evaluates RF vs constant-velocity
(CV) baseline on held-out scenarios, and exports:
  - web/model.json
  - web/metrics.json
  - web/test_vectors.json
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier

# ---------------------------------------------------------------------------
# Fixed world, geometry, and rollout specification (shared with JS via model.json)
# ---------------------------------------------------------------------------
WORLD = {
    "width": 100.0,
    "height": 60.0,
    "crossing_x": 50.0,
    "crossing_y": 30.0,
}

CLASSES = ["continue", "slow", "turn"]

FEATURE_NAMES = [
    "ped_vx",
    "ped_vy",
    "ped_speed",
    "ped_accel",
    "ped_heading_change",
    "ped_approach_angle",
    "ped_dist_crossing",
    "robot_dist_crossing",
    "tta_diff",
    "rel_dist",
    "robot_speed",
]

ROLLOUT_CONFIG = {
    "steps": 20,
    "dt": 0.1,
    "slow_decel": 1.6,
    "slow_min_ratio": 0.4,
    "turn_rate": -0.75,
    "near_miss_threshold": 4.0,
    "collision_threshold": 1.8,
}

# Soft probabilistic ground-truth policy parameters (also exported for JS closed-loop sim)
POLICY_CONFIG = {
    "tta_center": 0.15,
    "tta_width": 1.35,
    "tta_temp": 0.34,
    "max_tta_robot": 5.5,
    "near_dist_threshold": 6.4,
    "near_dist_temp": 0.85,
    "urgent_tta_width": 0.85,
    "urgent_tta_temp": 0.30,
    "softmax_temp": 0.55,
    "ood_sudden_turn_rate": 0.05,
}

RANDOM_SEED = 42
N_TRAIN_SCENARIOS = 1600
N_TEST_SCENARIOS = 400
MAX_MODEL_BYTES = 300_000


def sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def softmax3(z0: float, z1: float, z2: float, temp: float) -> tuple[float, float, float]:
    m = max(z0, z1, z2)
    e0 = math.exp((z0 - m) / temp)
    e1 = math.exp((z1 - m) / temp)
    e2 = math.exp((z2 - m) / temp)
    s = e0 + e1 + e2
    return (e0 / s, e1 / s, e2 / s)


def wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def compute_crossing_state(
    ped_x: float,
    ped_y: float,
    ped_vx: float,
    ped_vy: float,
    robot_x: float,
    robot_speed: float,
) -> dict[str, float]:
    cx = WORLD["crossing_x"]
    cy = WORLD["crossing_y"]
    ped_speed = math.hypot(ped_vx, ped_vy)
    heading = math.atan2(ped_vy, ped_vx)
    approach_angle = wrap_angle(heading - math.pi / 2.0)

    dist_euclid = math.hypot(cx - ped_x, cy - ped_y)
    ped_dist_crossing = dist_euclid if ped_y <= cy else -dist_euclid
    robot_dist_crossing = cx - robot_x

    tta_ped = clamp(ped_dist_crossing / max(ped_speed, 0.1), -10.0, 15.0)
    tta_robot = clamp(robot_dist_crossing / max(robot_speed, 0.1), -10.0, 15.0)
    tta_diff = tta_ped - tta_robot
    rel_dist = math.hypot(ped_x - robot_x, ped_y - cy)

    return {
        "ped_speed": ped_speed,
        "heading": heading,
        "approach_angle": approach_angle,
        "ped_dist_crossing": ped_dist_crossing,
        "robot_dist_crossing": robot_dist_crossing,
        "tta_ped": tta_ped,
        "tta_robot": tta_robot,
        "tta_diff": tta_diff,
        "rel_dist": rel_dist,
    }


def policy_probabilities(
    state: dict[str, float],
    caution_offset: float = 0.0,
    dist_thresh_offset: float = 0.0,
) -> tuple[float, float, float]:
    """Soft (sigmoid/softmax) ground-truth behavior probabilities."""
    p = POLICY_CONFIG
    tta_diff = state["tta_diff"]
    tta_robot = state["tta_robot"]
    tta_ped = state["tta_ped"]
    ped_dist = state["ped_dist_crossing"]
    robot_dist = state["robot_dist_crossing"]
    approach_angle = state["approach_angle"]

    # Conflict intensity: close arrival times, both agents approaching crossing
    c_tta = sigmoid((p["tta_width"] + caution_offset - abs(tta_diff - p["tta_center"])) / p["tta_temp"])
    c_r_soon = sigmoid((p["max_tta_robot"] - tta_robot) / 0.75)
    c_p_soon = sigmoid((5.5 - tta_ped) / 0.75)
    c_r_before = sigmoid((robot_dist + 1.5) / 1.0)
    c_p_before = sigmoid((ped_dist - 0.5) / 0.8)
    conflict = c_tta * c_r_soon * c_p_soon * c_r_before * c_p_before

    # Near vs far crossing boundary (soft sigmoid)
    near_factor = sigmoid((p["near_dist_threshold"] + dist_thresh_offset - ped_dist) / p["near_dist_temp"])
    urgent_factor = sigmoid((p["urgent_tta_width"] + 0.5 * caution_offset - abs(tta_diff)) / p["urgent_tta_temp"])

    # Slight approach-angle bias: already leaning right (-angle) favors turning away (+x)
    angle_turn_bias = -0.45 * approach_angle

    z_continue = 2.6 * (1.0 - 1.55 * conflict)
    z_slow = 2.55 * conflict * (1.0 - near_factor) + 0.55 * conflict * (1.0 - urgent_factor) - 0.25 * angle_turn_bias
    z_turn = 2.85 * conflict * near_factor * (0.45 + 0.55 * urgent_factor) + 0.40 * angle_turn_bias

    return softmax3(z_continue, z_slow, z_turn, p["softmax_temp"])


def extract_features(frames: list[dict[str, float]], robot_speed_override: float | None = None) -> list[float]:
    """Build the 11-feature vector from the last 4 frames (10 Hz)."""
    assert len(frames) == 4
    dt = ROLLOUT_CONFIG["dt"]
    f0 = frames[0]
    f3 = frames[3]

    s0 = math.hypot(f0["ped_vx"], f0["ped_vy"])
    s3 = math.hypot(f3["ped_vx"], f3["ped_vy"])
    h0 = math.atan2(f0["ped_vy"], f0["ped_vx"])
    h3 = math.atan2(f3["ped_vy"], f3["ped_vx"])

    ped_accel = (s3 - s0) / (3.0 * dt)
    ped_heading_change = wrap_angle(h3 - h0)

    r_speed = float(f3["robot_speed"] if robot_speed_override is None else robot_speed_override)
    cs = compute_crossing_state(
        f3["ped_x"],
        f3["ped_y"],
        f3["ped_vx"],
        f3["ped_vy"],
        f3["robot_x"],
        r_speed,
    )

    return [
        float(f3["ped_vx"]),
        float(f3["ped_vy"]),
        float(cs["ped_speed"]),
        float(ped_accel),
        float(ped_heading_change),
        float(cs["approach_angle"]),
        float(cs["ped_dist_crossing"]),
        float(cs["robot_dist_crossing"]),
        float(cs["tta_diff"]),
        float(cs["rel_dist"]),
        float(r_speed),
    ]


def rollout_behavior(
    x0: float,
    y0: float,
    vx0: float,
    vy0: float,
    behavior_idx: int,
    cfg: dict[str, Any] = ROLLOUT_CONFIG,
) -> list[tuple[float, float]]:
    """Shared deterministic kinematics rollout (20 steps of dt=0.1s).

    Must match web/forest.js identically (float64 arithmetic).
    """
    steps = int(cfg["steps"])
    dt = float(cfg["dt"])
    slow_decel = float(cfg["slow_decel"])
    slow_min_ratio = float(cfg["slow_min_ratio"])
    turn_rate = float(cfg["turn_rate"])

    speed0 = math.hypot(vx0, vy0)
    heading = math.atan2(vy0, vx0)
    speed = speed0
    min_speed = speed0 * slow_min_ratio
    x = float(x0)
    y = float(y0)

    path: list[tuple[float, float]] = []
    for _ in range(steps):
        if behavior_idx == 1:  # slow
            speed = max(min_speed, speed - slow_decel * dt)
        elif behavior_idx == 2:  # turn
            heading += turn_rate * dt
        x += speed * math.cos(heading) * dt
        y += speed * math.sin(heading) * dt
        path.append((x, y))
    return path


def expected_rollout(
    x0: float,
    y0: float,
    vx0: float,
    vy0: float,
    probs: list[float] | np.ndarray,
    cfg: dict[str, Any] = ROLLOUT_CONFIG,
) -> tuple[list[tuple[float, float]], list[list[tuple[float, float]]]]:
    """Compute per-behavior rollouts and probability-weighted expected path."""
    paths = [rollout_behavior(x0, y0, vx0, vy0, b, cfg) for b in range(3)]
    p0, p1, p2 = float(probs[0]), float(probs[1]), float(probs[2])
    steps = int(cfg["steps"])
    exp_path: list[tuple[float, float]] = []
    for k in range(steps):
        ex = p0 * paths[0][k][0] + p1 * paths[1][k][0] + p2 * paths[2][k][0]
        ey = p0 * paths[0][k][1] + p1 * paths[1][k][1] + p2 * paths[2][k][1]
        exp_path.append((ex, ey))
    return exp_path, paths


def min_distance_to_robot(
    ped_path: list[tuple[float, float]],
    robot_x0: float,
    robot_y0: float,
    robot_speed: float,
    dt: float = ROLLOUT_CONFIG["dt"],
    ped_start: tuple[float, float] | None = None,
) -> float:
    best = float("inf")
    if ped_start is not None:
        best = min(best, math.hypot(ped_start[0] - robot_x0, ped_start[1] - robot_y0))
    for k, (px, py) in enumerate(ped_path, start=1):
        rx = robot_x0 + robot_speed * (k * dt)
        d = math.hypot(px - rx, py - robot_y0)
        if d < best:
            best = d
    return best


def generate_scenario(rng: np.random.Generator, scenario_id: int) -> dict[str, Any]:
    """Generate one independent orthogonal-crossing scenario with 4 history frames + 20 future frames."""
    dt = ROLLOUT_CONFIG["dt"]
    cx = WORLD["crossing_x"]
    cy = WORLD["crossing_y"]

    # Robot baseline speed & speed factor covering full slider range (0.2x - 1.5x, plus small 0.0-0.2x tail)
    robot_base_speed = float(rng.uniform(7.2, 8.8))
    if rng.random() < 0.05:
        speed_factor = float(rng.uniform(0.0, 0.2))
    else:
        speed_factor = float(rng.uniform(0.2, 1.5))
    robot_speed = robot_base_speed * speed_factor

    # Pedestrian nominal speed and approach angle
    ped_speed_nom = float(rng.uniform(2.7, 4.4))
    approach_angle = float(rng.uniform(-0.26, 0.26))  # +/- 15 deg around vertical (+y)
    heading_nom = math.pi / 2.0 + approach_angle

    # Distance to crossing at decision point t=0 (spans near to far)
    ped_dist_0 = float(rng.uniform(3.4, 13.5))
    ped_x0 = cx - ped_dist_0 * math.cos(heading_nom) + float(rng.normal(0.0, 0.45))
    ped_y0 = cy - ped_dist_0 * math.sin(heading_nom)

    # Robot position at decision point t=0: sample relative to pedestrian TTA so conflicts & non-conflicts are well balanced
    tta_ped_est = ped_dist_0 / ped_speed_nom
    target_tta_diff = float(rng.choice(
        [
            rng.uniform(-3.2, -1.2),  # ped arrives well before robot
            rng.uniform(-1.2, 1.3),   # conflict zone (close arrival times)
            rng.uniform(-0.7, 0.9),   # tight conflict zone
            rng.uniform(1.3, 3.6),    # robot arrives well before ped
        ]
    ))
    tta_robot_target = tta_ped_est - target_tta_diff
    robot_dist_0 = clamp(tta_robot_target * max(robot_speed, 1.5), -4.0, 42.0)
    robot_x0 = cx - robot_dist_0

    # Per-pedestrian individual traits (noise on thresholds)
    caution_offset = float(rng.normal(0.0, 0.26))
    dist_thresh_offset = float(rng.normal(0.0, 0.70))

    # Evaluate soft ground-truth policy at start of lead-in (t = -0.3s)
    vx_nom = ped_speed_nom * math.cos(heading_nom)
    vy_nom = ped_speed_nom * math.sin(heading_nom)
    lead_steps = 3
    ped_x_start = ped_x0 - vx_nom * (lead_steps * dt)
    ped_y_start = ped_y0 - vy_nom * (lead_steps * dt)
    robot_x_start = robot_x0 - robot_speed * (lead_steps * dt)

    start_state = compute_crossing_state(
        ped_x_start, ped_y_start, vx_nom, vy_nom, robot_x_start, robot_speed
    )
    true_probs = policy_probabilities(start_state, caution_offset, dist_thresh_offset)

    # Determine whether this is an OOD abrupt sudden-turn event (~5% overall, no kinematic precursor)
    is_ood_sudden_turn = False
    if true_probs[2] < 0.35 and rng.random() < (POLICY_CONFIG["ood_sudden_turn_rate"] / 0.85):
        is_ood_sudden_turn = True
        label = 2  # turn (abrupt, unobservable)
    else:
        label = int(rng.choice([0, 1, 2], p=true_probs))

    # Simulate 4 history frames (t = -0.3, -0.2, -0.1, 0.0) with subtle precursors & noise
    frames: list[dict[str, float]] = []
    px, py = ped_x_start, ped_y_start
    rx = robot_x_start
    speed = ped_speed_nom + float(rng.normal(0.0, 0.08))
    heading = heading_nom + float(rng.normal(0.0, 0.02))

    # Subtle precursor rates (zero precursor for OOD sudden-turn!)
    if is_ood_sudden_turn or label == 0:
        pre_accel = float(rng.normal(0.0, 0.22))
        pre_turn = float(rng.normal(0.0, 0.05))
    elif label == 1:  # slow: subtle early deceleration cue
        pre_accel = float(rng.uniform(-0.85, -0.20) + rng.normal(0.0, 0.18))
        pre_turn = float(rng.normal(0.0, 0.05))
    else:  # turn: subtle early heading drift cue
        pre_accel = float(rng.normal(-0.08, 0.20))
        pre_turn = float(rng.uniform(-0.34, -0.08) + rng.normal(0.0, 0.06))

    for step in range(4):
        if step > 0:
            speed = max(0.8, speed + pre_accel * dt + float(rng.normal(0.0, 0.03)))
            heading = heading + pre_turn * dt + float(rng.normal(0.0, 0.008))
            px += speed * math.cos(heading) * dt
            py += speed * math.sin(heading) * dt
            rx += robot_speed * dt
        frames.append(
            {
                "ped_x": float(px),
                "ped_y": float(py),
                "ped_vx": float(speed * math.cos(heading)),
                "ped_vy": float(speed * math.sin(heading)),
                "robot_x": float(rx),
                "robot_y": float(cy),
                "robot_speed": float(robot_speed),
            }
        )

    # Simulate 20 future ground-truth steps (t = 0.1 .. 2.0s)
    steps = int(ROLLOUT_CONFIG["steps"])
    slow_decel = float(ROLLOUT_CONFIG["slow_decel"]) * float(rng.uniform(0.88, 1.12))
    slow_min_speed = speed * float(ROLLOUT_CONFIG["slow_min_ratio"]) * float(rng.uniform(0.92, 1.08))
    turn_rate = float(ROLLOUT_CONFIG["turn_rate"]) * float(rng.uniform(0.88, 1.12))

    # For OOD abrupt turn: walks straight for 2-4 steps, then turns sharply with zero prior cue
    ood_onset_step = int(rng.integers(2, 5)) if is_ood_sudden_turn else 0
    ood_sharp_turn_rate = float(rng.uniform(-1.15, -0.85)) if is_ood_sudden_turn else turn_rate

    gt_path: list[tuple[float, float]] = []
    f_px, f_py = px, py
    f_speed = speed
    f_heading = heading
    for k in range(1, steps + 1):
        if is_ood_sudden_turn:
            if k >= ood_onset_step:
                f_heading += ood_sharp_turn_rate * dt + float(rng.normal(0.0, 0.015))
            else:
                f_heading += float(rng.normal(0.0, 0.01))
            f_speed = max(0.8, f_speed + float(rng.normal(0.0, 0.03)))
        elif label == 0:  # continue
            f_speed = max(0.8, f_speed + float(rng.normal(0.0, 0.04)))
            f_heading += float(rng.normal(0.0, 0.012))
        elif label == 1:  # slow
            f_speed = max(slow_min_speed, f_speed - slow_decel * dt + float(rng.normal(0.0, 0.03)))
            f_heading += float(rng.normal(0.0, 0.012))
        else:  # turn
            f_speed = max(0.8, f_speed + float(rng.normal(0.0, 0.03)))
            f_heading += turn_rate * dt + float(rng.normal(0.0, 0.015))

        f_px += f_speed * math.cos(f_heading) * dt
        f_py += f_speed * math.sin(f_heading) * dt
        gt_path.append((float(f_px), float(f_py)))

    actual_min_dist = min_distance_to_robot(
        gt_path,
        frames[3]["robot_x"],
        cy,
        robot_speed,
        dt=dt,
        ped_start=(frames[3]["ped_x"], frames[3]["ped_y"]),
    )

    return {
        "scenario_id": scenario_id,
        "frames": frames,
        "features": extract_features(frames),
        "label": label,
        "is_ood_sudden_turn": is_ood_sudden_turn,
        "ood_onset_step": ood_onset_step,
        "ood_sharp_turn_rate": ood_sharp_turn_rate,
        "caution_offset": caution_offset,
        "dist_thresh_offset": dist_thresh_offset,
        "robot_base_speed": robot_base_speed,
        "speed_factor": speed_factor,
        "true_probs": list(true_probs),
        "gt_path": gt_path,
        "gt_end": gt_path[-1],
        "actual_min_dist": float(actual_min_dist),
        "actual_near_miss": bool(actual_min_dist < ROLLOUT_CONFIG["near_miss_threshold"]),
    }


def export_tree_node(tree_: Any, node_id: int) -> dict[str, Any]:
    """Recursively export a scikit-learn decision tree node as a plain JSON object."""
    left_id = int(tree_.children_left[node_id])
    right_id = int(tree_.children_right[node_id])
    if left_id == -1 and right_id == -1:
        raw = tree_.value[node_id][0]
        total = float(np.sum(raw))
        probs = [float(v / total) for v in raw]
        return {"v": probs}
    return {
        "f": int(tree_.feature[node_id]),
        "t": float(tree_.threshold[node_id]),
        "l": export_tree_node(tree_, left_id),
        "r": export_tree_node(tree_, right_id),
    }


def export_model_json(
    clf: RandomForestClassifier,
    model_params: dict[str, Any],
) -> dict[str, Any]:
    trees = [export_tree_node(est.tree_, 0) for est in clf.estimators_]
    return {
        "format": "nearmiss-rf-v1",
        "classes": CLASSES,
        "feature_names": FEATURE_NAMES,
        "world": WORLD,
        "rollout": ROLLOUT_CONFIG,
        "policy": POLICY_CONFIG,
        "params": model_params,
        "trees": trees,
    }


def eval_near_miss_metrics(y_true: list[bool], y_pred: list[bool]) -> dict[str, float | int]:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t and p)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t and not p)
    fp = sum(1 for t, p in zip(y_true, y_pred) if not t and p)
    tn = sum(1 for t, p in zip(y_true, y_pred) if not t and not p)
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    false_alarm_rate = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    return {
        "recall": float(recall),
        "false_alarm_rate": float(false_alarm_rate),
        "precision": float(precision),
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
    }


def train_and_fit_within_size(
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> tuple[RandomForestClassifier, dict[str, Any], str]:
    """Train RF with spec defaults; shrink only if model.json exceeds 300 KB."""
    candidates = [
        {"n_estimators": 30, "max_depth": 7, "min_samples_leaf": 5, "random_state": RANDOM_SEED},
        {"n_estimators": 25, "max_depth": 7, "min_samples_leaf": 5, "random_state": RANDOM_SEED},
        {"n_estimators": 25, "max_depth": 6, "min_samples_leaf": 5, "random_state": RANDOM_SEED},
        {"n_estimators": 20, "max_depth": 6, "min_samples_leaf": 6, "random_state": RANDOM_SEED},
    ]
    for params in candidates:
        clf = RandomForestClassifier(**params)
        clf.fit(X_train, y_train)
        payload = export_model_json(clf, params)
        serialized = json.dumps(payload, separators=(",", ":"))
        if len(serialized.encode("utf-8")) <= MAX_MODEL_BYTES:
            return clf, params, serialized
    raise RuntimeError(f"Could not fit model.json under {MAX_MODEL_BYTES} bytes.")


def main() -> None:
    rng = np.random.default_rng(RANDOM_SEED)

    # Generate independent train and held-out test scenarios (scenario-level split, zero leakage)
    train_scenarios = [generate_scenario(rng, i) for i in range(N_TRAIN_SCENARIOS)]
    test_scenarios = [
        generate_scenario(rng, N_TRAIN_SCENARIOS + i) for i in range(N_TEST_SCENARIOS)
    ]

    X_train = np.array([s["features"] for s in train_scenarios], dtype=np.float64)
    y_train = np.array([s["label"] for s in train_scenarios], dtype=np.int64)
    X_test = np.array([s["features"] for s in test_scenarios], dtype=np.float64)
    y_test = np.array([s["label"] for s in test_scenarios], dtype=np.int64)

    clf, final_params, model_json_str = train_and_fit_within_size(X_train, y_train)
    model_bytes = len(model_json_str.encode("utf-8"))

    # Predict probabilities on held-out test scenarios
    rf_probs = clf.predict_proba(X_test)
    rf_preds = np.argmax(rf_probs, axis=1)
    rf_acc = float(np.mean(rf_preds == y_test))

    # In-distribution accuracy (excluding ~5% unobservable OOD sudden turns)
    id_mask = np.array([not s["is_ood_sudden_turn"] for s in test_scenarios], dtype=bool)
    rf_acc_id = float(np.mean(rf_preds[id_mask] == y_test[id_mask]))
    ood_count = int(np.sum(~id_mask))

    # Future-position RMSE at 2s horizon & near-miss detection (RF vs CV)
    rf_sq_errors: list[float] = []
    cv_sq_errors: list[float] = []
    actual_nm: list[bool] = []
    rf_pred_nm: list[bool] = []
    cv_pred_nm: list[bool] = []

    nm_thresh = float(ROLLOUT_CONFIG["near_miss_threshold"])
    cy = float(WORLD["crossing_y"])

    case_c_candidates: list[tuple[float, dict[str, Any], list[float], tuple[float, float]]] = []

    for idx, sc in enumerate(test_scenarios):
        f3 = sc["frames"][3]
        probs = [float(p) for p in rf_probs[idx]]
        rf_exp_path, behavior_paths = expected_rollout(
            f3["ped_x"], f3["ped_y"], f3["ped_vx"], f3["ped_vy"], probs
        )
        cv_path = behavior_paths[0]  # continue = constant velocity

        gx, gy = sc["gt_end"]
        rf_ex, rf_ey = rf_exp_path[-1]
        cv_ex, cv_ey = cv_path[-1]

        rf_sq_errors.append((rf_ex - gx) ** 2 + (rf_ey - gy) ** 2)
        cv_sq_errors.append((cv_ex - gx) ** 2 + (cv_ey - gy) ** 2)

        rf_min_d = min_distance_to_robot(
            rf_exp_path, f3["robot_x"], cy, f3["robot_speed"], ped_start=(f3["ped_x"], f3["ped_y"])
        )
        cv_min_d = min_distance_to_robot(
            cv_path, f3["robot_x"], cy, f3["robot_speed"], ped_start=(f3["ped_x"], f3["ped_y"])
        )

        actual_nm.append(sc["actual_near_miss"])
        rf_pred_nm.append(rf_min_d < nm_thresh)
        cv_pred_nm.append(cv_min_d < nm_thresh)

        # Collect actual held-out OOD abrupt-turn mispredictions for Case C
        if (
            sc["is_ood_sudden_turn"]
            and int(rf_preds[idx]) == 0
            and probs[0] >= 0.70
            and f3["robot_speed"] >= 4.5
            and 22.0 <= f3["robot_x"] <= 46.0
            and 16.0 <= f3["ped_y"] <= 26.0
        ):
            # Prefer a clear, visually dramatic misprediction with high continue confidence
            pos_err = math.hypot(rf_ex - gx, rf_ey - gy)
            score = probs[0] * 5.0 + pos_err
            case_c_candidates.append((score, sc, probs, (rf_ex, rf_ey)))

    rf_rmse = float(math.sqrt(float(np.mean(rf_sq_errors))))
    cv_rmse = float(math.sqrt(float(np.mean(cv_sq_errors))))

    rf_nm_stats = eval_near_miss_metrics(actual_nm, rf_pred_nm)
    cv_nm_stats = eval_near_miss_metrics(actual_nm, cv_pred_nm)

    # Select Case C from actual held-out OOD abrupt-turn mispredictions
    if not case_c_candidates:
        # Relax visual bounds if needed, still strictly held-out OOD misprediction
        for idx, sc in enumerate(test_scenarios):
            if sc["is_ood_sudden_turn"] and int(rf_preds[idx]) != 2:
                f3 = sc["frames"][3]
                probs = [float(p) for p in rf_probs[idx]]
                rf_exp_path, _ = expected_rollout(
                    f3["ped_x"], f3["ped_y"], f3["ped_vx"], f3["ped_vy"], probs
                )
                case_c_candidates.append((probs[0], sc, probs, rf_exp_path[-1]))

    case_c_candidates.sort(key=lambda item: item[0], reverse=True)
    _, case_c_sc, case_c_probs, case_c_exp_end = case_c_candidates[0]

    case_c_export = {
        "scenario_id": int(case_c_sc["scenario_id"]),
        "frames": case_c_sc["frames"],
        "robot_base_speed": float(case_c_sc["frames"][3]["robot_speed"]),
        "true_label": CLASSES[case_c_sc["label"]],
        "rf_predicted_label": CLASSES[int(np.argmax(case_c_probs))],
        "rf_probs": case_c_probs,
        "ood_onset_step": int(case_c_sc["ood_onset_step"]),
        "ood_sharp_turn_rate": float(case_c_sc["ood_sharp_turn_rate"]),
        "actual_min_dist": float(case_c_sc["actual_min_dist"]),
        "actual_end": [float(case_c_sc["gt_end"][0]), float(case_c_sc["gt_end"][1])],
        "rf_expected_end": [float(case_c_exp_end[0]), float(case_c_exp_end[1])],
        "diagnosis": "No kinematic precursor before t=0 -> unpredictable from motion history alone.",
    }

    # Export 50 held-out test vectors for JS parity gate
    # Include Case C + 49 evenly spaced held-out scenarios
    vec_indices = [int(i) for i in np.linspace(0, len(test_scenarios) - 1, 50, dtype=int)]
    test_vectors = []
    for idx in vec_indices:
        sc = test_scenarios[idx]
        f3 = sc["frames"][3]
        probs = [float(p) for p in rf_probs[idx]]
        rf_exp_path, _ = expected_rollout(
            f3["ped_x"], f3["ped_y"], f3["ped_vx"], f3["ped_vy"], probs
        )
        test_vectors.append(
            {
                "scenario_id": int(sc["scenario_id"]),
                "features": [float(x) for x in sc["features"]],
                "state": {
                    "ped_x": float(f3["ped_x"]),
                    "ped_y": float(f3["ped_y"]),
                    "ped_vx": float(f3["ped_vx"]),
                    "ped_vy": float(f3["ped_vy"]),
                },
                "expected_probs": probs,
                "expected_pos_2s": [float(rf_exp_path[-1][0]), float(rf_exp_path[-1][1])],
            }
        )

    # Class distribution summary
    train_dist = {CLASSES[c]: int(np.sum(y_train == c)) for c in range(3)}
    test_dist = {CLASSES[c]: int(np.sum(y_test == c)) for c in range(3)}

    metrics = {
        "dataset": {
            "train_scenarios": N_TRAIN_SCENARIOS,
            "test_scenarios": N_TEST_SCENARIOS,
            "train_class_counts": train_dist,
            "test_class_counts": test_dist,
            "test_ood_sudden_turn_count": ood_count,
            "test_actual_near_miss_count": int(sum(actual_nm)),
            "speed_factor_range": [0.0, 1.5],
            "primary_speed_factor_range": [0.2, 1.5],
        },
        "model": {
            "type": "RandomForestClassifier",
            "params": final_params,
            "model_json_bytes": model_bytes,
            "feature_count": len(FEATURE_NAMES),
        },
        "rf": {
            "classification_accuracy": rf_acc,
            "in_distribution_accuracy": rf_acc_id,
            "rmse_2s": rf_rmse,
            "near_miss_recall": rf_nm_stats["recall"],
            "near_miss_false_alarm_rate": rf_nm_stats["false_alarm_rate"],
            "near_miss_precision": rf_nm_stats["precision"],
            "near_miss_confusion": {
                "tp": rf_nm_stats["tp"],
                "fn": rf_nm_stats["fn"],
                "fp": rf_nm_stats["fp"],
                "tn": rf_nm_stats["tn"],
            },
        },
        "cv": {
            "classification_accuracy": float(np.mean(y_test == 0)),
            "rmse_2s": cv_rmse,
            "near_miss_recall": cv_nm_stats["recall"],
            "near_miss_false_alarm_rate": cv_nm_stats["false_alarm_rate"],
            "near_miss_precision": cv_nm_stats["precision"],
            "near_miss_confusion": {
                "tp": cv_nm_stats["tp"],
                "fn": cv_nm_stats["fn"],
                "fp": cv_nm_stats["fp"],
                "tn": cv_nm_stats["tn"],
            },
        },
        "case_c_heldout": case_c_export,
    }

    web_dir = Path(__file__).resolve().parent / "web"
    web_dir.mkdir(parents=True, exist_ok=True)

    (web_dir / "model.json").write_text(model_json_str, encoding="utf-8")
    (web_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    (web_dir / "test_vectors.json").write_text(
        json.dumps({"count": len(test_vectors), "vectors": test_vectors}, indent=2) + "\n",
        encoding="utf-8",
    )

    print("=== NearMiss Lab Training Summary ===")
    print(f"Train scenarios: {N_TRAIN_SCENARIOS} | Held-out test scenarios: {N_TEST_SCENARIOS} (OOD sudden-turn: {ood_count})")
    print(f"Train class counts: {train_dist}")
    print(f"Test  class counts: {test_dist} | Actual near-misses: {sum(actual_nm)}/{N_TEST_SCENARIOS}")
    print(f"Model params: {final_params} | model.json size: {model_bytes:,} bytes ({model_bytes/1024:.1f} KB)")
    print(f"RF behavior accuracy (all held-out): {rf_acc*100:.2f}% | (in-dist only): {rf_acc_id*100:.2f}%")
    print(f"2s Future-Position RMSE -> RF: {rf_rmse:.4f} | CV: {cv_rmse:.4f} (improvement: {(1 - rf_rmse/cv_rmse)*100:.1f}%)")
    print(
        f"Near-miss (<{nm_thresh:.1f}u) -> "
        f"RF recall: {rf_nm_stats['recall']*100:.2f}%, FAR: {rf_nm_stats['false_alarm_rate']*100:.2f}% | "
        f"CV recall: {cv_nm_stats['recall']*100:.2f}%, FAR: {cv_nm_stats['false_alarm_rate']*100:.2f}%"
    )
    print(
        f"Case C held-out OOD scenario #{case_c_export['scenario_id']}: "
        f"true={case_c_export['true_label']}, RF pred={case_c_export['rf_predicted_label']} "
        f"(probs={[round(p, 3) for p in case_c_export['rf_probs']]})"
    )


if __name__ == "__main__":
    main()
