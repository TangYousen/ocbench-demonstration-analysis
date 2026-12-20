"""OCBench offline dataset diagnostics, independently implemented from the public API.
This is not the original M3 training or expert-generation implementation.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def episode_bounds(terminals, n_actions):
    """Return half-open action ranges. Reject incomplete or ambiguous shards."""
    terminal = np.asarray(terminals).reshape(-1)
    if len(terminal) != n_actions or not np.isin(terminal, [0, 1]).all():
        raise ValueError("terminals must be binary and aligned with actions")
    stops = np.flatnonzero(terminal) + 1
    if not len(stops) or stops[-1] != n_actions:
        raise ValueError("expected completed episodes ending in a terminal flag")
    return list(zip(np.r_[0, stops[:-1]], stops))


def audit(path, gripper_index, threshold, success_reward, success_only=False):
    with np.load(path, allow_pickle=False) as f:
        actions = np.asarray(f["actions"])
        observations = np.asarray(f["observations"])
        rewards = np.asarray(f["rewards"]).reshape(-1)
        bounds = episode_bounds(f["terminals"], len(actions))
        if actions.ndim != 2 or observations.ndim != 2:
            raise ValueError("expected 2D state observations and actions")
        if len(rewards) != len(actions):
            raise ValueError("rewards must align with actions")
        if len(observations) not in (len(actions), len(actions) + len(bounds)):
            raise ValueError("unsupported observation interval or observation layout")
        if not all(np.isfinite(x).all() for x in (observations, actions, rewards)):
            raise ValueError("nonfinite data")
        if not -actions.shape[1] <= gripper_index < actions.shape[1]:
            raise ValueError("invalid gripper index")
        successes = [bool(np.any(rewards[a:b] >= success_reward)) for a,b in bounds]
        lengths, changes, first_switch = [], [], []
        for (a,b), success in zip(bounds, successes):
            if success_only and not success:
                continue
            lengths.append(b-a)
            state = actions[a:b, gripper_index] >= threshold
            indices = np.flatnonzero(state[1:] != state[:-1]) + 1
            changes.append(len(indices))
            if len(indices):
                first_switch.append(float(indices[0] / (b-a)))
        return {
            "file": str(path), "episodes_total": len(bounds),
            "reward_threshold_successes": sum(successes),
            "reward_threshold_success_rate": sum(successes)/len(bounds),
            "episodes_analyzed": len(lengths), "transitions_analyzed": sum(lengths),
            "mean_episode_length": float(np.mean(lengths)) if lengths else None,
            "mean_gripper_threshold_switches": float(np.mean(changes)) if changes else None,
            "median_first_switch_fraction": float(np.median(first_switch)) if first_switch else None,
            "gripper_index": gripper_index, "gripper_threshold": threshold,
            "success_reward": success_reward, "success_only": success_only,
            "note": "Reward threshold is a proxy for success; gripper switch is not a physical grasp event."
        }


def gaps(path):
    """Read dataset,width,updates,success_rate CSV; compare matched checkpoints."""
    groups = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            key = (row["dataset"], int(row["updates"]))
            width, rate = int(row["width"]), float(row["success_rate"])
            if width not in (1024,4096) or not 0 <= rate <= 1:
                raise ValueError("expected widths 1024/4096 and fractional rates")
            if width in groups.setdefault(key, {}):
                raise ValueError(f"duplicate result: {key}, {width}")
            groups[key][width] = rate
    result = []
    for (name, updates), values in sorted(groups.items()):
        if set(values) != {1024,4096}:
            raise ValueError(f"missing matched model result: {name}, {updates}")
        result.append({"dataset": name, "updates":updates,
                       "small":values[1024], "large":values[4096],
                       "width_gap_pp":round(100*(values[4096]-values[1024]), 6)})
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    d = sub.add_parser("audit")
    d.add_argument("npz", type=Path)
    d.add_argument("--gripper-index", type=int, required=True)
    d.add_argument("--threshold", type=float, required=True)
    d.add_argument("--success-reward", type=float, required=True)
    d.add_argument("--success-only", action="store_true")
    g = sub.add_parser("gaps")
    g.add_argument("csv", type=Path)
    a = p.parse_args()
    result = (audit(a.npz, a.gripper_index, a.threshold, a.success_reward, a.success_only)
              if a.command == "audit" else gaps(a.csv))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
