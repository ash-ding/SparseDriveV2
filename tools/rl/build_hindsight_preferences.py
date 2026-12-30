#!/usr/bin/env python3
"""Hindsight privileged reward & preference dataset builder (Phase 1, Component 2).

Pure NumPy / PyTorch: no CARLA, MMCV or MMDet imports, so the core functions are
unit-testable standalone (``tests/test_phase1_rl.py``).

Coordinate frames
-----------------
* ``privileged_gt`` (logged by ``SparseDriveAgent._collect_privileged_gt`` with
  ``SPARSEDRIVE_LOG_PRIVILEGED_GT=1``) is in *global CARLA* coordinates, which are
  left-handed.
* ``frame["ego"]["lidar2global"]`` maps the lidar frame to a *y-flipped* (right
  handed) global frame: the agent builds it as
  ``inv(lefthand_ego_to_lidar @ carla_world2lidar @ left2right)``. A CARLA
  point ``(x, y, z)`` must therefore be mapped to ``(x, -y, z)`` before applying
  ``inv(lidar2global)``.
* The resulting lidar frame is the frame of ``fine_traj_reg`` / ``traj_final``:
  ``x`` = lateral (right positive), ``y`` = forward.

Usage
-----
    python3 tools/rl/build_hindsight_preferences.py \
        --merged-json close_loop_log/result/merged.json \
        --save-dir close_loop_log/save \
        --output hindsight_prefs.pt
"""
import argparse
import glob
import json
import math
import os
import random
import re
import sys
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

__all__ = [
    "DEFAULT_HORIZON_STEPS",
    "DEFAULT_REWARD_WEIGHTS",
    "carla_xy_to_local",
    "reconstruct_future_actors_ego",
    "compute_hindsight_rewards",
    "extract_preference_pairs",
    "is_red_light_frame",
    "prev_traj_in_frame",
    "lane_ref_from_waypoint",
    "build_sample",
    "torch_load",
]

# 10 Hz frames -> 0.5 s .. 3.0 s, matching the 6 waypoints of ``fine_traj_reg``.
DEFAULT_HORIZON_STEPS = (5, 10, 15, 20, 25, 30)
FRAME_DT = 0.1

DEFAULT_REWARD_WEIGHTS = {
    "w_col": 5.0,
    "w_tl": 4.0,
    "w_prog": 0.5,
    # Disabled by default: Verify32 forensics showed that smoothness toward
    # ``prev_traj_local`` penalizes the sudden braking / turning a failure frame
    # needs. The ``r_smooth`` path is kept; override via ``weights={"w_smooth": x}``.
    "w_smooth": 0.0,
    "w_lane": 0.1,          # only used when ``lane_ref`` is given
    "col_gamma": 0.85,      # per-step decay of the collision penalty
    "col_clearance": 0.2,   # overlap if clearance < this (m)
    "tl_stop_dist": 1.5,    # allowed endpoint displacement at a red light (m)
}

SAFETY_INFRACTIONS = (
    "collisions_pedestrian",
    "collisions_vehicle",
    "collisions_layout",
    "red_light",
    "stop_infraction",
    "yield_emergency_vehicle_infractions",
)
SUCCESS_STATUSES = ("Completed", "Perfect")
IGNORED_INFRACTIONS = ("min_speed_infractions",)
COORD_RE = re.compile(r"x=([-\d\.]+),\s*y=([-\d\.]+)")


def torch_load(path):
    """``torch.load`` for trusted local traces/caches, which contain NumPy
    arrays (rejected by the ``weights_only=True`` default of torch >= 2.6)."""
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # torch < 1.13 has no ``weights_only``
        return torch.load(path, map_location="cpu")


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------
def carla_xy_to_local(xy, lidar2global, z=None) -> np.ndarray:
    """Map global CARLA ``xy`` (``[..., 2]``) into the lidar frame of
    ``lidar2global``. ``z`` (``[...]``, CARLA height) defaults to the lidar
    height so that ego pitch does not leak into ``x/y``."""
    xy = np.asarray(xy, dtype=np.float64)
    T_inv = np.linalg.inv(np.asarray(lidar2global, dtype=np.float64))
    if z is None:
        z = np.full(xy.shape[:-1], float(np.asarray(lidar2global)[2, 3]))
    z = np.broadcast_to(np.asarray(z, dtype=np.float64), xy.shape[:-1])
    pts = np.stack([xy[..., 0], -xy[..., 1], z, np.ones_like(z)], axis=-1)
    return (pts @ T_inv.T)[..., :2]


def _frame_step(frame, default):
    step = frame.get("step", default) if isinstance(frame, dict) else default
    return int(step)


def reconstruct_future_actors_ego(
    frames: Sequence[dict],
    step_idx: int,
    horizon_steps: Sequence[int] = DEFAULT_HORIZON_STEPS,
    frame_dt: float = FRAME_DT,
    include_future_actors: bool = True,
    return_meta: bool = False,
):
    """Future GT positions of nearby actors in ``frames[step_idx]``'s lidar frame.

    Args:
        frames: episode frames (10 Hz) with ``privileged_gt`` and
            ``ego["lidar2global"]``.
        step_idx: index into ``frames`` of the reference frame.
        horizon_steps: future offsets in simulation steps.
        include_future_actors: also include actors that are first observed
            after ``step_idx`` (e.g. emerging from beyond the 50 m radius);
            they are invalid before their first observation.

    Future frames are looked up by their ``step`` field (robust to dropped
    trace frames). If an actor is not observed at the target step (episode
    ended, trace frame missing, or actor left the logging radius) its position
    is extrapolated at constant velocity from its last observation:
    ``x + vx * extra_t, y + vy * extra_t``.

    Returns:
        ``actor_future_xy [A, H, 2]`` (float32), ``actor_radii [A]``
        (``hypot(extent_x, extent_y) * 0.75``), ``actor_valid [A, H]`` (bool);
        plus ``meta`` (ids / categories) if ``return_meta``.
    """
    horizon_steps = [int(h) for h in horizon_steps]
    num_h = len(horizon_steps)
    cur = frames[step_idx]
    lidar2global = np.asarray(cur["ego"]["lidar2global"], dtype=np.float64)
    cur_step = _frame_step(cur, step_idx)
    max_step = cur_step + max(horizon_steps)

    # Per-actor observation tracks, keyed by simulation step.
    tracks: Dict[int, Dict[int, dict]] = defaultdict(dict)
    order: List[int] = []
    for i in range(step_idx, len(frames)):
        frame = frames[i]
        s = _frame_step(frame, i)
        if s > max_step:
            break
        pgt = frame.get("privileged_gt") if isinstance(frame, dict) else None
        if not pgt:
            continue
        for actor in pgt.get("actors", []):
            aid = int(actor["id"])
            if aid not in tracks:
                if s != cur_step and not include_future_actors:
                    continue
                order.append(aid)
            tracks[aid][s] = actor

    num_a = len(order)
    xy = np.zeros((num_a, num_h, 2), dtype=np.float64)
    zs = np.zeros((num_a, num_h), dtype=np.float64)
    valid = np.zeros((num_a, num_h), dtype=bool)
    radii = np.zeros((num_a,), dtype=np.float64)
    categories = []
    for a, aid in enumerate(order):
        obs = tracks[aid]
        obs_steps = sorted(obs.keys())
        first = obs[obs_steps[0]]
        radii[a] = math.hypot(float(first["extent_x"]), float(first["extent_y"])) * 0.75
        categories.append(first.get("category", "vehicle"))
        for k, dt in enumerate(horizon_steps):
            target = cur_step + dt
            if target in obs:
                st = obs[target]
                xy[a, k] = (st["x"], st["y"])
                zs[a, k] = st.get("z", lidar2global[2, 3])
                valid[a, k] = True
                continue
            prior = [s for s in obs_steps if s < target]
            if not prior:
                continue  # actor not yet observed at this horizon
            st = obs[prior[-1]]
            extra_t = (target - prior[-1]) * frame_dt
            xy[a, k] = (
                float(st["x"]) + float(st["vx"]) * extra_t,
                float(st["y"]) + float(st["vy"]) * extra_t,
            )
            zs[a, k] = st.get("z", lidar2global[2, 3])
            valid[a, k] = True

    local = carla_xy_to_local(xy, lidar2global, zs) if num_a else xy
    out = (
        torch.as_tensor(local, dtype=torch.float32).reshape(num_a, num_h, 2),
        torch.as_tensor(radii, dtype=torch.float32),
        torch.as_tensor(valid, dtype=torch.bool).reshape(num_a, num_h),
    )
    if return_meta:
        return out + ({"ids": order, "categories": categories},)
    return out


# ---------------------------------------------------------------------------
# Rewards and preferences
# ---------------------------------------------------------------------------
def compute_hindsight_rewards(
    fine_traj_reg: torch.Tensor,
    actor_future_xy: torch.Tensor,
    actor_radii: torch.Tensor,
    actor_valid: torch.Tensor,
    is_red_light: bool = False,
    ego_radius: float = 1.1,
    prev_traj_local: Optional[torch.Tensor] = None,
    lane_ref: Optional[torch.Tensor] = None,
    weights: Optional[dict] = None,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Dense per-candidate hindsight reward.

    Args:
        fine_traj_reg: ``[M, T, 2]`` candidates in the lidar frame
            (x lateral, y forward).
        actor_future_xy: ``[A, T, 2]`` GT actor positions, same frame/times.
        actor_radii: ``[A]``; actor_valid: ``[A, T]`` bool.
        prev_traj_local: optional ``[T, 2]`` previous plan in this frame.
        lane_ref: optional ``[P, 2]`` lane-centre polyline points in this frame.

    Returns:
        ``rewards [M]`` and a ``components`` dict of ``[M]`` tensors.
    """
    w = dict(DEFAULT_REWARD_WEIGHTS)
    if weights:
        unknown = set(weights) - set(w)
        if unknown:
            raise KeyError(f"unknown reward weight keys: {sorted(unknown)}")
        w.update(weights)

    traj = fine_traj_reg.float()
    num_m, num_t = traj.shape[:2]
    device = traj.device
    actor_future_xy = actor_future_xy.to(device=device, dtype=torch.float32)
    actor_radii = actor_radii.to(device=device, dtype=torch.float32)
    actor_valid = actor_valid.to(device=device, dtype=torch.bool)
    if actor_future_xy.shape[0] > 0 and actor_future_xy.shape[1] != num_t:
        raise ValueError(
            f"actor horizon {actor_future_xy.shape[1]} != trajectory horizon {num_t}"
        )

    # --- collision -------------------------------------------------------
    if actor_future_xy.shape[0] > 0:
        dist = torch.norm(traj[:, None] - actor_future_xy[None], dim=-1)  # [M, A, T]
        clearance = dist - (ego_radius + actor_radii)[None, :, None]
        clearance = clearance.masked_fill(~actor_valid[None], float("inf"))
        min_clearance_t = clearance.min(dim=1).values  # [M, T]
    else:
        min_clearance_t = torch.full((num_m, num_t), float("inf"), device=device)
    overlap = min_clearance_t < w["col_clearance"]
    time_w = w["col_gamma"] ** torch.arange(num_t, device=device, dtype=torch.float32)
    r_col = -w["w_col"] * (overlap.float() * time_w[None]).sum(dim=-1)

    # --- red light / progress ---------------------------------------------
    zeros = torch.zeros(num_m, device=device)
    if is_red_light:
        end_dist = torch.norm(traj[:, -1], dim=-1)
        r_tl = -w["w_tl"] * torch.relu(end_dist - w["tl_stop_dist"]) / 10.0
        r_prog = zeros
    else:
        r_tl = zeros
        forward_disp = traj[:, -1, 1]
        r_prog = w["w_prog"] * torch.clamp(forward_disp / 20.0, -0.5, 1.0)

    # --- smoothness ---------------------------------------------------------
    if prev_traj_local is not None:
        prev = torch.as_tensor(prev_traj_local, dtype=torch.float32, device=device)
        r_smooth = -w["w_smooth"] * torch.norm(traj - prev[None], dim=-1).mean(dim=-1) / 10.0
    else:
        r_smooth = zeros

    # --- optional lane keeping ---------------------------------------------
    if lane_ref is not None and len(lane_ref) > 0:
        lane = torch.as_tensor(lane_ref, dtype=torch.float32, device=device)
        lane_dist = torch.cdist(traj.reshape(-1, 2), lane).min(dim=-1).values
        r_lane = -w["w_lane"] * lane_dist.reshape(num_m, num_t).mean(dim=-1) / 10.0
    else:
        r_lane = zeros

    rewards = r_col + r_tl + r_prog + r_smooth + r_lane
    finite_clear = torch.where(
        torch.isfinite(min_clearance_t), min_clearance_t, torch.full_like(min_clearance_t, 1e3)
    )
    components = {
        "r_col": r_col,
        "r_tl": r_tl,
        "r_prog": r_prog,
        "r_smooth": r_smooth,
        "r_lane": r_lane,
        "collides": overlap.any(dim=-1),
        "min_clearance": finite_clear.min(dim=-1).values,
    }
    return rewards, components


def extract_preference_pairs(rewards: torch.Tensor, selected_idx, min_margin: float = 0.5, num_lon: int = 16):
    """Preference record (hindsight-best vs. executed candidate) or ``None``."""
    rewards = torch.as_tensor(rewards).flatten().float()
    chosen_idx = int(rewards.argmax())
    rejected_idx = int(selected_idx)
    if not 0 <= rejected_idx < rewards.numel():
        raise IndexError(f"selected_idx {rejected_idx} out of range [0, {rewards.numel()})")
    if chosen_idx == rejected_idx:
        return None
    chosen_reward = float(rewards[chosen_idx])
    rejected_reward = float(rewards[rejected_idx])
    margin = chosen_reward - rejected_reward
    if margin < min_margin:
        return None
    chosen_row, chosen_col = divmod(chosen_idx, num_lon)
    rejected_row, rejected_col = divmod(rejected_idx, num_lon)
    return {
        "chosen_idx": chosen_idx,
        "rejected_idx": rejected_idx,
        "margin": margin,
        "chosen_reward": chosen_reward,
        "rejected_reward": rejected_reward,
        "chosen_row": chosen_row,
        "chosen_col": chosen_col,
        "rejected_row": rejected_row,
        "rejected_col": rejected_col,
    }


# ---------------------------------------------------------------------------
# Frame-level helpers
# ---------------------------------------------------------------------------
def is_red_light_frame(frame: dict) -> bool:
    pgt = frame.get("privileged_gt") or {}
    tl = pgt.get("traffic_light") or {}
    return bool(tl.get("is_at_tl", False)) and tl.get("state") == "Red"


def prev_traj_in_frame(frames, idx, max_ego_shift: float = 5.0) -> Optional[torch.Tensor]:
    """Previous frame's executed plan mapped into ``frames[idx]``'s lidar frame
    (same rule as ``SparseDriveAgent._get_prev_traj_local``)."""
    if idx <= 0:
        return None
    prev, cur = frames[idx - 1], frames[idx]
    if _frame_step(cur, idx) - _frame_step(prev, idx - 1) != 1:
        return None
    traj = prev.get("traj_final")
    if traj is None:
        return None
    T = np.linalg.inv(np.asarray(cur["ego"]["lidar2global"], dtype=np.float64)) @ np.asarray(
        prev["ego"]["lidar2global"], dtype=np.float64
    )
    if np.linalg.norm(T[:3, 3]) >= max_ego_shift:
        return None
    pts = np.asarray(torch.as_tensor(traj).float().numpy(), dtype=np.float64).reshape(-1, 2)
    pts_h = np.concatenate([pts, np.zeros((len(pts), 1)), np.ones((len(pts), 1))], axis=1)
    return torch.as_tensor((pts_h @ T.T)[:, :2], dtype=torch.float32)


def lane_ref_from_waypoint(frame, back: float = 5.0, ahead: float = 40.0, spacing: float = 1.0):
    """Straight lane-centre polyline from the privileged waypoint (``None`` in
    junctions, where a straight reference is meaningless)."""
    wp = (frame.get("privileged_gt") or {}).get("waypoint")
    if not wp or wp.get("is_junction", False):
        return None
    s = np.arange(-back, ahead + 1e-6, spacing)
    yaw = float(wp["lane_yaw"])
    xy = np.stack([wp["lane_x"] + s * math.cos(yaw), wp["lane_y"] + s * math.sin(yaw)], axis=-1)
    return torch.as_tensor(carla_xy_to_local(xy, frame["ego"]["lidar2global"]), dtype=torch.float32)


def build_sample(frames, idx, kind, min_margin=0.5, use_lane_ref=False, weights=None, meta=None):
    """Compute rewards / preference for ``frames[idx]``; ``None`` if the frame
    lacks planning intermediates or privileged GT."""
    frame = frames[idx]
    pi = frame.get("planning_intermediates") or {}
    fine = pi.get("fine_traj_reg")
    sel = pi.get("selected_idx_final")
    if fine is None or sel is None or not frame.get("privileged_gt"):
        return None
    fine = torch.as_tensor(fine).float()
    lon_filter = pi.get("lon_anchor_filter")
    num_lon = int(lon_filter.shape[0]) if lon_filter is not None else 16

    actor_xy, radii, valid, actor_meta = reconstruct_future_actors_ego(
        frames, idx, return_meta=True
    )
    red = is_red_light_frame(frame)
    prev_local = prev_traj_in_frame(frames, idx)
    lane_ref = lane_ref_from_waypoint(frame) if use_lane_ref else None
    rewards, comps = compute_hindsight_rewards(
        fine, actor_xy, radii, valid, is_red_light=red,
        prev_traj_local=prev_local, lane_ref=lane_ref, weights=weights,
    )
    pair = extract_preference_pairs(rewards, sel, min_margin=min_margin, num_lon=num_lon)
    sel_raw = pi.get("selected_idx_raw", sel)
    sample = {
        "kind": kind,
        "frame_idx": int(idx),
        "step": _frame_step(frame, idx),
        "is_red_light": red,
        "actor_future_xy": actor_xy,
        "actor_radii": radii,
        "actor_valid": valid,
        "actor_categories": actor_meta["categories"],
        "prev_traj_local": prev_local,
        "lane_ref": lane_ref,
        "num_lon": num_lon,
        "rewards": rewards.half(),
        "selected_idx": int(sel),
        "selected_idx_raw": int(sel_raw),
        "logged_raw_traj": fine[int(sel_raw)].clone(),
        "selected_collides": bool(comps["collides"][int(sel)]),
        "num_safe_candidates": int((~comps["collides"]).sum()),
        "pair": pair,
    }
    if meta:
        sample.update(meta)
    return sample


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def is_failed(record) -> bool:
    if record.get("status") not in SUCCESS_STATUSES:
        return True
    return any(
        k not in IGNORED_INFRACTIONS and len(v) > 0
        for k, v in (record.get("infractions") or {}).items()
    )


def find_trace(record, trace_map, route_trace_map):
    return trace_map.get(record.get("save_name")) or route_trace_map.get(record.get("route_id"))


def find_fail_idx(frames, inf_str, max_dist):
    m = COORD_RE.search(inf_str or "")
    if not m:
        return None
    fx, fy = float(m.group(1)), float(m.group(2))
    best_i, best_d = None, float("inf")
    for i, fr in enumerate(frames):
        ego_gt = (fr.get("privileged_gt") or {}).get("ego_gt")
        if ego_gt:
            px, py = ego_gt["x"], ego_gt["y"]
        else:  # tick_data["pos"] is also in CARLA global coordinates
            px, py = float(fr["ego"]["pos"][0]), float(fr["ego"]["pos"][1])
        d = math.hypot(px - fx, py - fy)
        if d < best_d:
            best_i, best_d = i, d
    return best_i if best_d <= max_dist else None


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Build hindsight preference dataset")
    p.add_argument("--merged-json", default="close_loop_log/result/merged.json")
    p.add_argument("--save-dir", default="close_loop_log/save")
    p.add_argument("--output", default="hindsight_prefs.pt")
    p.add_argument("--window-start", type=int, default=25, help="frames before failure")
    p.add_argument("--window-end", type=int, default=2, help="frames before failure")
    p.add_argument("--anchor-ratio", type=float, default=1.0,
                   help="#anchor frames from succeeded routes per failure frame")
    p.add_argument("--anchor-skip", type=int, default=20, help="skip first N frames of a route")
    p.add_argument("--min-margin", type=float, default=0.5)
    p.add_argument("--max-match-dist", type=float, default=10.0)
    p.add_argument("--use-lane-ref", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    rng = random.Random(args.seed)
    with open(args.merged_json) as f:
        records = json.load(f)["_checkpoint"]["records"]

    trace_map = {
        os.path.basename(os.path.dirname(p)): p
        for p in glob.glob(os.path.join(args.save_dir, "*", "full_trace.pt"))
    }
    route_trace_map = {}
    for sname, p in sorted(trace_map.items()):
        parts = sname.split("_")
        if len(parts) >= 3:
            route_trace_map["_".join(parts[:3])] = p

    samples, stats = [], Counter()
    by_inf = Counter()
    succeeded = []
    for rec in records:
        tpath = find_trace(rec, trace_map, route_trace_map)
        if not tpath:
            stats["missing_trace"] += 1
            continue
        if not is_failed(rec):
            succeeded.append((rec, tpath))
            continue
        frames = torch_load(tpath)["frames"]
        if not any(fr.get("privileged_gt") for fr in frames):
            stats["no_privileged_gt"] += 1
            print(f"[warn] {tpath}: no privileged_gt (run with SPARSEDRIVE_LOG_PRIVILEGED_GT=1)",
                  file=sys.stderr)
            continue
        stats["failed_routes"] += 1
        meta_base = {
            "save_name": os.path.basename(os.path.dirname(tpath)),
            "route_id": rec.get("route_id"),
        }
        done = set()
        for inf_key in SAFETY_INFRACTIONS:
            for inf_str in (rec.get("infractions") or {}).get(inf_key, []):
                fail_idx = find_fail_idx(frames, inf_str, args.max_match_dist)
                if fail_idx is None:
                    stats["unmatched_infractions"] += 1
                    continue
                lo = max(0, fail_idx - args.window_start)
                hi = max(lo, fail_idx - args.window_end)
                for idx in range(lo, hi + 1):
                    if idx in done:
                        continue
                    done.add(idx)
                    s = build_sample(frames, idx, "fail", args.min_margin, args.use_lane_ref,
                                     meta=dict(meta_base, infraction=inf_key, fail_idx=fail_idx))
                    if s is None:
                        stats["skipped_frames"] += 1
                        continue
                    samples.append(s)
                    by_inf[inf_key] += 1
        del frames

    n_fail = len(samples)
    n_anchor = int(round(args.anchor_ratio * n_fail))
    if succeeded and n_anchor > 0:
        per_route = Counter(rng.choice(range(len(succeeded))) for _ in range(n_anchor))
        for ri, count in sorted(per_route.items()):
            rec, tpath = succeeded[ri]
            frames = torch_load(tpath)["frames"]
            cand = [i for i in range(args.anchor_skip, len(frames)) if frames[i].get("privileged_gt")]
            if not cand:
                stats["anchor_routes_without_gt"] += 1
                continue
            meta = {"save_name": os.path.basename(os.path.dirname(tpath)),
                    "route_id": rec.get("route_id"), "infraction": None, "fail_idx": None}
            for idx in sorted(rng.sample(cand, min(count, len(cand)))):
                s = build_sample(frames, idx, "anchor", args.min_margin, args.use_lane_ref, meta=meta)
                if s is not None:
                    samples.append(s)
            del frames

    fail_s = [s for s in samples if s["kind"] == "fail"]
    pairs = [s["pair"] for s in fail_s if s["pair"] is not None]
    summary = {
        "num_samples": len(samples),
        "num_fail_frames": len(fail_s),
        "num_anchor_frames": len(samples) - len(fail_s),
        "num_pairs": len(pairs),
        "mean_margin": float(np.mean([p["margin"] for p in pairs])) if pairs else 0.0,
        "fail_selected_collides_frac": float(np.mean([s["selected_collides"] for s in fail_s])) if fail_s else 0.0,
        "fail_frames_with_safe_candidate_frac": float(np.mean([s["num_safe_candidates"] > 0 for s in fail_s])) if fail_s else 0.0,
        "fail_red_light_frames": int(sum(s["is_red_light"] for s in fail_s)),
        "frames_by_infraction": dict(by_inf),
        "stats": dict(stats),
    }
    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    torch.save({"version": 1, "config": vars(args), "reward_weights": DEFAULT_REWARD_WEIGHTS,
                "summary": summary, "samples": samples}, args.output)
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
