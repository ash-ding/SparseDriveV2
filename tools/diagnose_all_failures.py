import glob, json, os, re, math
import numpy as np
import torch
from collections import Counter, defaultdict

merged = json.load(open("close_loop_log/result/merged.json"))
records = merged["_checkpoint"]["records"]

# Map save_name -> full_trace.pt path
trace_map = {}
for p in glob.glob("close_loop_log/save/*/full_trace.pt"):
    sname = os.path.basename(os.path.dirname(p))
    trace_map[sname] = p

# Also map route_id -> latest trace path as fallback
route_trace_map = {}
for sname, p in sorted(trace_map.items()):
    parts = sname.split("_")
    if len(parts) >= 3:
        rid = "_".join(parts[:3])  # RouteScenario_XXXX_rep0
        route_trace_map[rid] = p

# Load global velocity & path anchors to know full vocab range
global_vel = np.load("data/kmeans/vel_seq_K256_t30.npy")
global_path = np.load("data/kmeans/path_1m_pts_15_1024_b2d_new_ego.npy")
print(f"Global vocab shapes: path={global_path.shape}, vel={global_vel.shape}")

coord_re = re.compile(r"x=([-\d\.]+),\s*y=([-\d\.]+)")

def find_fail_step(frames, inf_str):
    m = coord_re.search(inf_str)
    if not m:
        return len(frames) - 1, None
    fx, fy = float(m.group(1)), float(m.group(2))
    best_i, best_d = len(frames) - 1, 1e9
    for i, fr in enumerate(frames):
        pos = fr["ego"]["pos"]
        # Note: CARLA pos in tick_data is [x, y] (or gps converted); check distance
        d = math.hypot(float(pos[0]) - fx, float(pos[1]) - fy)
        if d < best_d:
            best_d = d
            best_i = i
    # Fallback: check metric_info location if pos is in different frame
    if best_d > 10.0:
        for i, fr in enumerate(frames):
            mi = fr.get("metric_info", {})
            # metric_info may have ego_x/y or location
            if isinstance(mi, dict) and "x" in mi and "y" in mi:
                d = math.hypot(float(mi["x"]) - fx, float(mi["y"]) - fy)
                if d < best_d:
                    best_d = d
                    best_i = i
    return best_i, best_d

# Stats accumulators
summary = {
    "total_routes": len(records),
    "failed_routes": 0,
    "matched_traces": 0,
    "by_primary_inf": defaultdict(list),
    "mode_thrashing_fail": [],
    "mode_thrashing_succ": [],
    "rescore_flip_rate_fail": [],
    "rescore_flip_rate_succ": [],
    "rescore_all_masked_frames_fail": 0,
    "rescore_all_masked_frames_succ": 0,
    "total_frames_fail": 0,
    "total_frames_succ": 0,
}

# Detailed diagnosis per failed route
route_diagnoses = []

# Priority order for primary infraction classification
INF_PRIORITY = [
    "collisions_pedestrian",
    "collisions_vehicle",
    "collisions_layout",
    "red_light",
    "stop_infraction",
    "yield_emergency_vehicle_infractions",
    "outside_route_lanes",
    "route_dev",
    "vehicle_blocked",
    "scenario_timeouts",
]

for r in records:
    infs = {k: v for k, v in r["infractions"].items() if k != "min_speed_infractions" and len(v) > 0}
    is_fail = (r["status"] != "Completed") or (len(infs) > 0)
    sname = r["save_name"]
    rid = r["route_id"]
    tpath = trace_map.get(sname) or route_trace_map.get(rid)
    if not tpath:
        continue
    summary["matched_traces"] += 1
    data = torch.load(tpath, map_location="cpu")
    frames = data["frames"]
    if len(frames) < 5:
        continue

    # Compute temporal consistency (mode thrashing) & rescore stats across whole route
    traj_jumps = []
    rescore_flips = 0
    all_masked_cnt = 0
    for i in range(1, len(frames)):
        t_cur = frames[i]["traj_final"]
        t_prev = frames[i - 1]["traj_final"]
        if t_cur is not None and t_prev is not None:
            # endpoint L2 jump between consecutive 0.1s frames
            jump = float(torch.norm(t_cur[-1] - t_prev[-1]).item())
            traj_jumps.append(jump)
        pi = frames[i]["planning_intermediates"]
        if pi.get("selected_idx_raw") != pi.get("selected_idx_final"):
            rescore_flips += 1
        rmask = pi.get("fine_rescore_col_mask")
        if rmask is not None and bool(rmask.all().item()):
            all_masked_cnt += 1

    mean_jump = float(np.mean(traj_jumps)) if traj_jumps else 0.0
    p95_jump = float(np.percentile(traj_jumps, 95)) if traj_jumps else 0.0
    flip_rate = rescore_flips / max(len(frames), 1)

    if not is_fail:
        summary["mode_thrashing_succ"].append((mean_jump, p95_jump))
        summary["rescore_flip_rate_succ"].append(flip_rate)
        summary["rescore_all_masked_frames_succ"] += all_masked_cnt
        summary["total_frames_succ"] += len(frames)
        continue

    summary["failed_routes"] += 1
    summary["mode_thrashing_fail"].append((mean_jump, p95_jump))
    summary["rescore_flip_rate_fail"].append(flip_rate)
    summary["rescore_all_masked_frames_fail"] += all_masked_cnt
    summary["total_frames_fail"] += len(frames)

    primary_inf = f"status:{r['status']}"
    primary_str = ""
    for k in INF_PRIORITY:
        if k in infs:
            primary_inf = k
            primary_str = infs[k][0]
            break

    fail_idx, match_dist = find_fail_step(frames, primary_str)
    # Critical window: 2.5s to 0.2s before failure (25 to 2 frames before fail_idx)
    w_start = max(0, fail_idx - 25)
    w_end = max(w_start + 1, fail_idx - 1)
    win = frames[w_start:w_end]

    # Analyze multi-stage behavior in critical window
    min_fine_end_dists = []       # slowest candidate in 1024 fine subset (endpoint dist over 3s)
    chosen_end_dists = []         # chosen trajectory endpoint dist over 3s
    raw_chosen_end_dists = []     # raw chosen (before rescore) endpoint dist
    max_lat_spreads = []          # lateral spread (max - min) across 64 filtered paths at endpoint
    fine_unmasked_ratios = []     # fraction of 1024 candidates NOT masked by rescore
    win_rescore_flips = 0
    win_all_masked = 0
    win_chosen_was_masked_in_raw = 0
    win_det_front_cnts = []       # detected objects within 25m ahead, |x|<6m, score>0.3
    win_ego_speeds = []
    win_stop_cand_present = 0     # frames where fine 1024 subset has a stopping traj (< 1.5m in 3s)
    win_stop_cand_top10 = 0       # frames where stopping traj is in top-10 of fine_traj_cls_raw
    win_chosen_is_stop = 0
    stage0_has_stop_in_top64 = 0  # whether Stage 0/1 kept slow/stop vel profiles
    stage1_min_vel_means = []

    for fr in win:
        pi = fr["planning_intermediates"]
        win_ego_speeds.append(fr["ego"]["speed"])
        fine_traj = pi["fine_traj_reg"].float()  # [1024, 6, 2]
        end_dists = torch.norm(fine_traj[:, -1, :], dim=-1)  # [1024]
        min_d = float(end_dists.min().item())
        min_fine_end_dists.append(min_d)
        if min_d < 1.5:
            win_stop_cand_present += 1

        idx_raw = pi["selected_idx_raw"]
        idx_fin = pi["selected_idx_final"]
        chosen_d = float(end_dists[idx_fin].item())
        raw_d = float(end_dists[idx_raw].item())
        chosen_end_dists.append(chosen_d)
        raw_chosen_end_dists.append(raw_d)
        if chosen_d < 1.5:
            win_chosen_is_stop += 1

        # Check if any stopping traj (<1.5m) was in top-10 of fine_traj_cls_raw
        cls_raw = pi["fine_traj_cls_raw"].float()
        top10_idx = torch.topk(cls_raw, k=10).indices
        if (end_dists[top10_idx] < 1.5).any().item():
            win_stop_cand_top10 += 1

        # Lateral spread of 64 filtered paths (lat_anchor_filter: [64, 15, 2])
        lat_f = pi["lat_anchor_filter"].float()  # [64, 15, 2]
        # Lateral coordinate is x (or y depending on frame; take max of std/range on dim 0 & 1)
        # In B2D SparseDrive, forward is y (or x); check which axis has larger mean
        mean_abs = lat_f[:, -1, :].abs().mean(dim=0)
        lat_axis = 0 if mean_abs[1] > mean_abs[0] else 1
        lat_spread = float((lat_f[:, -1, lat_axis].max() - lat_f[:, -1, lat_axis].min()).item())
        max_lat_spreads.append(lat_spread)

        # Lon anchor filter [16, 6]
        lon_f = pi["lon_anchor_filter"].float()
        stage1_min_vel_means.append(float(lon_f.mean(dim=-1).min().item()))

        # Rescore stats
        rmask = pi.get("fine_rescore_col_mask")
        if rmask is not None:
            unmasked = float((~rmask).float().mean().item())
            fine_unmasked_ratios.append(unmasked)
            if bool(rmask.all().item()):
                win_all_masked += 1
            if bool(rmask[idx_raw].item()):
                win_chosen_was_masked_in_raw += 1
        if idx_raw != idx_fin:
            win_rescore_flips += 1

        # Upstream 3D det count in front corridor (score > 0.3)
        det = fr.get("det", {})
        if "boxes_3d" in det and "scores_3d" in det and len(det["scores_3d"]) > 0:
            sc = det["scores_3d"].float()
            bx = det["boxes_3d"].float()
            # boxes_3d[:, 0:2] are x, y in lidar frame
            dist = torch.norm(bx[:, :2], dim=-1)
            front_cnt = int(((sc > 0.3) & (dist < 25.0)).sum().item())
            win_det_front_cnts.append(front_cnt)
        else:
            win_det_front_cnts.append(0)

    n_win = max(len(win), 1)
    diag = {
        "route_id": rid,
        "scenario": r.get("scenario_name", ""),
        "primary_inf": primary_inf,
        "all_infs": list(infs.keys()),
        "ds": r["scores"]["score_composed"],
        "route_comp": r["scores"]["score_route"],
        "num_frames": len(frames),
        "fail_idx": fail_idx,
        "match_dist": round(match_dist, 2) if match_dist is not None else None,
        "win_avg_speed": round(float(np.mean(win_ego_speeds)), 2),
        "win_min_fine_end_dist": round(float(np.mean(min_fine_end_dists)), 2),
        "win_chosen_end_dist": round(float(np.mean(chosen_end_dists)), 2),
        "win_stop_cand_present_ratio": round(win_stop_cand_present / n_win, 2),
        "win_stop_cand_top10_ratio": round(win_stop_cand_top10 / n_win, 2),
        "win_chosen_is_stop_ratio": round(win_chosen_is_stop / n_win, 2),
        "win_lat_spread": round(float(np.mean(max_lat_spreads)), 2),
        "win_unmasked_ratio": round(float(np.mean(fine_unmasked_ratios)), 3) if fine_unmasked_ratios else 1.0,
        "win_rescore_flips": win_rescore_flips,
        "win_all_masked": win_all_masked,
        "win_det_front_avg": round(float(np.mean(win_det_front_cnts)), 2),
        "route_mean_jump": round(mean_jump, 3),
        "route_p95_jump": round(p95_jump, 3),
        "route_flip_rate": round(flip_rate, 3),
    }
    route_diagnoses.append(diag)
    summary["by_primary_inf"][primary_inf].append(diag)

print("\n================ GLOBAL CLOSED-LOOP STABILITY (FAILED vs SUCCEEDED) ================")
f_mj = np.mean([x[0] for x in summary["mode_thrashing_fail"]])
s_mj = np.mean([x[0] for x in summary["mode_thrashing_succ"]])
f_p95 = np.mean([x[1] for x in summary["mode_thrashing_fail"]])
s_p95 = np.mean([x[1] for x in summary["mode_thrashing_succ"]])
f_fr = np.mean(summary["rescore_flip_rate_fail"])
s_fr = np.mean(summary["rescore_flip_rate_succ"])
print(f"Failed routes   (n={len(summary['mode_thrashing_fail']):3d}): mean_traj_jump={f_mj:.3f}m, p95_jump={f_p95:.3f}m, rescore_flip_rate={100*f_fr:.2f}%, all_masked_frames={summary['rescore_all_masked_frames_fail']}/{summary['total_frames_fail']}")
print(f"Succeeded routes(n={len(summary['mode_thrashing_succ']):3d}): mean_traj_jump={s_mj:.3f}m, p95_jump={s_p95:.3f}m, rescore_flip_rate={100*s_fr:.2f}%, all_masked_frames={summary['rescore_all_masked_frames_succ']}/{summary['total_frames_succ']}")

print("\n================ MULTI-STAGE FAILURE ATTRIBUTION BY INFRACTION TYPE ================")
for inf_type, items in sorted(summary["by_primary_inf"].items(), key=lambda kv: -len(kv[1])):
    n = len(items)
    coarse_had_stop = sum(1 for x in items if x["win_stop_cand_present_ratio"] >= 0.5)
    coarse_dropped_stop = n - coarse_had_stop
    fine_ranked_stop_top10 = sum(1 for x in items if x["win_stop_cand_top10_ratio"] >= 0.3)
    rescore_intervened = sum(1 for x in items if x["win_rescore_flips"] > 0)
    rescore_collapsed = sum(1 for x in items if x["win_all_masked"] > 0)
    low_det = sum(1 for x in items if x["win_det_front_avg"] < 1.0)
    avg_min_d = np.mean([x["win_min_fine_end_dist"] for x in items])
    avg_cho_d = np.mean([x["win_chosen_end_dist"] for x in items])
    avg_lat_sp = np.mean([x["win_lat_spread"] for x in items])
    avg_unmask = np.mean([x["win_unmasked_ratio"] for x in items])
    print(f"\n[{inf_type}] (n={n}):")
    print(f"  Coarse 1024 subset HAD stop/slow traj (<1.5m): {coarse_had_stop}/{n} ({100*coarse_had_stop/n:.1f}%) | DROPPED stop: {coarse_dropped_stop}/{n} ({100*coarse_dropped_stop/n:.1f}%)")
    print(f"  Fine scorer ranked stop traj in top-10       : {fine_ranked_stop_top10}/{n} ({100*fine_ranked_stop_top10/n:.1f}%)")
    print(f"  Avg min_cand_dist vs chosen_dist (3s)        : {avg_min_d:.2f}m vs {avg_cho_d:.2f}m | avg lat_spread (64 paths): {avg_lat_sp:.2f}m")
    print(f"  Rescore intervened in fail window            : {rescore_intervened}/{n} ({100*rescore_intervened/n:.1f}%) | All-1024-masked collapse: {rescore_collapsed}/{n} | avg unmasked: {100*avg_unmask:.1f}%")
    print(f"  Low front det (<1 obj within 25m, sc>0.3)    : {low_det}/{n} ({100*low_det/n:.1f}%)")

# Save full JSON report for deeper drill-down
with open("close_loop_log/failure_diagnosis.json", "w") as f:
    json.dump(route_diagnoses, f, indent=2)
print("\nSaved detailed per-route diagnosis to close_loop_log/failure_diagnosis.json")
