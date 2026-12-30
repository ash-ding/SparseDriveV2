# Phase 0 Implementation Spec: Risk-Stratified Coarse Filtering (Module 1A) & Soft Safety-Aware Decoding (Module 2)

## Goal
Implement two zero-training, cleanly toggleable inference/training modules in `SparseDriveV2` (Bench2Drive branch) to address the two primary closed-loop failure modes identified in our 220-route failure analysis:
1. **Premature Mode Collapse in Coarse Filtering**: Stage 0/1 greedy `topk` drops all stopping/slow velocity anchors (`<1.5m` 3s displacement) in 94.4% of vehicle collisions and 100% of red-light/pedestrian/emergency-vehicle failures, and collapses lateral path spread in give-way scenarios.
2. **All-1024-Masked Collapse & Mode Thrashing in `decode_v2`**: Hard zeroing `torch.where(mask, 0, traj_cls)` causes `argmax` to degenerate to `index=0` in 15.76% of failed-route frames (80x higher than succeeded routes), and stateless per-frame `argmax` causes severe frame-to-frame mode thrashing.

**Strict backward-compatibility requirement**: When environment variables `SPARSEDRIVE_RISK_STRATIFIED` and `SPARSEDRIVE_SOFT_SAFETY` are unset or `"0"`, behavior MUST remain 100% identical to the existing code.

---

## Module 1A: Risk-Stratified Coarse Filtering (`projects/mmdet3d_plugin/models/motion/motion_blocks.py`)

### Helper Function: `risk_stratified_topk(scores, vocab, k, mode)`
Add a clean, self-contained helper function in `projects/mmdet3d_plugin/models/motion/motion_blocks.py`:
- Inputs:
  - `scores`: `Tensor[B, N]` (raw logits)
  - `vocab`:
    - if `mode == "vel"`: `Tensor[B, N, 6]` (velocity profile over 6 steps at 0.5s intervals; approx 3s displacement = `vocab.sum(dim=-1) * 0.5`)
    - if `mode == "path"`: `Tensor[B, N, 15, 2]` (ego frame: `dim 0 (x)` is lateral, `dim 1 (y)` is forward)
  - `k`: `int` (number of candidates to keep, e.g., `256` or `64` for path, `64` or `16` for vel)
- Quota logic (per batch element `b`):
  - If `mode == "vel"`:
    - `disp = vocab[b].sum(dim=-1) * 0.5`
    - Bucket 1 (`stop`): `disp < 1.5`, quota `k_stop = min(int(os.environ.get("SPARSEDRIVE_K_STOP", "2")), k)`
    - Bucket 2 (`slow`): `(disp >= 1.5) & (disp < 5.0)`, quota `k_slow = min(int(os.environ.get("SPARSEDRIVE_K_SLOW", "3")), k - len(selected))`
    - From each bucket, pick up to its quota of the highest-scoring indices (only from indices present in that bucket).
    - Fill all remaining `k - len(selected)` slots with the highest-scoring unselected indices from `[0..N-1]`.
  - If `mode == "path"`:
    - `lat_x = vocab[b, :, -1, 0]` (endpoint lateral coordinate in meters)
    - Bucket 1 (`left`): `lat_x < -1.5`, quota `k_left = min(int(os.environ.get("SPARSEDRIVE_K_LEFT", "4")), k)`
    - Bucket 2 (`right`): `lat_x > 1.5`, quota `k_right = min(int(os.environ.get("SPARSEDRIVE_K_RIGHT", "4")), k - len(selected))`
    - From each bucket, pick up to its quota of the highest-scoring indices.
    - Fill remaining `k - len(selected)` slots with the highest-scoring unselected indices.
- Return `(selected_scores, selected_indices)` of exact shape `[B, k]`, with **strictly unique indices** per batch item, sorted by descending `scores` (or bucket-first; descending `scores` is cleanest).

### Integration in `LatLonFilterModule.forward()`
In `projects/mmdet3d_plugin/models/motion/motion_blocks.py`, inside the `else:` branches of `if num_path > filter_num[0]:` and `if num_vel > filter_num[1]:`:
- If `os.environ.get("SPARSEDRIVE_RISK_STRATIFIED", "0") == "1"`:
  - Call `risk_stratified_topk(path_scores, path_vocab, filter_num[0], mode="path")` and `risk_stratified_topk(vel_scores, vel_vocab, filter_num[1], mode="vel")`.
- Otherwise, keep the existing `torch.topk(...)` unchanged.

---

## Module 2: Soft Safety-Aware & Temporally-Consistent Decoding (`projects/mmdet3d_plugin/models/motion/decoder.py` & `leaderboard/team_code/sparsedrive_b2d_agent.py`)

### Helper Function: `compute_soft_safety_scores(...)` in `decoder.py`
Implement a pure PyTorch helper function (so it can be directly unit-tested without CARLA/MMCV):
- Inputs:
  - `traj_cls_raw`: `Tensor[M]` (sigmoid probabilities in `[0, 1]`, `M = 1024`)
  - `traj_reg`: `Tensor[M, T, 2]` (candidate trajectories in ego/lidar frame)
  - `step_col`: `Tensor[M, S]` (float/bool, `1.0` if candidate `m` collides with any predicted agent at step `s in 0..S-1`, where `S = rescore_step = 4`)
  - `prev_traj_local`: `Optional[Tensor[T, 2]]` (previous frame's selected trajectory transformed into current ego/lidar frame, or `None`)
  - Hyperparams (read from env vars when called in `decode_v2`):
    - `lambda_col`: float, default `10.0` (`SPARSEDRIVE_LAMBDA_COL`)
    - `col_gamma`: float, default `0.5` (`SPARSEDRIVE_COL_GAMMA`)
    - `lambda_temp`: float, default `0.05` (`SPARSEDRIVE_LAMBDA_TEMP`)
    - `brake_tiebreak`: float, default `0.02` (`SPARSEDRIVE_BRAKE_TIEBREAK`)
- Formula:
  1. Time-decayed collision risk:
     - `weights = col_gamma ** torch.arange(S, device=..., dtype=torch.float32)` (so `[1.0, 0.5, 0.25, 0.125]`)
     - `col_risk = (step_col.float() * weights[None, :]).sum(dim=-1)` (`Tensor[M]`)
  2. Base log-score minus collision penalty:
     - `soft_score = torch.log(traj_cls_raw.float().clamp(min=1e-6)) - lambda_col * col_risk`
  3. All-colliding least-harm brake tie-breaker:
     - If `(col_risk > 0).all()`:
       - `end_dist = torch.norm(traj_reg[:, -1, :].float(), dim=-1)`
       - `soft_score = soft_score - brake_tiebreak * end_dist`
  4. Temporal smoothness penalty (if `prev_traj_local is not None`):
     - `temp_dist = torch.norm(traj_reg.float() - prev_traj_local.float().unsqueeze(0), dim=-1).mean(dim=-1)`
     - `soft_score = soft_score - lambda_temp * temp_dist`
- Return `soft_score`, `col_risk`.

### Integration in `V13LatLonTrajDecoder.decode_v2()`
- Pass `data=data` into `decode_v2` (optional default `None`).
- When `self.rescore` and `os.environ.get("SPARSEDRIVE_SOFT_SAFETY", "0") == "1"`:
  - Compute `step_col = col_mask[b][..., :self.rescore_step].any(dim=-2).flatten(0, 1).float()` (`[M, rescore_step]`).
  - Keep `rescore_col_masks[b] = step_col.any(dim=-1).detach().cpu().bool()` for diagnostic logging compatibility.
  - Extract `prev_traj_local` from `data.get("prev_traj_local", None)` if `isinstance(data, dict)` (move to same device as `traj_reg`, handle batch dim if present).
  - Call `soft_score, col_risk = compute_soft_safety_scores(...)`.
  - Set `traj_mode_idx[b] = soft_score.argmax(dim=-1)`.
  - Store `soft_score` (and `col_risk`) in `debug_intermediates` (without removing any existing keys!).
- When `SPARSEDRIVE_SOFT_SAFETY != "1"`, keep the exact existing hard-zero behavior.

### Passing `prev_traj_local` in `leaderboard/team_code/sparsedrive_b2d_agent.py`
- Initialize `self.prev_traj_final = None` and `self.prev_lidar2global = None` in `setup()`.
- Before calling `self.model(return_loss=False, rescale=True, **data)`:
  - If `self.prev_traj_final is not None` and `self.prev_lidar2global is not None`:
    - Transform `self.prev_traj_final` (`[6, 2]` in previous lidar frame) to current lidar frame using `T_prev2cur = np.linalg.inv(tick_data["lidar2global"]) @ self.prev_lidar2global`:
      - Homogeneous 3D points `[x, y, 0, 1]` transformed by `T_prev2cur`, take `[:, :2]`.
      - Guard: only attach `data["prev_traj_local"] = torch.from_numpy(prev_local).float().cuda(self.gpu_rank)` if ego translation norm `< 5.0` meters (avoid stale cross-reset transforms).
- After getting `self.result`:
  - Update `self.prev_traj_final = self.result["traj_final"].detach().cpu().numpy()` (if present) and `self.prev_lidar2global = tick_data["lidar2global"].copy()`.

---

## Utility Script: `scripts/make_failed_subset_xml.py`
Create a small CLI script that reads:
- `--merged-json` (default `close_loop_log/result/merged.json`)
- `--routes-xml` (default `leaderboard/data/bench2drive220.xml`)
- `--output-xml` (default `leaderboard/data/bench2drive_failed70.xml`)
Extracts all routes where `status != "Completed"` or any infraction (excluding `min_speed_infractions`) is non-empty, writes them cleanly to `--output-xml`, and prints the count.

---

## Unit Tests: `tests/test_phase0_modules.py`
Write standalone pytest/unittest tests (no CARLA or MMCV required — import helper functions cleanly or test via pure PyTorch!) covering:
1. `risk_stratified_topk` (`mode="vel"`):
   - Even when stop/slow anchors have the lowest scores (`-100.0`), `k_stop=2` and `k_slow=3` are guaranteed to be included in the `[B, 16]` output.
   - Output indices have exact shape `[B, k]` with zero duplicates.
2. `risk_stratified_topk` (`mode="path"`):
   - Even when left (`x < -1.5`) and right (`x > 1.5`) anchors have `-100.0` scores, `k_left=4` and `k_right=4` are guaranteed to be included in `[B, 64]` with zero duplicates.
3. `compute_soft_safety_scores`:
   - Safe trajectory always beats colliding trajectory even if colliding has higher raw probability.
   - Earlier collision (`t=0`, risk `1.0`) is penalized more strictly than later collision (`t=3`, risk `0.125`).
   - All-1024-colliding scenario picks the late-colliding / slower trajectory instead of blindly returning `index=0`.
   - Temporal smoothness term breaks ties in favor of trajectories closer to `prev_traj_local`.
4. `scripts/make_failed_subset_xml.py`: syntax & logic check with a tiny synthetic fixture.
