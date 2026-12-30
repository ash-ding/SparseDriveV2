# Phase 1 Implementation Spec: CARLA Privileged GT Logging, Hindsight Preference Builder, Visually-Grounded Lon Branch (Module 1B), and Hierarchical Trajectory GRPO/DPO Trainer (Module 3)

## Overview
Phase 0 (Module 1A Risk-Stratified Coarse Filtering + Module 2 Soft Safety Decoding) rescued **20/70 (28.6%)** of failed Bench2Drive routes with zero training (+13.70 Mean DS on the 70 failed routes). The remaining failures are concentrated in red-light violations (11), hard multi-agent vehicle collisions (23), static construction layout collisions (8), and emergency vehicle yielding (4) — where safe stopping/evasive candidates ARE now present in the 1,024 fine subset, but the open-loop imitation scorer ranks unsafe moving trajectories higher.

Phase 1 builds the complete, lightweight **Offline-to-Online Closed-Loop Preference RL** pipeline (freezing ResNet-50 + FPN + DetHead + MapHead and fine-tuning ONLY `MotionPlanningHeadV13`):
1. **CARLA Privileged GT + RL Cache Collector** in `leaderboard/team_code/sparsedrive_b2d_agent.py`
2. **Hindsight Privileged Reward & Preference Dataset Builder** in `tools/rl/build_hindsight_preferences.py`
3. **Module 1B: Zero-Initialized Visual & Command Cross-Attention for the Velocity (`lon`) Branch** in `projects/mmdet3d_plugin/models/motion/motion_planning_head_v13.py` (helper in `safety_utils.py`)
4. **Module 3: Hierarchical Trajectory GRPO & DPO Loss + Trainer** in `tools/rl/rl_losses.py` and `tools/rl/train_scorer_rl.py`
5. **Comprehensive Pure-PyTorch Unit Tests** in `tests/test_phase1_rl.py`

**Strict backward-compatibility requirement**: All new runtime/model behaviors are gated behind environment variables (`SPARSEDRIVE_LOG_PRIVILEGED_GT`, `SPARSEDRIVE_LOG_RL_CACHE`, `SPARSEDRIVE_LON_VISUAL`), all defaulting to `"0"`.

---

## Component 1: CARLA Privileged GT & RL Cache Collector (`leaderboard/team_code/sparsedrive_b2d_agent.py`)

### 1.1 Privileged GT Logging (`SPARSEDRIVE_LOG_PRIVILEGED_GT=1`)
Add a helper method `_collect_privileged_gt(self)` on `SparseDriveAgent` (called inside `_record_trace_frame` only when `SPARSEDRIVE_LOG_PRIVILEGED_GT == "1"`, wrapped in `try/except` so it can never crash an evaluation):
- Use `from srunner.scenariomanager.carla_data_provider import CarlaDataProvider`:
  - `world = CarlaDataProvider.get_world()`
  - `hero = CarlaDataProvider.get_hero_actor()`
- Extract and return a compact dict `privileged_gt`:
  - `ego_gt`: `{"x", "y", "z", "yaw", "vx", "vy", "extent_x", "extent_y"}` in global CARLA coordinates.
  - `actors`: list of dicts for all `vehicle.*` and `walker.*` actors within `50.0m` of `hero` (excluding `hero.id`):
    - `id` (int), `category` (`"emergency"` if any keyword in `("ambulance", "firetruck", "police", "charger_police")` in `actor.type_id.lower()`, `"vehicle"` if `vehicle.` in `type_id`, else `"walker"`), `x`, `y`, `z`, `yaw` (radians), `vx`, `vy`, `extent_x`, `extent_y`.
  - `traffic_light`:
    - `is_at_tl`: bool (`hero.is_at_traffic_light()`)
    - `state`: str (`"Red"`, `"Yellow"`, `"Green"`, `"None"`) from `hero.get_traffic_light().get_state()` if `hero.get_traffic_light()` is not None, else `"None"`.
    - `tl_xy`: `[tl_loc.x, tl_loc.y]` if traffic light exists else `None`.
  - `waypoint`: from `world.get_map().get_waypoint(hero.get_location(), project_to_road=True)`:
    - `lane_x`, `lane_y`, `lane_yaw` (radians), `lane_width` (float), `is_junction` (bool).
- Store `frame_rec["privileged_gt"] = self._collect_privileged_gt()` when enabled.

### 1.2 Compact RL Input Cache (`SPARSEDRIVE_LOG_RL_CACHE=1`)
To allow fast offline GRPO/DPO training of `MotionPlanningHeadV13` without running CARLA during gradient updates:
- When `SPARSEDRIVE_LOG_RL_CACHE == "1"`, create `self.save_path / "rl_cache"` in `setup()`.
- Inside `run_step`, after preparing `input_data_batch` (and `tick_data`), save a lightweight per-step sample file `self.save_path / "rl_cache" / f"step_{self.step:04d}.pt"` containing ONLY the minimal CPU data needed to re-run `self.model`:
  - `imgs_jpeg`: dict of `{cam_name: jpeg_bytes}` (6 cameras encoded via `cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 90])` — ~150 KB/frame total!)
  - `metas`: `lidar2img`, `lidar2cam`, `cam_intrinsic`, `lidar2global`, `ego2global`, `command`, `local_command_xy`, `ego_status` (all numpy float32 / int).

---

## Component 2: Hindsight Privileged Reward & Preference Dataset Builder (`tools/rl/build_hindsight_preferences.py`)

Implement a standalone pure-Python/PyTorch/NumPy module + CLI script (`tools/rl/build_hindsight_preferences.py`):

### Pure-Tensor Core Functions (directly unit-testable)
1. `reconstruct_future_actors_ego(frames, step_idx, horizon_steps=(5, 10, 15, 20, 25, 30))`:
   - Given a list of episode frames (10Hz) with `privileged_gt` and `ego["lidar2global"]`, builds the future ground-truth positions/boxes of all nearby actors at `step_idx + dt` for `dt in horizon_steps` (0.5s .. 3.0s).
   - If `step_idx + dt >= len(frames)`, uses constant-velocity extrapolation from the last available frame of that actor (`x + vx * extra_t, y + vy * extra_t`).
   - Transforms all actor future `(x, y)` positions from global CARLA coordinates into `frames[step_idx]`'s local lidar/ego frame using `np.linalg.inv(frames[step_idx]["ego"]["lidar2global"])` (respecting the exact coordinate convention used by `fine_traj_reg`).
   - Returns `actor_future_xy: Tensor[A, 6, 2]`, `actor_radii: Tensor[A]` (conservative bounding radius `hypot(extent_x, extent_y) * 0.75` or oriented-box half-extents), `actor_valid: Tensor[A, 6]`.

2. `compute_hindsight_rewards(fine_traj_reg, actor_future_xy, actor_radii, actor_valid, is_red_light=False, ego_radius=1.1, prev_traj_local=None, lane_ref=None, weights=None)`:
   - Inputs:
     - `fine_traj_reg`: `Tensor[M, 6, 2]` (`M = 1024` candidate trajectories)
     - `actor_future_xy`: `Tensor[A, 6, 2]` (GT future positions of `A` nearby actors)
     - `actor_radii`: `Tensor[A]`
     - `actor_valid`: `Tensor[A, 6]` (bool)
     - `is_red_light`: `bool`
     - `prev_traj_local`: `Optional[Tensor[6, 2]]`
   - Computes dense per-candidate scalar reward `rewards: Tensor[M]` and breakdown dict `components`:
     - **Collision penalty (`r_col`)**: For each step `t in 0..5`, check minimum distance from `fine_traj_reg[:, t, :]` to all valid actors `actor_future_xy[:, t, :]` minus `(ego_radius + actor_radii)`. Any overlap (`clearance < 0.2m`) incurs time-weighted penalty `-(0.85 ** t)` (clamped/summed, multiplied by `w_col = 5.0`).
     - **Red-light compliance (`r_tl`)**: If `is_red_light` is True, penalize forward displacement beyond `1.5m`: `-w_tl * relu(end_dist - 1.5) / 10.0` (`w_tl = 4.0`).
     - **Progress (`r_prog`)**: When NOT red light, reward forward progress along `+y` (or displacement) gently: `+w_prog * clamp(forward_disp / 20.0, -0.5, 1.0)` (`w_prog = 0.5`).
     - **Smoothness (`r_smooth`)**: If `prev_traj_local` is provided, `-w_smooth * mean_l2(fine_traj_reg, prev_traj_local) / 10.0` (`w_smooth = 0.2`).
   - Returns `rewards: Tensor[M]`, `components: dict`.

3. `extract_preference_pairs(rewards, selected_idx, min_margin=0.5)`:
   - Finds `chosen_idx = int(rewards.argmax())`, `rejected_idx = int(selected_idx)`.
   - If `rewards[chosen_idx] - rewards[rejected_idx] >= min_margin`, returns a preference record with `chosen_idx`, `rejected_idx`, `margin`, `chosen_reward`, `rejected_reward`, and factorized `(chosen_row, chosen_col)` vs `(rejected_row, rejected_col)` (given `num_lon=16`).
   - Otherwise returns `None`.

### CLI Entrypoint
- Scans `--merged-json` and `--save-dir` (`close_loop_log/save/`), extracts critical failure windows `[fail_idx - 25, fail_idx - 2]` from failed routes + balanced anchor frames from succeeded routes, computes hindsight rewards & preference pairs, and saves `--output` (`hindsight_prefs.pt`) with summary statistics.

---

## Component 3: Module 1B — Visually-Grounded & Command-Conditioned Velocity Branch (`projects/mmdet3d_plugin/models/motion/safety_utils.py` & `motion_planning_head_v13.py`)

### Pure-PyTorch Module: `ZeroInitCrossAttnAdapter` in `safety_utils.py`
Implement a clean, reusable `nn.Module`:
- `ZeroInitCrossAttnAdapter(embed_dims=256, num_heads=8, dropout=0.0)`:
  - `self.norm_q = nn.LayerNorm(embed_dims)`
  - `self.norm_kv = nn.LayerNorm(embed_dims)`
  - `self.attn = nn.MultiheadAttention(embed_dims, num_heads, dropout=dropout, batch_first=True)`
  - `self.out_proj = nn.Linear(embed_dims, embed_dims)` initialized to **all zeros** (`weight = 0`, `bias = 0`)!
  - `forward(query, kv)`: returns `query + self.out_proj(self.attn(self.norm_q(query), self.norm_kv(kv), self.norm_kv(kv))[0])`.
  - **Key property**: At initialization (`step 0`), `forward(query, kv) == query` **exactly (0.0000 difference)**, yet during backpropagation `self.out_proj.weight.grad` and `self.attn` receive non-zero gradients!

### Integration in `MotionPlanningHeadV13` (`projects/mmdet3d_plugin/models/motion/motion_planning_head_v13.py`)
- In `__init__`: if `env_flag("SPARSEDRIVE_LON_VISUAL")` (or `use_lon_visual=True` kwarg):
  - Create `self.lon_img_adapter = ZeroInitCrossAttnAdapter(embed_dims=embed_dims, num_heads=8)`
  - Create `self.lon_cond_adapter = ZeroInitCrossAttnAdapter(embed_dims=embed_dims, num_heads=8)`
- In `forward`: right before `lon_agent_gnn` (when `self.use_lon_visual` is enabled):
  - Extract coarsest FPN feature map `img_kv = feature_maps[-1]` (`[B, num_cams, C, H, W]` -> permute & flatten to `[B, num_cams*H*W, C]`), and apply:
    - `lon_mode_query = self.lon_img_adapter(lon_mode_query, img_kv)`
    - `lon_mode_query = self.lon_cond_adapter(lon_mode_query, cond_embedding)`
- When `SPARSEDRIVE_LON_VISUAL` is unset or `"0"`, `MotionPlanningHeadV13` does NOT instantiate these adapters, so checkpoint loading and forward pass are 100% unchanged!

---

## Component 4: Module 3 — Hierarchical Trajectory GRPO & DPO Losses and Trainer (`tools/rl/rl_losses.py` & `tools/rl/train_scorer_rl.py`)

### Pure-PyTorch Loss Functions (`tools/rl/rl_losses.py`)
1. `hierarchical_grpo_loss(policy_logits, ref_logits, rewards, kl_beta=0.05, temperature=1.0, eps=1e-6)`:
   - Inputs:
     - `policy_logits`: `Tensor[B, M]` (fine-grained `traj_cls` logits over `M=1024` candidates)
     - `ref_logits`: `Tensor[B, M]` (detached reference logits from frozen `stage2.pth`)
     - `rewards`: `Tensor[B, M]` (hindsight rewards $R^*$)
   - Computes group-relative normalized advantages:
     - `adv = (rewards - rewards.mean(dim=-1, keepdim=True)) / (rewards.std(dim=-1, keepdim=True) + eps)`
   - Computes policy distribution `log_p = F.log_softmax(policy_logits / temperature, dim=-1)`, `p = log_p.exp()`, and `log_p_ref = F.log_softmax(ref_logits / temperature, dim=-1)`:
     - Expected advantage maximization (exact on-policy group gradient over the full discrete vocabulary!): `pg_loss = -(p * adv.detach()).sum(dim=-1).mean()`
     - KL regularization to reference: `kl = (p * (log_p - log_p_ref.detach())).sum(dim=-1).mean()`
     - Total loss: `pg_loss + kl_beta * kl`
   - Returns `(loss, metrics_dict)` with `pg_loss`, `kl`, `expected_reward = (p * rewards).sum(-1).mean()`.

2. `hierarchical_dpo_loss(policy_logits, ref_logits, chosen_idx, rejected_idx, beta=0.1, temperature=1.0)`:
   - Standard DPO loss over discrete trajectory vocabulary logits using `log_softmax`:
     - `log_p = F.log_softmax(policy_logits / temperature, dim=-1)`
     - `log_ref = F.log_softmax(ref_logits / temperature, dim=-1)`
     - `logit_diff = beta * ((log_p_c - log_ref_c) - (log_p_r - log_ref_r))`
     - `loss = -F.logsigmoid(logit_diff).mean()`
   - Returns `(loss, metrics_dict)` with `loss`, `accuracy = (logit_diff > 0).float().mean()`, `margin`.

3. `coarse_marginal_grpo_loss(lat_logits, lon_logits, ref_lat_logits, ref_lon_logits, fine_rewards, num_lat, num_lon, kl_beta=0.05)`:
   - Reshapes `fine_rewards` to `[B, num_lat, num_lon]`, computes marginal max-rewards `lat_rewards = fine_rewards.max(dim=-1).values` (`[B, num_lat]`) and `lon_rewards = fine_rewards.max(dim=-2).values` (`[B, num_lon]`), and applies `hierarchical_grpo_loss` to both `lat_logits` and `lon_logits`!
   - This directly teaches the coarse velocity & path scorers to promote safe braking/evasive anchors!

### Training Script Skeleton (`tools/rl/train_scorer_rl.py`)
Write a clean, runnable CLI training script that:
- Accepts `--config`, `--checkpoint`, `--prefs`, `--output-dir`, `--loss-type {grpo,dpo}`, `--lr 5e-5`, `--epochs 5`, `--kl-beta 0.05`, `--use-lon-visual`
- Loads SparseDriveV2 model (`strict=False` if `--use-lon-visual`) + creates a frozen reference copy (or caches `ref_logits` once upfront to halve GPU VRAM!)
- **Freezes all parameters EXCEPT `head.motion_plan_head`** (prints exact trainable vs frozen parameter counts!)
- Trains on `hindsight_prefs.pt` + `rl_cache/` frames (mixing failure preference frames with anchor KL frames), logs `pg_loss`, `kl`, `expected_reward`, and saves checkpoints cleanly to `--output-dir`.

---

## Component 5: Unit Tests (`tests/test_phase1_rl.py`)
Write comprehensive standalone unit tests (pure PyTorch + NumPy, no CARLA/MMCV required):
1. `ZeroInitCrossAttnAdapter`: verifies exact `0.0` initial perturbation (`torch.allclose(out, q, atol=1e-7)`) AND non-zero gradients on `out_proj.weight` after 1 backward step.
2. `compute_hindsight_rewards` & `reconstruct_future_actors_ego`:
   - Safe trajectory gets higher reward than colliding trajectory.
   - Under `is_red_light=True`, stopping trajectory (`<1.5m`) beats moving trajectory.
   - Constant-velocity extrapolation works cleanly when `step_idx + dt >= len(frames)`.
3. `hierarchical_grpo_loss` & `coarse_marginal_grpo_loss`:
   - Optimization loop (20 Adam steps on synthetic logits) strictly increases expected reward while keeping KL bounded.
4. `hierarchical_dpo_loss`:
   - Optimization loop drives preference accuracy from ~50% to 100% and strictly increases chosen vs rejected logit margin.
