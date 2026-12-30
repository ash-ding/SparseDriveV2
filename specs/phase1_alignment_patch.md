# Phase 1 Alignment Patch Spec (Post-Verify32 & Zero-Leakage Audit)

Target repo: `/Users/asherding/.gemini/antigravity/scratch/SparseDriveV2-B2D` (branch `feat/closed-loop-scorer-rl`).

Implement the following 4 focused, backward-compatible updates and add unit tests in `tests/test_phase1_rl.py`:

## 1. Remove Harmful Temporal Smoothness Penalty in Hindsight Reward
- File: `tools/rl/build_hindsight_preferences.py`
- Change `DEFAULT_REWARD_WEIGHTS["w_smooth"]` from `0.2` to `0.0` (consistent with Verify32 forensics showing temporal smoothness toward `prev_traj_local` penalizes sudden braking/turning on failure frames). Keep the `w_smooth` parameter and `r_smooth` code path intact so users can still override it via `weights={"w_smooth": ...}`.

## 2. Explicit Verify32 Risk-Stratified Coarse Filtering in `train_scorer_rl.py`
- File: `tools/rl/train_scorer_rl.py`
- Add CLI flags:
  - `--risk-stratified` / `--no-risk-stratified` (default: `True` when training Phase 1, or `action="store_true"`? Make `--risk-stratified` default `True` via `BooleanOptionalAction` or explicit `--no-risk-stratified` / `--k-stop` (default `2`), `--k-slow` (default `3`), `--k-left` (default `0`), `--k-right` (default `0`)). Note: Python 3.8 compatibility is REQUIRED on the GPU server (`sparsedrive` env is Python 3.8, which does NOT have `argparse.BooleanOptionalAction`!). Use `--risk-stratified` with `default=True` + `--no-risk-stratified` (`dest="risk_stratified", action="store_false"`).
- When `args.risk_stratified` is True, set the corresponding `os.environ` flags (`SPARSEDRIVE_RISK_STRATIFIED=1`, `SPARSEDRIVE_K_STOP`, `SPARSEDRIVE_K_SLOW`, `SPARSEDRIVE_K_LEFT`, `SPARSEDRIVE_K_RIGHT`) before running reference caching and training so the fine 1,024 candidate pool during GRPO/DPO/SFT matches Verify32 inference exactly.

## 3. Add Non-RL Supervised Ablation Mode (`--loss-type sft`)
- Files: `tools/rl/rl_losses.py`, `tools/rl/train_scorer_rl.py`
- Add `hierarchical_sft_loss(logits, rewards, ref_logits=None, kl_beta=0.0, temperature=1.0, ref_mask=None)` in `tools/rl/rl_losses.py`:
  - Computes cross-entropy loss toward the single hindsight-best candidate `target = rewards.argmax(dim=-1)` (i.e. `F.cross_entropy(logits / temperature, target)`), plus optional `kl_beta * masked_kl(...)` when `ref_logits is not None and kl_beta > 0`.
  - Returns `(loss, metrics_dict)` with `sft_ce`, `kl`, `expected_reward`, matching the interface of `hierarchical_grpo_loss`.
- Wire `"sft"` into `train_scorer_rl.py`'s `--loss-type` choices `["grpo", "dpo", "sft"]` for both fine `traj_cls` and coarse `lat_cls` / `lon_cls` (when `coarse_weight > 0`).

## 4. Zero-Leakage Short Training Route Slicer (`scripts/make_train_routes_xml.py`)
- Create `scripts/make_train_routes_xml.py` (Python 3.8 compatible, stdlib only):
  - Input: `--train-xml` (e.g., `leaderboard/data/routes_training.xml`), `--test-xml` (e.g., `leaderboard/data/bench2drive220.xml`), `--output` (e.g., `leaderboard/data/bench2drive_train_short150.xml`), `--max-routes` (default `150`), `--min-dist` (default `120.0`), `--max-dist` (default `260.0`), `--seed` (default `42`).
  - Slices the long multi-scenario routes in `routes_training.xml` into short Bench2Drive-style single-scenario training routes:
    - For each `<scenario>` inside a `<route>` that has a `<trigger_point x="..." y="..." .../>`, find the closest segment/window of `<waypoints>` around the trigger point (taking 2–3 waypoints spanning roughly 120–260m covering the scenario trigger point, or the nearest consecutive pair bracketing the trigger point).
    - Balance scenario types round-robin across all available scenario types (especially prioritizing safety-critical types like `EnterActorFlow`, `ConstructionObstacleTwoWays`, `OppositeVehicleTakingPriority`, `VehicleOpensDoorTwoWays`, `SignalizedJunction*`, `YieldToEmergencyVehicle`, `MergerIntoSlowTraffic`, `VanillaSignalizedTurnEncounterRedLight`, etc.) up to `--max-routes`.
    - Assign unique IDs (`train_<orig_route_id>_s<scen_idx>`).
    - **Strict Zero-Leakage Verification**: Assert that NO generated route ID matches any route ID in `--test-xml`, AND NO generated route's start waypoint `(town, x, y)` is within `20.0m` of any route's start waypoint in `--test-xml` (skip any candidate within 20m of a test start point, and raise AssertionError if any leak remains).
    - Print a clean summary of total routes generated, scenario-type breakdown, and verified `0` overlap with test XML.

## 5. Unit Tests
- Add unit tests in `tests/test_phase1_rl.py` covering:
  - `DEFAULT_REWARD_WEIGHTS["w_smooth"] == 0.0`
  - `hierarchical_sft_loss` decreases CE loss on synthetic logits and preserves KL bound
  - `train_scorer_rl.parse_args` accepts `--loss-type sft`, `--no-risk-stratified`, `--k-stop`, `--k-slow`, `--k-left`, `--k-right` (Python 3.8 compatible)
  - `make_train_routes_xml.py` slices a synthetic multi-scenario XML, balances scenarios, and rejects/skips any route overlapping a synthetic test XML within 20m.
- Run `python3 -m unittest discover -s tests -v` to confirm all tests pass.
