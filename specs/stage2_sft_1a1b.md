# Spec: Stage-2 SFT (`Module 1A + Module 1B`) Universal 8-GPU Training Recipe

## Goal
Add a clean, GPU-agnostic Stage-2 SFT training config, launcher script, dataset unpacking helper, and unit tests to train SparseDriveV2 from `stage1.pth` (100% matching the original `projects/configs/sparsedrive_stage2.py` recipe) with:
- **Module 1A (Risk-Stratified Coarse Filter)**: `SPARSEDRIVE_RISK_STRATIFIED=1`, `K_STOP=2`, `K_SLOW=3`, `K_LEFT=0`, `K_RIGHT=0` active during Stage-2 training forward passes so `traj_cls` is calibrated on injected stop/slow anchors.
- **Module 1B (Visually-Grounded Velocity Adapter)**: `use_lon_visual=True` (`ZeroInitCrossAttnAdapter` for `lon_img_adapter` and `lon_cond_adapter`).

Works identically on **8×A100 80GB**, **8×A100 40GB**, **8×H100**, or **2×L40S** via environment variables.

## Deliverables

### 1. `projects/configs/sparsedrive_stage2_sft_1a1b.py`
- Use `_base_ = ["./sparsedrive_stage2.py"]` so we stay 100% faithful to the original Stage-2 architecture, losses, augmentations, and schedules.
- Read optional environment overrides with safe defaults for 8×A100 80GB / 8×H100:
  - `SFT_NUM_GPUS` (int, default `8`)
  - `SFT_BATCH_SIZE` (int, default `12`) -> global bs = `96` (exact 1:1 match with original 16×6=96)
  - `SFT_NUM_EPOCHS` (int, default `10`)
  - `SFT_CKPT_INTERVAL` (int, default `2` epochs, so intermediate checkpoints are saved every 2 epochs)
  - `SFT_DATA_ROOT` (str, default `"data/bench2drive/"`, ensure trailing slash if non-empty)
  - `SFT_LOAD_FROM` (str, default `"ckpt/sparsedrive_small_b2d_stage1.pth"`)
  - `SFT_FREEZE_PERCEPTION` (int `0` or `1`, default `0` -> matches original `freeze_perception=False`)
  - `SFT_WORKERS_PER_GPU` (int, default `min(batch_size, 8)`)
- Recompute dependent fields cleanly:
  - `num_gpus = _num_gpus`
  - `batch_size = _batch_size`
  - `global_bs = num_gpus * batch_size`
  - `num_iters_per_epoch = int(234769 // global_bs)`
  - `num_epochs = _num_epochs`
  - `checkpoint_epoch_interval = min(_ckpt_interval, num_epochs)`
  - `checkpoint_config = dict(interval=num_iters_per_epoch * checkpoint_epoch_interval)`
  - `runner = dict(type="IterBasedRunner", max_iters=num_iters_per_epoch * num_epochs)`
  - `evaluation = dict(interval=num_iters_per_epoch * num_epochs)` (keep `eval_mode` from base)
  - Linear LR scaling relative to base global batch size 96:
    - `base_lr = 3e-4 * (global_bs / 96.0)` (unless `SFT_LR` env var is explicitly set, in which case use `float(SFT_LR)`).
    - Override `optimizer = dict(lr=base_lr)`.
  - Override `model`:
    - `freeze_perception = bool(_freeze_perception)`
    - `head = dict(motion_plan_head=dict(use_lon_visual=True))`
  - Override `data_root = _data_root` and update `data`:
    - `samples_per_gpu = batch_size`
    - `workers_per_gpu = _workers_per_gpu`
    - `train = dict(data_root=data_root)`
    - `val = dict(data_root=data_root, eval_config=dict(data_root=data_root))`
    - `test = dict(data_root=data_root, eval_config=dict(data_root=data_root))`
  - Override `load_from = _load_from`.
- Keep all helper variables prefixed with `_` (or `del` temporary vars) so MMCV `Config.fromfile()` stays clean without unexpected top-level keys. Make sure Python 3.8 compatible (no `dict | dict`, no `list[str]` without `from __future__ import annotations`).

### 2. `scripts/train_sft_1a1b.sh`
- Executable bash script (`chmod +x`), `set -euo pipefail`.
- Configurable via env vars with sensible defaults:
  - `GPUS=${GPUS:-8}`
  - `BATCH_SIZE=${BATCH_SIZE:-12}` (set `BATCH_SIZE=6` on 40GB A100)
  - `NUM_EPOCHS=${NUM_EPOCHS:-10}`
  - `CKPT_INTERVAL=${CKPT_INTERVAL:-2}`
  - `DATA_ROOT=${DATA_ROOT:-data/bench2drive/}`
  - `LOAD_FROM=${LOAD_FROM:-ckpt/sparsedrive_small_b2d_stage1.pth}`
  - `WORK_DIR=${WORK_DIR:-work_dirs/sparsedrive_stage2_sft_1a1b}`
  - `PORT=${PORT:-32220}`
- Exports Module 1A & 1B flags explicitly:
  - `SPARSEDRIVE_RISK_STRATIFIED=1`
  - `SPARSEDRIVE_K_STOP=2`
  - `SPARSEDRIVE_K_SLOW=3`
  - `SPARSEDRIVE_K_LEFT=0`
  - `SPARSEDRIVE_K_RIGHT=0`
  - `SPARSEDRIVE_LON_VISUAL=1`
  - Exports `SFT_NUM_GPUS`, `SFT_BATCH_SIZE`, `SFT_NUM_EPOCHS`, `SFT_CKPT_INTERVAL`, `SFT_DATA_ROOT`, `SFT_LOAD_FROM`, and optional `SFT_LR`, `SFT_FREEZE_PERCEPTION`, `SFT_WORKERS_PER_GPU`.
- Checks that `LOAD_FROM`, `data/infos/b2d_infos_train.pkl`, and `${DATA_ROOT}v1` exist before launching (fails fast with a clear message if missing).
- Prints a concise launch summary banner, then invokes:
  `bash ./tools/dist_train.sh projects/configs/sparsedrive_stage2_sft_1a1b.py "$GPUS" --work-dir "$WORK_DIR" --deterministic "$@"`
  (so extra flags like `--resume-from ...` or `--cfg-options ...` pass straight through).

### 3. `scripts/unpack_bench2drive.sh`
- Executable bash script (`chmod +x`), `set -euo pipefail`.
- Usage: `SRC_DIR=/home/asherding/data/bench2drive_raw DST_DIR=/scratch/bench2drive JOBS=16 bash scripts/unpack_bench2drive.sh`
- Extracts all `*.tar.gz` from `$SRC_DIR` into `$DST_DIR/v1/` in parallel (`xargs -P "$JOBS"`).
- **Idempotent / resumable**: before extracting `foo.tar.gz`, checks if `$DST_DIR/v1/foo` already exists and is non-empty (or uses a `.done` marker file in `$DST_DIR/.extracted/`), skipping already-extracted archives.
- Prints total `.tar.gz` count, extracted count, and verifies `v1` directory structure.
- Optionally creates/updates symlink `data/bench2drive -> $DST_DIR` when `LINK_INTO_REPO=1` (default `1`) and `data/bench2drive` is not a real non-empty directory.

### 4. `tests/test_sft_1a1b_config.py`
- Pure-Python + PyTorch unit tests (must run without MMCV/CARLA in local `.venv` or standard Python 3.8+):
  1. Static/exec verification of `projects/configs/sparsedrive_stage2_sft_1a1b.py` across 3 presets: `(8, 12)` -> `lr=3e-4, num_iters_per_epoch=2445, max_iters=24450`, `(8, 6)` -> `lr=1.5e-4, num_iters_per_epoch=4891, max_iters=48910`, `(2, 6)` -> `lr=3.75e-5, num_iters_per_epoch=19564`, verifying `use_lon_visual is True`, `data_root` propagation, and `load_from` override.
  2. Multi-batch (`B=12`) forward + backward test of `risk_stratified_topk` (`mode="vel"` with `K_STOP=2, K_SLOW=3`, `mode="path"` with `K_LEFT=0, K_RIGHT=0`) verifying exact shapes, uniqueness, and non-zero gradients on selected scores.
  3. DDP-safety gradient check for `ZeroInitCrossAttnAdapter`: on step 0 (`out_proj` zero-initialized), after `loss.backward()`, EVERY parameter (`norm_q`, `norm_kv`, `attn.*`, `out_proj.*`) has `p.grad is not None` (so PyTorch DDP `find_unused_parameters=False` will NOT crash), `out_proj.weight.grad` is non-zero, and after 1 optimizer step + second backward pass, `attn` and `norm_*` also receive non-zero gradients!

## Constraints
- Python 3.8 compatible everywhere.
- Do NOT modify `projects/configs/sparsedrive_stage2.py` or existing Phase 0/1 scripts.
- Run `pytest` on all tests (`tests/test_sft_1a1b_config.py` and existing `tests/`) and confirm 100% pass.
