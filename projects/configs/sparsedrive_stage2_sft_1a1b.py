# ================ Stage-2 SFT: Module 1A + Module 1B ===================
# Faithful copy of ``sparsedrive_stage2.py`` (architecture, losses, augmentations,
# LR schedule) initialised from ``stage1.pth``, with:
#   * Module 1A (risk-stratified coarse filter): enabled at runtime through
#     SPARSEDRIVE_RISK_STRATIFIED=1 / SPARSEDRIVE_K_{STOP,SLOW,LEFT,RIGHT}
#     (exported by ``scripts/train_sft_1a1b.sh``).
#   * Module 1B (visually-grounded velocity adapter): ``use_lon_visual=True``.
#
# GPU-agnostic via environment overrides (defaults: 8 GPUs x 12 = 96, which
# matches the original 16 x 6 = 96 global batch exactly):
#   SFT_NUM_GPUS, SFT_BATCH_SIZE, SFT_NUM_EPOCHS, SFT_CKPT_INTERVAL,
#   SFT_DATA_ROOT, SFT_LOAD_FROM, SFT_FREEZE_PERCEPTION, SFT_WORKERS_PER_GPU,
#   SFT_LR (optional; otherwise linear scaling 3e-4 * global_bs / 96).
#
# Every helper below is deleted at the end so that MMCV ``Config.fromfile``
# only sees real config keys.
_base_ = ["./sparsedrive_stage2.py"]

import os as _os

_env = _os.environ
_num_gpus = int(_env.get("SFT_NUM_GPUS", "8"))
_batch_size = int(_env.get("SFT_BATCH_SIZE", "12"))
_num_epochs = int(_env.get("SFT_NUM_EPOCHS", "10"))
_ckpt_interval = int(_env.get("SFT_CKPT_INTERVAL", "2"))
_data_root = _env.get("SFT_DATA_ROOT", "data/bench2drive/")
if _data_root and not _data_root.endswith("/"):
    _data_root = _data_root + "/"
_load_from = _env.get("SFT_LOAD_FROM", "ckpt/sparsedrive_small_b2d_stage1.pth")
_freeze_perception = int(_env.get("SFT_FREEZE_PERCEPTION", "0"))
_workers_per_gpu = int(_env.get("SFT_WORKERS_PER_GPU", str(min(_batch_size, 8))))
_lr_env = _env.get("SFT_LR", "").strip()

if _num_gpus <= 0 or _batch_size <= 0 or _num_epochs <= 0 or _ckpt_interval <= 0:
    raise ValueError(
        "SFT_NUM_GPUS, SFT_BATCH_SIZE, SFT_NUM_EPOCHS and SFT_CKPT_INTERVAL "
        "must all be positive integers"
    )
if _freeze_perception not in (0, 1):
    raise ValueError("SFT_FREEZE_PERCEPTION must be 0 or 1")

# ================ schedule ===================
num_gpus = _num_gpus
batch_size = _batch_size
global_bs = num_gpus * batch_size
num_iters_per_epoch = int(234769 // global_bs)
num_epochs = _num_epochs
checkpoint_epoch_interval = min(_ckpt_interval, num_epochs)

checkpoint_config = dict(interval=num_iters_per_epoch * checkpoint_epoch_interval)
runner = dict(type="IterBasedRunner", max_iters=num_iters_per_epoch * num_epochs)
# ``eval_mode`` is inherited from the base ``evaluation`` dict via merge.
evaluation = dict(interval=num_iters_per_epoch * num_epochs)

# Linear LR scaling relative to the original global batch size of 96.
base_lr = float(_lr_env) if _lr_env else 3e-4 * (global_bs / 96.0)
optimizer = dict(lr=base_lr)

# ================ model ===================
model = dict(
    freeze_perception=bool(_freeze_perception),
    head=dict(motion_plan_head=dict(use_lon_visual=True)),
)

# ================ data ===================
data_root = _data_root
data = dict(
    samples_per_gpu=batch_size,
    workers_per_gpu=_workers_per_gpu,
    train=dict(data_root=data_root),
    val=dict(data_root=data_root, eval_config=dict(data_root=data_root)),
    test=dict(data_root=data_root, eval_config=dict(data_root=data_root)),
)

# ================ pretrained model ===================
load_from = _load_from

del _os, _env, _num_gpus, _batch_size, _num_epochs, _ckpt_interval, _data_root
del _load_from, _freeze_perception, _workers_per_gpu, _lr_env
