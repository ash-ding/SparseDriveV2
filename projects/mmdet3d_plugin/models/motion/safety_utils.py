"""Pure-PyTorch helpers for Phase 0 closed-loop safety modules.

This module intentionally depends only on ``os`` and ``torch`` so it can be
unit-tested without MMCV / MMDet / CARLA (see ``tests/test_phase0_modules.py``).

* Module 1A -- ``risk_stratified_topk``: coarse anchor filtering that reserves
  quota slots for stop/slow velocity anchors and left/right lateral paths, so
  greedy top-k cannot collapse all braking / give-way modes.
  Enabled in ``LatLonPredModuleV13`` with ``SPARSEDRIVE_RISK_STRATIFIED=1``.
* Module 2 -- ``compute_soft_safety_scores``: soft, time-decayed collision
  penalty (plus least-harm brake tie-break and temporal smoothness) that
  replaces hard zeroing of colliding candidates in ``decode_v2``.
  Enabled in ``V13LatLonTrajDecoder`` with ``SPARSEDRIVE_SOFT_SAFETY=1``.
"""
import os
from typing import Optional, Tuple

import torch

__all__ = [
    "env_flag",
    "env_float",
    "risk_stratified_topk",
    "compute_soft_safety_scores",
]

# 3s displacement thresholds (meters) for velocity buckets.
STOP_DISP_THRESH = 1.5
SLOW_DISP_THRESH = 5.0
# Endpoint lateral offset threshold (meters) for path buckets.
LATERAL_THRESH = 1.5
# Velocity vocab is sampled at 0.5s intervals (6 steps -> 3s).
VEL_DT = 0.5


def env_flag(name: str) -> bool:
    """True iff environment variable ``name`` is exactly ``"1"``."""
    return os.environ.get(name, "0") == "1"


def env_float(name: str, default: float) -> float:
    return float(os.environ.get(name, str(default)))


def _env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, str(default)))


def risk_stratified_topk(
    scores: torch.Tensor,
    vocab: torch.Tensor,
    k: int,
    mode: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Top-k selection with guaranteed per-bucket quotas.

    Args:
        scores: ``[B, N]`` raw logits.
        vocab: ``[B, N, 6]`` velocity profiles if ``mode == "vel"``, or
            ``[B, N, P, 2]`` ego-frame paths (x lateral, y forward) if
            ``mode == "path"``.
        k: number of candidates to keep (``k <= N``).
        mode: ``"vel"`` or ``"path"``.

    Returns:
        ``(selected_scores, selected_indices)``, both ``[B, k]``. Indices are
        unique per batch item and sorted by descending score. Scores are
        gathered from ``scores`` so gradients flow exactly as with
        ``torch.topk``.

    Quotas (env vars, defaults in parentheses):
        vel:  SPARSEDRIVE_K_STOP (2) for disp < 1.5m,
              SPARSEDRIVE_K_SLOW (3) for 1.5m <= disp < 5.0m.
        path: SPARSEDRIVE_K_LEFT (4) for endpoint x < -1.5m,
              SPARSEDRIVE_K_RIGHT (4) for endpoint x > 1.5m.
    Remaining slots are filled with the highest-scoring unselected indices.
    """
    if scores.dim() != 2:
        raise ValueError(f"scores must be [B, N], got {tuple(scores.shape)}")
    bs, num = scores.shape
    if vocab.shape[:2] != scores.shape:
        raise ValueError(
            f"vocab leading dims {tuple(vocab.shape[:2])} must match scores "
            f"{tuple(scores.shape)}"
        )
    if not 0 < k <= num:
        raise ValueError(f"k must be in [1, {num}], got {k}")

    vocab = vocab.detach()
    if mode == "vel":
        disp = vocab.sum(dim=-1) * VEL_DT  # [B, N]
        bucket_masks = [
            disp < STOP_DISP_THRESH,
            (disp >= STOP_DISP_THRESH) & (disp < SLOW_DISP_THRESH),
        ]
        quotas = [_env_int("SPARSEDRIVE_K_STOP", 2), _env_int("SPARSEDRIVE_K_SLOW", 3)]
    elif mode == "path":
        lat_x = vocab[:, :, -1, 0]  # [B, N]
        bucket_masks = [lat_x < -LATERAL_THRESH, lat_x > LATERAL_THRESH]
        quotas = [_env_int("SPARSEDRIVE_K_LEFT", 4), _env_int("SPARSEDRIVE_K_RIGHT", 4)]
    else:
        raise ValueError(f"mode must be 'vel' or 'path', got {mode!r}")

    score_vals = scores.detach()
    all_indices = []
    for b in range(bs):
        selected = torch.zeros(num, dtype=torch.bool, device=scores.device)
        num_selected = 0
        for bucket_mask, quota in zip(bucket_masks, quotas):
            take = min(quota, k - num_selected)
            if take <= 0:
                continue
            cand_idx = torch.nonzero(bucket_mask[b] & ~selected, as_tuple=False).squeeze(1)
            take = min(take, cand_idx.numel())
            if take <= 0:
                continue
            top = torch.topk(score_vals[b, cand_idx], take).indices
            selected[cand_idx[top]] = True
            num_selected += take

        remaining = k - num_selected
        if remaining > 0:
            cand_idx = torch.nonzero(~selected, as_tuple=False).squeeze(1)
            top = torch.topk(score_vals[b, cand_idx], remaining).indices
            selected[cand_idx[top]] = True

        sel_idx = torch.nonzero(selected, as_tuple=False).squeeze(1)
        order = torch.argsort(score_vals[b, sel_idx], descending=True)
        all_indices.append(sel_idx[order])

    selected_indices = torch.stack(all_indices, dim=0)
    selected_scores = torch.gather(scores, 1, selected_indices)
    return selected_scores, selected_indices


def compute_soft_safety_scores(
    traj_cls_raw: torch.Tensor,
    traj_reg: torch.Tensor,
    step_col: torch.Tensor,
    prev_traj_local: Optional[torch.Tensor] = None,
    lambda_col: float = 10.0,
    col_gamma: float = 0.5,
    lambda_temp: float = 0.05,
    brake_tiebreak: float = 0.02,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Soft safety-aware trajectory scores.

    Args:
        traj_cls_raw: ``[M]`` probabilities in ``[0, 1]``.
        traj_reg: ``[M, T, 2]`` candidate trajectories (ego/lidar frame).
        step_col: ``[M, S]`` per-step collision indicator (float or bool).
        prev_traj_local: optional ``[T, 2]`` previous selected trajectory in the
            current frame.
        lambda_col: collision penalty weight.
        col_gamma: per-step decay of the collision penalty.
        lambda_temp: temporal smoothness weight.
        brake_tiebreak: endpoint-distance penalty applied only when every
            candidate collides (least-harm: prefer braking).

    Returns:
        ``(soft_score [M], col_risk [M])``; select with ``soft_score.argmax()``.
    """
    num_steps = step_col.shape[-1]
    weights = col_gamma ** torch.arange(
        num_steps, device=step_col.device, dtype=torch.float32
    )
    col_risk = (step_col.float() * weights[None, :]).sum(dim=-1)

    soft_score = torch.log(traj_cls_raw.float().clamp(min=1e-6)) - lambda_col * col_risk

    if bool((col_risk > 0).all()):
        end_dist = torch.norm(traj_reg[:, -1, :].float(), dim=-1)
        soft_score = soft_score - brake_tiebreak * end_dist

    if prev_traj_local is not None:
        temp_dist = torch.norm(
            traj_reg.float() - prev_traj_local.float().unsqueeze(0), dim=-1
        ).mean(dim=-1)
        soft_score = soft_score - lambda_temp * temp_dist

    return soft_score, col_risk
