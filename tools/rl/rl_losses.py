"""Hierarchical trajectory GRPO / DPO / SFT losses (Phase 1, Module 3).

Pure PyTorch (no MMCV), unit-tested in ``tests/test_phase1_rl.py``.

The fine vocabulary of ``MotionPlanningHeadV13`` is *re-selected* on every
forward pass (coarse top-k over 1024 paths x 256 velocities -> 64 x 16 fine
candidates). Once the head is being trained, the policy and the frozen
reference therefore score different candidate sets, so index ``i`` of the
policy's ``traj_cls`` is not index ``i`` of the reference's. The helpers
``match_vocab_ids`` / ``fine_candidate_ids`` / ``align_by_ids`` map candidates
to global vocabulary ids so reference logits can be aligned by identity, and
the losses accept a ``ref_mask`` restricting KL / DPO terms to candidates
that the reference also scored.
"""
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

__all__ = [
    "masked_kl",
    "hierarchical_grpo_loss",
    "hierarchical_dpo_loss",
    "hierarchical_sft_loss",
    "marginal_rewards",
    "coarse_marginal_grpo_loss",
    "match_vocab_ids",
    "fine_candidate_ids",
    "align_by_ids",
]

_NEG = -1e9  # finite "-inf" so masked rows never produce NaN gradients


def _masked_log_softmax(logits: torch.Tensor, mask: Optional[torch.Tensor], temperature: float):
    logits = logits.float() / temperature
    if mask is not None:
        logits = logits.masked_fill(~mask, _NEG)
    return F.log_softmax(logits, dim=-1)


def masked_kl(
    policy_logits: torch.Tensor,
    ref_logits: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Per-row ``KL(pi || pi_ref)`` ``[B]``. With ``mask`` both distributions
    are renormalised over the masked-in candidates; fully masked rows give 0."""
    log_p = _masked_log_softmax(policy_logits, mask, temperature)
    log_ref = _masked_log_softmax(ref_logits.detach(), mask, temperature)
    terms = log_p.exp() * (log_p - log_ref)
    if mask is not None:
        terms = torch.where(mask, terms, torch.zeros_like(terms))
    return terms.sum(dim=-1)


def hierarchical_grpo_loss(
    policy_logits: torch.Tensor,
    ref_logits: torch.Tensor,
    rewards: torch.Tensor,
    kl_beta: float = 0.05,
    temperature: float = 1.0,
    eps: float = 1e-6,
    ref_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Exact expected group-relative advantage over a discrete vocabulary.

    Args:
        policy_logits / ref_logits / rewards: ``[B, M]``.
        ref_mask: optional ``[B, M]`` bool; KL is computed only over these
            candidates (see module docstring). ``None`` = all candidates.

    Returns ``(loss, metrics)`` with ``pg_loss``, ``kl``, ``expected_reward``.
    """
    rewards = rewards.float().detach()
    if rewards.shape[-1] > 1:
        adv = (rewards - rewards.mean(dim=-1, keepdim=True)) / (
            rewards.std(dim=-1, keepdim=True) + eps
        )
    else:  # std of a single element is NaN
        adv = torch.zeros_like(rewards)
    log_p = F.log_softmax(policy_logits.float() / temperature, dim=-1)
    p = log_p.exp()
    pg_loss = -(p * adv).sum(dim=-1).mean()
    if ref_mask is None:
        log_p_ref = F.log_softmax(ref_logits.float().detach() / temperature, dim=-1)
        kl = (p * (log_p - log_p_ref)).sum(dim=-1).mean()
    else:
        kl = masked_kl(policy_logits, ref_logits, ref_mask, temperature).mean()
    loss = pg_loss + kl_beta * kl
    metrics = {
        "pg_loss": pg_loss.detach(),
        "kl": kl.detach(),
        "expected_reward": (p * rewards).sum(dim=-1).mean().detach(),
    }
    return loss, metrics


def hierarchical_sft_loss(
    logits: torch.Tensor,
    rewards: torch.Tensor,
    ref_logits: Optional[torch.Tensor] = None,
    kl_beta: float = 0.0,
    temperature: float = 1.0,
    ref_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Non-RL supervised ablation: cross-entropy toward the single
    hindsight-best candidate ``rewards.argmax(-1)``, plus an optional
    ``kl_beta * KL(pi || pi_ref)`` (masked by ``ref_mask``) when ``ref_logits``
    is given and ``kl_beta > 0``.

    Args:
        logits / rewards / ref_logits: ``[B, M]``.

    Returns ``(loss, metrics)`` with ``sft_ce``, ``kl``, ``expected_reward``
    (same interface as ``hierarchical_grpo_loss``).
    """
    rewards = rewards.float().detach()
    target = rewards.argmax(dim=-1)
    scaled = logits.float() / temperature
    ce = F.cross_entropy(scaled, target)
    if ref_logits is not None and kl_beta > 0:
        kl = masked_kl(logits, ref_logits, ref_mask, temperature).mean()
        loss = ce + kl_beta * kl
    else:
        kl = torch.zeros((), device=logits.device)
        loss = ce
    p = F.softmax(scaled, dim=-1)
    metrics = {
        "sft_ce": ce.detach(),
        "kl": kl.detach(),
        "expected_reward": (p * rewards).sum(dim=-1).mean().detach(),
    }
    return loss, metrics


def hierarchical_dpo_loss(
    policy_logits: torch.Tensor,
    ref_logits: torch.Tensor,
    chosen_idx,
    rejected_idx,
    beta: float = 0.1,
    temperature: float = 1.0,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """DPO over vocabulary log-probabilities. ``chosen_idx`` / ``rejected_idx``:
    ``[B]`` indices into the last dim of the ``[B, M]`` logits."""
    device = policy_logits.device
    chosen_idx = torch.as_tensor(chosen_idx, dtype=torch.long, device=device).reshape(-1, 1)
    rejected_idx = torch.as_tensor(rejected_idx, dtype=torch.long, device=device).reshape(-1, 1)
    log_p = F.log_softmax(policy_logits.float() / temperature, dim=-1)
    log_ref = F.log_softmax(ref_logits.float().detach() / temperature, dim=-1)
    log_p_c = log_p.gather(1, chosen_idx).squeeze(1)
    log_p_r = log_p.gather(1, rejected_idx).squeeze(1)
    log_ref_c = log_ref.gather(1, chosen_idx).squeeze(1)
    log_ref_r = log_ref.gather(1, rejected_idx).squeeze(1)
    logit_diff = beta * ((log_p_c - log_ref_c) - (log_p_r - log_ref_r))
    loss = -F.logsigmoid(logit_diff).mean()
    metrics = {
        "loss": loss.detach(),
        "accuracy": (logit_diff > 0).float().mean().detach(),
        "margin": logit_diff.mean().detach(),
        "logp_margin": (log_p_c - log_p_r).mean().detach(),
    }
    return loss, metrics


def marginal_rewards(
    fine_rewards: torch.Tensor,
    num_lat: int,
    num_lon: int,
    valid: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Max-marginalise ``[B, num_lat * num_lon]`` (row-major: index =
    ``lat * num_lon + lon``, as in ``decode_v2``) fine rewards to
    ``[B, num_lat]`` and ``[B, num_lon]``. ``valid`` (same shape) excludes
    combinations from the max; rows with no valid entry fall back to the
    unmasked max."""
    r = fine_rewards.float().reshape(fine_rewards.shape[0], num_lat, num_lon)
    if valid is not None:
        v = valid.reshape(r.shape).bool()
        masked = r.masked_fill(~v, float("-inf"))
        lat = masked.max(dim=-1).values
        lon = masked.max(dim=-2).values
        lat = torch.where(torch.isfinite(lat), lat, r.max(dim=-1).values)
        lon = torch.where(torch.isfinite(lon), lon, r.max(dim=-2).values)
        return lat, lon
    return r.max(dim=-1).values, r.max(dim=-2).values


def coarse_marginal_grpo_loss(
    lat_logits: torch.Tensor,
    lon_logits: torch.Tensor,
    ref_lat_logits: torch.Tensor,
    ref_lon_logits: torch.Tensor,
    fine_rewards: torch.Tensor,
    num_lat: int,
    num_lon: int,
    kl_beta: float = 0.05,
    temperature: float = 1.0,
    eps: float = 1e-6,
    fine_valid: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """GRPO on the coarse path (``lat``) and velocity (``lon``) scorers using
    max-marginal rewards of the fine (lat x lon) grid."""
    lat_r, lon_r = marginal_rewards(fine_rewards, num_lat, num_lon, fine_valid)
    lat_loss, lat_m = hierarchical_grpo_loss(
        lat_logits, ref_lat_logits, lat_r, kl_beta, temperature, eps
    )
    lon_loss, lon_m = hierarchical_grpo_loss(
        lon_logits, ref_lon_logits, lon_r, kl_beta, temperature, eps
    )
    metrics = {f"lat_{k}": v for k, v in lat_m.items()}
    metrics.update({f"lon_{k}": v for k, v in lon_m.items()})
    return lat_loss + lon_loss, metrics


# ---------------------------------------------------------------------------
# Candidate identity helpers
# ---------------------------------------------------------------------------
def match_vocab_ids(filtered: torch.Tensor, vocab: torch.Tensor) -> torch.Tensor:
    """Global vocabulary ids of gathered anchors.

    ``filtered``: ``[B, K, ...]`` rows gathered from ``vocab`` ``[N, ...]``
    (e.g. ``lat_anchor_filter [B, 64, 15, 2]`` vs ``lat_anchor [1024, 15, 2]``).
    Returns ``[B, K]`` long (nearest row; exact for gathered rows).
    """
    bs, k = filtered.shape[:2]
    f = filtered.detach().float().reshape(bs * k, -1)
    v = vocab.detach().float().to(f.device).reshape(vocab.shape[0], -1)
    # Exact (non-matmul) distances so gathered rows match at distance 0.
    dist = torch.cdist(f, v, compute_mode="donot_use_mm_for_euclid_dist")
    return dist.argmin(dim=-1).reshape(bs, k)


def fine_candidate_ids(path_ids: torch.Tensor, vel_ids: torch.Tensor, num_vel_vocab: int) -> torch.Tensor:
    """``[B, L]`` path ids x ``[B, V]`` velocity ids -> ``[B, L*V]`` global
    trajectory ids ``path * num_vel_vocab + vel`` in fine (row-major) order."""
    return (path_ids[:, :, None] * num_vel_vocab + vel_ids[:, None, :]).flatten(1)


def align_by_ids(query_ids: torch.Tensor, ref_ids: torch.Tensor, ref_values: torch.Tensor):
    """Look up ``ref_values`` (``[B, K]``, keyed by ``ref_ids``) for
    ``query_ids`` ``[B, M]``. Returns ``(values [B, M], found [B, M] bool)``;
    missing entries are 0."""
    ref_ids = ref_ids.to(query_ids.device)
    ref_values = ref_values.to(query_ids.device)
    sorted_ids, order = ref_ids.sort(dim=-1)
    pos = torch.searchsorted(sorted_ids.contiguous(), query_ids.contiguous())
    pos = pos.clamp(max=sorted_ids.shape[-1] - 1)
    found = sorted_ids.gather(-1, pos) == query_ids
    values = ref_values.gather(-1, order.gather(-1, pos))
    values = torch.where(found, values, torch.zeros_like(values))
    return values, found
