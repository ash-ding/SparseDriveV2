#!/usr/bin/env python3
"""Offline hierarchical GRPO / DPO / SFT fine-tuning of ``MotionPlanningHeadV13``.

Only ``head.motion_plan_head`` is trained (backbone, neck, det and map heads are
frozen). Inputs are replayed from the per-step RL cache written by
``SparseDriveAgent`` with ``SPARSEDRIVE_LOG_RL_CACHE=1``; reward context comes
from ``tools/rl/build_hindsight_preferences.py``.

Design notes
------------
* Rewards are recomputed *online* for the candidates the current policy
  produced (``planning_results[-1]["traj_reg"]`` are vocabulary anchors in the
  lidar frame), because coarse top-k re-selects the 64 x 16 fine set on every
  forward pass and logged candidate indices go stale as soon as the head moves.
* Reference logits are cached once upfront (no second model in VRAM) together
  with the global vocabulary ids of the reference's fine candidates; the
  policy's candidates are aligned to them by id (``rl_losses.align_by_ids``).
* Coarse GRPO is applied to the ``lat`` / ``lon`` scores of every decoder
  stage (stage 0: full 1024-path / 256-velocity vocab; stage 1: the stage-0
  top-k subset), aligned to the reference by anchor id. Max-marginal rewards
  come from scoring the full 1024 x 256 trajectory vocabulary once per sample.
* The temporal instance banks are reset per sample and warmed up on the
  preceding ``--warmup-frames`` cached frames without gradient, which also
  prevents back-propagating into a previous sample's graph.
* The model runs in eval mode (no dropout / grid-mask) so that the policy
  equals the reference at step 0.
* Risk-stratified coarse filtering (``SPARSEDRIVE_RISK_STRATIFIED`` and the
  ``SPARSEDRIVE_K_*`` quotas) is on by default so the fine candidate pool
  matches Verify32 inference; disable with ``--no-risk-stratified``.
* ``--loss-type sft`` is a non-RL ablation: cross-entropy toward the
  hindsight-best fine candidate (and best max-marginal coarse anchor).

Example
-------
    python3 tools/rl/train_scorer_rl.py \
        --config projects/configs/sparsedrive_stage2.py \
        --checkpoint ckpt/stage2.pth --prefs hindsight_prefs.pt \
        --save-dir close_loop_log/save --output-dir work_dirs/rl_grpo \
        --loss-type grpo --lr 5e-5 --epochs 5 --kl-beta 0.05
"""
import argparse
import copy
import importlib
import os
import random
import sys
import time
from collections import defaultdict

import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from tools.rl.build_hindsight_preferences import (  # noqa: E402
    compute_hindsight_rewards,
    extract_preference_pairs,
    torch_load,
)
from tools.rl.rl_losses import (  # noqa: E402
    align_by_ids,
    fine_candidate_ids,
    hierarchical_dpo_loss,
    hierarchical_grpo_loss,
    hierarchical_sft_loss,
    marginal_rewards,
    masked_kl,
    match_vocab_ids,
)

CAMERAS = ['CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_FRONT_LEFT', 'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT']
HEAD_PREFIX = "head.motion_plan_head."
LON_VISUAL_PREFIXES = (HEAD_PREFIX + "lon_img_adapter.", HEAD_PREFIX + "lon_cond_adapter.")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Offline GRPO/DPO fine-tuning of the V13 planning scorer")
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--prefs", required=True, help="hindsight_prefs.pt")
    p.add_argument("--save-dir", default="close_loop_log/save", help="root holding <save_name>/rl_cache")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--loss-type", choices=["grpo", "dpo", "sft"], default="grpo",
                   help="sft = non-RL ablation: CE toward the hindsight-best candidate")
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--kl-beta", type=float, default=0.05)
    p.add_argument("--dpo-beta", type=float, default=0.1)
    p.add_argument("--min-margin", type=float, default=0.5, help="online DPO pair margin")
    p.add_argument("--coarse-weight", type=float, default=1.0)
    p.add_argument("--anchor-kl-weight", type=float, default=1.0)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--warmup-frames", type=int, default=4)
    p.add_argument("--accum-steps", type=int, default=8)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--use-lon-visual", action="store_true")
    # Verify32 risk-stratified coarse filtering (Python 3.8: no BooleanOptionalAction).
    p.add_argument("--risk-stratified", dest="risk_stratified", action="store_true", default=True,
                   help="enable risk-stratified coarse top-k (default: on, matches Verify32)")
    p.add_argument("--no-risk-stratified", dest="risk_stratified", action="store_false",
                   help="disable risk-stratified coarse top-k (plain greedy top-k)")
    p.add_argument("--k-stop", type=int, default=2, help="reserved stop velocity anchors")
    p.add_argument("--k-slow", type=int, default=3, help="reserved slow velocity anchors")
    p.add_argument("--k-left", type=int, default=0, help="reserved left-lateral path anchors")
    p.add_argument("--k-right", type=int, default=0, help="reserved right-lateral path anchors")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-interval", type=int, default=20)
    p.add_argument("--max-samples", type=int, default=None)
    return p.parse_args(argv)


def apply_risk_stratified_env(args, environ=None):
    """Export the risk-stratified coarse-filter flags read by
    ``LatLonPredModuleV13`` so the fine candidate pool seen during reference
    caching and training matches Verify32 inference. With
    ``--no-risk-stratified`` the flag is forced to ``"0"`` so an inherited
    shell environment cannot silently enable it."""
    environ = os.environ if environ is None else environ
    if args.risk_stratified:
        environ["SPARSEDRIVE_RISK_STRATIFIED"] = "1"
        environ["SPARSEDRIVE_K_STOP"] = str(args.k_stop)
        environ["SPARSEDRIVE_K_SLOW"] = str(args.k_slow)
        environ["SPARSEDRIVE_K_LEFT"] = str(args.k_left)
        environ["SPARSEDRIVE_K_RIGHT"] = str(args.k_right)
    else:
        environ["SPARSEDRIVE_RISK_STRATIFIED"] = "0"
    return environ


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def import_plugin(cfg, config_path):
    if not getattr(cfg, "plugin", False):
        return
    plugin_dir = cfg.plugin_dir if hasattr(cfg, "plugin_dir") else os.path.dirname(config_path)
    module_path = os.path.dirname(plugin_dir).replace("/", ".")
    importlib.import_module(module_path)


def build_model(args):
    from mmcv import Config
    from mmdet.models import build_detector

    cfg = Config.fromfile(args.config)
    import_plugin(cfg, args.config)
    if args.use_lon_visual:
        cfg.model.head.motion_plan_head.use_lon_visual = True
    model = build_detector(cfg.model, train_cfg=cfg.get("train_cfg"), test_cfg=cfg.get("test_cfg"))

    ckpt = torch_load(args.checkpoint)
    state_dict = ckpt.get("state_dict", ckpt)
    state_dict = {k[len("module."):] if k.startswith("module.") else k: v for k, v in state_dict.items()}
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    # strict=False is only allowed to skip the (zero-init) Module 1B adapters.
    allowed_missing = LON_VISUAL_PREFIXES if args.use_lon_visual else ()
    bad_missing = [k for k in missing if not k.startswith(allowed_missing)]
    if bad_missing or unexpected:
        raise RuntimeError(
            f"checkpoint mismatch: missing={bad_missing[:10]} (+{max(0, len(bad_missing) - 10)}), "
            f"unexpected={unexpected[:10]} (+{max(0, len(unexpected) - 10)})"
        )
    if missing:
        print(f"[init] {len(missing)} Module 1B adapter tensors kept at zero-init")
    return cfg, model


def freeze_all_but_plan_head(model):
    trainable, frozen = 0, 0
    for name, param in model.named_parameters():
        # Vocabulary anchors (lat/lon/traj/motion anchors) are registered with
        # requires_grad=False and must stay frozen: candidate ids depend on them.
        keep = name.startswith(HEAD_PREFIX) and param.requires_grad
        param.requires_grad_(keep)
        if keep:
            trainable += param.numel()
        else:
            frozen += param.numel()
    print(f"[params] trainable={trainable:,} frozen={frozen:,} "
          f"({100.0 * trainable / max(1, trainable + frozen):.2f}% trainable)")
    return [p for p in model.parameters() if p.requires_grad]


def reset_temporal_state(model):
    head = model.head
    for sub in ("det_head", "map_head"):
        bank = getattr(getattr(head, sub, None), "instance_bank", None)
        if bank is not None:
            bank.reset()
    queue = getattr(getattr(head, "motion_plan_head", None), "instance_queue", None)
    if queue is not None:
        queue.reset()


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
class CacheReplayer:
    """Rebuilds the agent's model input from ``rl_cache/step_XXXX.pt``."""

    def __init__(self, cfg, save_dir, device):
        from mmdet.datasets.pipelines import Compose

        self.save_dir = save_dir
        self.device = device
        self.pipeline = Compose([
            t for t in cfg.test_pipeline
            if t["type"] not in ("LoadMultiViewImageFromFilesInCeph", "LoadMultiViewImageFromFiles")
        ])

    def path(self, save_name, step):
        return os.path.join(self.save_dir, save_name, "rl_cache", f"step_{step:04d}.pt")

    def exists(self, save_name, step):
        return os.path.isfile(self.path(save_name, step))

    def load(self, save_name, step):
        import cv2
        from mmcv.parallel import scatter
        from mmcv.parallel.collate import collate

        rec = torch_load(self.path(save_name, step))
        m = rec["metas"]
        cams = m.get("cams", CAMERAS)
        imgs = [
            cv2.imdecode(np.frombuffer(rec["imgs_jpeg"][c], dtype=np.uint8), cv2.IMREAD_COLOR)
            for c in cams
        ]
        command_onehot = np.zeros(6)
        command_onehot[int(m["command"])] = 1
        stacked_shape = np.stack(imgs, axis=-1).shape
        results = {
            "timestamp": m["timestamp"],
            "img": imgs,
            "lidar2img": [x.astype(np.float64) for x in m["lidar2img"]],
            "lidar2cam": [x.astype(np.float64) for x in m["lidar2cam"]],
            "cam_intrinsic": [x.astype(np.float64).copy() for x in m["cam_intrinsic"]],
            "lidar2global": m["lidar2global"].astype(np.float64),
            "can_bus": m["can_bus"].astype(np.float64),
            "ego_status": m["ego_status"],
            "gt_ego_fut_cmd": command_onehot,
            "tp_near": m["local_command_xy"].astype(np.float64),
            "tp_far": m["tp_far"].astype(np.float64),
            "img_shape": stacked_shape,
            "ori_shape": stacked_shape,
            "pad_shape": stacked_shape,
            "aug_config": copy.deepcopy(m["aug_config"]),
        }
        results = self.pipeline(results)
        batch = collate([results], samples_per_gpu=1)
        return scatter(batch, [self.device.index])[0]


def plan_forward(model, data):
    """Mirror ``SparseDrive.simple_test`` up to the raw planning outputs."""
    data = dict(data)
    img = data.pop("img")
    feature_maps, depth_prob = model.extract_feat(img)
    _, _, _, planning_output = model.head(feature_maps, data, depth_prob)
    return planning_output["planning_results"]


def run_sample(model, replayer, sample, warmup_frames, grad):
    """Reset temporal state, warm up on preceding cached frames, then run the
    sample's frame (with grad if requested). Returns planning results."""
    reset_temporal_state(model)
    save_name, step = sample["save_name"], sample["step"]
    with torch.no_grad():
        for s in range(step - warmup_frames, step):
            if s >= 0 and replayer.exists(save_name, s):
                plan_forward(model, replayer.load(save_name, s))
    data = replayer.load(save_name, step)
    with torch.set_grad_enabled(grad):
        return plan_forward(model, data)


def extract_plan_tensors(head, planning_results):
    """Fine logits / candidates / global ids (final stage) and per-stage coarse
    logits with the global vocabulary ids of the anchors they score.

    Stage 0 scores the full static vocab (1024 paths, 256 velocities); stage 1
    scores the stage-0 top-k subset (256 paths, 64 velocities)."""
    final = planning_results[-1]
    num_vel_vocab = head.lon_anchor.shape[0]
    path_ids = match_vocab_ids(final["lat_anchor_filter"], head.lat_anchor)
    vel_ids = match_vocab_ids(final["lon_anchor_filter"], head.lon_anchor)
    coarse = []
    for pr in planning_results:
        coarse.append({
            "lat_cls": pr["lat_cls"].float(),                              # [B, N_path_k]
            "lat_ids": match_vocab_ids(pr["lat_anchor"], head.lat_anchor),
            "lon_cls": pr["lon_cls"].float(),                              # [B, N_vel_k]
            "lon_ids": match_vocab_ids(pr["lon_anchor"], head.lon_anchor),
        })
    return {
        "traj_cls": final["traj_cls"].float(),             # [B, 1024]
        "traj_reg": final["traj_reg"].detach().float(),    # [B, 1024, 6, 2] (lidar frame)
        "fine_ids": fine_candidate_ids(path_ids, vel_ids, num_vel_vocab),
        "coarse": coarse,
    }


def to_cpu_ref(pt):
    return {
        "traj_cls": pt["traj_cls"][0].detach().cpu(),
        "fine_ids": pt["fine_ids"][0].cpu(),
        "coarse": [{k: v[0].detach().cpu() for k, v in c.items()} for c in pt["coarse"]],
    }


def coarse_terms(pt, ref, device):
    """Yield ``(branch, policy_logits, ref_logits_aligned, ref_mask, ids)`` for
    every decoder stage and branch (``lat`` / ``lon``)."""
    for c, rc in zip(pt["coarse"], ref["coarse"]):
        for br in ("lat", "lon"):
            ids = c[f"{br}_ids"]
            ref_logits, mask = align_by_ids(ids, rc[f"{br}_ids"][None].to(device),
                                            rc[f"{br}_cls"][None].to(device))
            yield br, c[f"{br}_cls"], ref_logits, mask, ids


def reward_context(sample, device):
    def opt(key):
        v = sample.get(key)
        return None if v is None else torch.as_tensor(v).float().to(device)
    return {
        "actor_future_xy": sample["actor_future_xy"].to(device),
        "actor_radii": sample["actor_radii"].to(device),
        "actor_valid": sample["actor_valid"].to(device),
        "is_red_light": bool(sample["is_red_light"]),
        "prev_traj_local": opt("prev_traj_local"),
        "lane_ref": opt("lane_ref"),
    }


def online_rewards(traj, ctx):
    return compute_hindsight_rewards(traj, **ctx)[0]


@torch.no_grad()
def vocab_marginal_rewards(head, ctx, chunk=32768):
    """Max-marginal rewards over the full (path x velocity) trajectory vocab."""
    vocab = head.traj_anchor  # [num_path, num_vel, T, 2]
    num_path, num_vel = vocab.shape[:2]
    flat = vocab.reshape(num_path * num_vel, *vocab.shape[2:])
    rewards = torch.cat([online_rewards(flat[i:i + chunk], ctx) for i in range(0, flat.shape[0], chunk)])
    valid = head.traj_anchor_mask.reshape(num_path * num_vel, -1).bool().all(dim=-1)
    lat_r, lon_r = marginal_rewards(rewards[None], num_path, num_vel, valid[None])
    return lat_r[0].cpu(), lon_r[0].cpu()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(argv=None):
    args = parse_args(argv)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    apply_risk_stratified_env(args)  # before reference caching and training
    if args.risk_stratified:
        print(f"[init] risk-stratified coarse filtering ON (k_stop={args.k_stop} k_slow={args.k_slow} "
              f"k_left={args.k_left} k_right={args.k_right})")
    else:
        print("[init] risk-stratified coarse filtering OFF")
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)

    cfg, model = build_model(args)
    model = model.to(device)
    model.eval()
    params = freeze_all_but_plan_head(model)
    head = model.head.motion_plan_head
    replayer = CacheReplayer(cfg, args.save_dir, device)

    prefs = torch_load(args.prefs)
    samples = [s for s in prefs["samples"] if replayer.exists(s["save_name"], s["step"])]
    print(f"[data] {len(samples)}/{len(prefs['samples'])} samples have RL cache frames "
          f"({sum(s['kind'] == 'fail' for s in samples)} fail, "
          f"{sum(s['kind'] == 'anchor' for s in samples)} anchor)")
    if args.max_samples:
        samples = samples[:args.max_samples]
    if not samples:
        raise SystemExit("no trainable samples (run the agent with SPARSEDRIVE_LOG_RL_CACHE=1)")

    # ---- reference cache (policy == reference before the first update) ----
    print("[ref] caching reference logits ...")
    agree = []
    for s in samples:
        with torch.no_grad():
            pt = extract_plan_tensors(head, run_sample(model, replayer, s, args.warmup_frames, grad=False))
        s["_ref"] = to_cpu_ref(pt)
        if s["kind"] == "fail":
            ctx = reward_context(s, device)
            s["_lat_r"], s["_lon_r"] = vocab_marginal_rewards(head, ctx)
        if s.get("logged_raw_traj") is not None:
            ref_traj = pt["traj_reg"][0, int(pt["traj_cls"][0].argmax())].cpu()
            agree.append(float(torch.norm(ref_traj - s["logged_raw_traj"].float(), dim=-1).max() < 0.05))
    if agree:
        # Replay fidelity: JPEG re-encoding and the short warm-up can perturb the
        # selection relative to the closed-loop run.
        print(f"[ref] replay fidelity (ref argmax == logged raw selection): {np.mean(agree):.3f}")

    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    global_step = 0
    for epoch in range(args.epochs):
        random.shuffle(samples)
        meters = defaultdict(list)
        optimizer.zero_grad(set_to_none=True)
        t0 = time.time()
        for i, s in enumerate(samples):
            pt = extract_plan_tensors(head, run_sample(model, replayer, s, args.warmup_frames, grad=True))
            ref = s["_ref"]
            ref_fine, ref_mask = align_by_ids(pt["fine_ids"], ref["fine_ids"][None].to(device),
                                              ref["traj_cls"][None].to(device))
            if s["kind"] == "anchor":
                kl = masked_kl(pt["traj_cls"], ref_fine, ref_mask, args.temperature).mean()
                for _, logits, ref_logits, mask, _ in coarse_terms(pt, ref, device):
                    kl = kl + masked_kl(logits, ref_logits, mask, args.temperature).mean()
                loss = args.anchor_kl_weight * kl
                meters["anchor_kl"].append(float(kl))
            else:
                ctx = reward_context(s, device)
                rewards = online_rewards(pt["traj_reg"][0], ctx)[None]
                if args.loss_type == "grpo":
                    loss, m = hierarchical_grpo_loss(pt["traj_cls"], ref_fine, rewards, args.kl_beta,
                                                     args.temperature, ref_mask=ref_mask)
                    for k, v in m.items():
                        meters[k].append(float(v))
                elif args.loss_type == "sft":
                    loss, m = hierarchical_sft_loss(pt["traj_cls"], rewards, ref_fine, args.kl_beta,
                                                    args.temperature, ref_mask=ref_mask)
                    for k, v in m.items():
                        meters[k].append(float(v))
                else:
                    loss = pt["traj_cls"].sum() * 0.0
                    masked_r = rewards.masked_fill(~ref_mask, float("-inf"))
                    rejected = int(pt["traj_cls"][0].argmax())
                    pair = None
                    if bool(ref_mask[0, rejected]) and bool(ref_mask.any()):
                        pair = extract_preference_pairs(masked_r[0], rejected, args.min_margin)
                    if pair is not None:
                        dpo, m = hierarchical_dpo_loss(pt["traj_cls"], ref_fine, [pair["chosen_idx"]],
                                                       [pair["rejected_idx"]], args.dpo_beta, args.temperature)
                        loss = loss + dpo
                        for k, v in m.items():
                            meters[f"dpo_{k}"].append(float(v))
                    meters["dpo_pair_rate"].append(float(pair is not None))
                    meters["expected_reward"].append(float(
                        (torch.softmax(pt["traj_cls"] / args.temperature, -1) * rewards).sum()))
                if args.coarse_weight > 0:
                    # Max-marginal rewards of the full vocab, gathered by anchor id.
                    # SFT uses CE toward the best marginal anchor; GRPO/DPO use coarse GRPO.
                    vocab_r = {"lat": s["_lat_r"].to(device), "lon": s["_lon_r"].to(device)}
                    for k_term, (br, logits, ref_logits, mask, ids) in enumerate(coarse_terms(pt, ref, device)):
                        if args.loss_type == "sft":
                            c_loss, c_m = hierarchical_sft_loss(logits, vocab_r[br][ids], ref_logits, args.kl_beta,
                                                                args.temperature, ref_mask=mask)
                        else:
                            c_loss, c_m = hierarchical_grpo_loss(logits, ref_logits, vocab_r[br][ids],
                                                                 args.kl_beta, args.temperature, ref_mask=mask)
                        loss = loss + args.coarse_weight * c_loss
                        for k, v in c_m.items():
                            meters[f"s{k_term // 2}_{br}_{k}"].append(float(v))
                meters["ref_overlap"].append(float(ref_mask.float().mean()))

            (loss / args.accum_steps).backward()
            meters["loss"].append(float(loss))
            if (i + 1) % args.accum_steps == 0 or i + 1 == len(samples):
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
            if (i + 1) % args.log_interval == 0 or i + 1 == len(samples):
                msg = " ".join(f"{k}={np.mean(v):.4f}" for k, v in sorted(meters.items()) if v)
                print(f"[epoch {epoch + 1}/{args.epochs} it {i + 1}/{len(samples)} "
                      f"step {global_step} {time.time() - t0:.0f}s] {msg}", flush=True)
                meters = defaultdict(list)

        ckpt = {
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "meta": {"epoch": epoch + 1, "global_step": global_step, "args": vars(args),
                     "use_lon_visual": bool(args.use_lon_visual)},
        }
        for name in (f"epoch_{epoch + 1}.pth", "latest.pth"):
            torch.save(ckpt, os.path.join(args.output_dir, name))
        print(f"[ckpt] saved {os.path.join(args.output_dir, f'epoch_{epoch + 1}.pth')}")


if __name__ == "__main__":
    main()
