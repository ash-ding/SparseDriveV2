"""Unit tests for the Stage-2 SFT (Module 1A + 1B) recipe (no CARLA / MMCV required).

Run with:  python3 -m pytest tests/test_sft_1a1b_config.py
      or:  python3 tests/test_sft_1a1b_config.py
"""
import ast
import importlib.util
import os
import shutil
import subprocess
import types
import unittest
from unittest import mock

import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_CFG = os.path.join(REPO_ROOT, "projects/configs/sparsedrive_stage2.py")
SFT_CFG = os.path.join(REPO_ROOT, "projects/configs/sparsedrive_stage2_sft_1a1b.py")
SCRIPTS = ("scripts/train_sft_1a1b.sh", "scripts/unpack_bench2drive.sh")

SFT_ENV_VARS = (
    "SFT_NUM_GPUS",
    "SFT_BATCH_SIZE",
    "SFT_NUM_EPOCHS",
    "SFT_CKPT_INTERVAL",
    "SFT_DATA_ROOT",
    "SFT_LOAD_FROM",
    "SFT_FREEZE_PERCEPTION",
    "SFT_WORKERS_PER_GPU",
    "SFT_LR",
)
QUOTA_ENV_VARS = (
    "SPARSEDRIVE_K_STOP",
    "SPARSEDRIVE_K_SLOW",
    "SPARSEDRIVE_K_LEFT",
    "SPARSEDRIVE_K_RIGHT",
)


def _load_module(name, rel_path):
    # Load by file path: importing via the ``projects`` package would pull in
    # mmcv/mmdet through the package __init__ files.
    spec = importlib.util.spec_from_file_location(name, os.path.join(REPO_ROOT, rel_path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


safety_utils = _load_module(
    "sft_safety_utils", "projects/mmdet3d_plugin/models/motion/safety_utils.py"
)
risk_stratified_topk = safety_utils.risk_stratified_topk
ZeroInitCrossAttnAdapter = safety_utils.ZeroInitCrossAttnAdapter


def _env(overrides=None, drop=SFT_ENV_VARS):
    env = {k: v for k, v in os.environ.items() if k not in drop}
    env.update(overrides or {})
    return mock.patch.dict(os.environ, env, clear=True)


def _exec_py(path):
    with open(path) as f:
        src = f.read()
    namespace = {"__file__": path, "__name__": "cfg"}
    exec(compile(src, path, "exec"), namespace)
    return {k: v for k, v in namespace.items() if not k.startswith("__")}


def _merge(base, child):
    """Recursive dict merge mirroring ``mmcv.Config._merge_a_into_b``."""
    out = dict(base)
    for key, value in child.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict) \
                and not value.get("_delete_", False):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def _load_sft_cfg(env=None):
    """Emulate ``Config.fromfile`` (``_base_`` inheritance) without MMCV."""
    with _env(env):
        child = _exec_py(SFT_CFG)
    base_names = child.pop("_base_")
    assert base_names == ["./sparsedrive_stage2.py"], base_names
    base = _exec_py(BASE_CFG)
    return _merge(base, child), child


class TestSFTConfigPresets(unittest.TestCase):
    PRESETS = (
        # (gpus, bs, lr, iters_per_epoch, max_iters)
        (8, 12, 3e-4, 2445, 24450),
        (8, 6, 1.5e-4, 4891, 48910),
        (2, 6, 3.75e-5, 19564, 195640),
    )

    def test_presets(self):
        for gpus, bs, lr, ipe, max_iters in self.PRESETS:
            with self.subTest(gpus=gpus, bs=bs):
                cfg, _ = _load_sft_cfg(
                    {"SFT_NUM_GPUS": str(gpus), "SFT_BATCH_SIZE": str(bs)}
                )
                self.assertEqual(cfg["global_bs"], gpus * bs)
                self.assertEqual(cfg["num_iters_per_epoch"], ipe)
                self.assertEqual(cfg["runner"]["type"], "IterBasedRunner")
                self.assertEqual(cfg["runner"]["max_iters"], max_iters)
                self.assertEqual(cfg["evaluation"]["interval"], max_iters)
                self.assertIn("eval_mode", cfg["evaluation"])
                self.assertEqual(cfg["checkpoint_config"]["interval"], 2 * ipe)
                self.assertAlmostEqual(cfg["optimizer"]["lr"], lr, places=12)
                # Rest of the optimizer is inherited from the base config.
                self.assertEqual(cfg["optimizer"]["type"], "AdamW")
                self.assertEqual(cfg["optimizer"]["weight_decay"], 0.001)
                self.assertEqual(cfg["data"]["samples_per_gpu"], bs)
                self.assertEqual(cfg["data"]["workers_per_gpu"], min(bs, 8))

                head = cfg["model"]["head"]["motion_plan_head"]
                self.assertIs(head["use_lon_visual"], True)
                self.assertEqual(head["type"], "MotionPlanningHeadV13")
                self.assertIs(cfg["model"]["freeze_perception"], False)
                self.assertEqual(cfg["model"]["type"], "SparseDrive")
                self.assertEqual(
                    cfg["load_from"], "ckpt/sparsedrive_small_b2d_stage1.pth"
                )
                self.assertEqual(cfg["data_root"], "data/bench2drive/")

    def test_default_matches_original_global_batch(self):
        cfg, _ = _load_sft_cfg()
        base = _exec_py(BASE_CFG)
        self.assertEqual(cfg["global_bs"], base["num_gpus"] * base["batch_size"])
        self.assertEqual(cfg["num_iters_per_epoch"], base["num_iters_per_epoch"])
        self.assertEqual(cfg["optimizer"]["lr"], base["optimizer"]["lr"])
        self.assertEqual(cfg["lr_config"], base["lr_config"])
        self.assertEqual(cfg["num_epochs"], base["num_epochs"])

    def test_data_root_and_load_from_overrides(self):
        cfg, _ = _load_sft_cfg({
            "SFT_DATA_ROOT": "/scratch/bench2drive",  # no trailing slash
            "SFT_LOAD_FROM": "/ckpt/stage1.pth",
            "SFT_FREEZE_PERCEPTION": "1",
            "SFT_WORKERS_PER_GPU": "3",
        })
        root = "/scratch/bench2drive/"
        self.assertEqual(cfg["data_root"], root)
        self.assertEqual(cfg["data"]["train"]["data_root"], root)
        for split in ("val", "test"):
            self.assertEqual(cfg["data"][split]["data_root"], root)
            self.assertEqual(cfg["data"][split]["eval_config"]["data_root"], root)
            # Merge keeps the rest of eval_config / split config intact.
            self.assertTrue(cfg["data"][split]["eval_config"]["test_mode"])
            self.assertTrue(cfg["data"][split]["ann_file"].endswith("b2d_infos_val.pkl"))
        self.assertTrue(cfg["data"]["train"]["ann_file"].endswith("b2d_infos_train.pkl"))
        self.assertEqual(cfg["load_from"], "/ckpt/stage1.pth")
        self.assertIs(cfg["model"]["freeze_perception"], True)
        self.assertEqual(cfg["data"]["workers_per_gpu"], 3)

    def test_lr_override_and_ckpt_interval(self):
        cfg, _ = _load_sft_cfg({
            "SFT_LR": "1e-4", "SFT_NUM_EPOCHS": "1", "SFT_CKPT_INTERVAL": "2",
        })
        self.assertEqual(cfg["optimizer"]["lr"], 1e-4)
        # Interval is clamped to num_epochs.
        self.assertEqual(cfg["checkpoint_epoch_interval"], 1)
        self.assertEqual(
            cfg["checkpoint_config"]["interval"], cfg["num_iters_per_epoch"]
        )
        self.assertEqual(cfg["runner"]["max_iters"], cfg["num_iters_per_epoch"])

    def test_invalid_env_rejected(self):
        with self.assertRaises(ValueError):
            _load_sft_cfg({"SFT_BATCH_SIZE": "0"})
        with self.assertRaises(ValueError):
            _load_sft_cfg({"SFT_FREEZE_PERCEPTION": "2"})

    def test_no_helper_or_module_keys_leak(self):
        _, child = _load_sft_cfg()
        for key, value in child.items():
            self.assertFalse(key.startswith("_"), "helper key leaked: %s" % key)
            self.assertNotIsInstance(value, types.ModuleType, key)
            self.assertNotIsInstance(value, types.FunctionType, key)

    def test_python38_syntax(self):
        with open(SFT_CFG) as f:
            ast.parse(f.read(), filename=SFT_CFG, feature_version=(3, 8))


class TestShellScripts(unittest.TestCase):
    def test_executable_and_bash_syntax(self):
        bash = shutil.which("bash")
        for rel in SCRIPTS:
            path = os.path.join(REPO_ROOT, rel)
            with self.subTest(script=rel):
                self.assertTrue(os.access(path, os.X_OK), "%s not executable" % rel)
                with open(path) as f:
                    text = f.read()
                self.assertIn("set -euo pipefail", text)
                if bash:
                    subprocess.run([bash, "-n", path], check=True)

    def test_train_script_exports_module_flags(self):
        with open(os.path.join(REPO_ROOT, SCRIPTS[0])) as f:
            text = f.read()
        for line in (
            "export SPARSEDRIVE_RISK_STRATIFIED=1",
            "export SPARSEDRIVE_K_STOP=2",
            "export SPARSEDRIVE_K_SLOW=3",
            "export SPARSEDRIVE_K_LEFT=0",
            "export SPARSEDRIVE_K_RIGHT=0",
            "export SPARSEDRIVE_LON_VISUAL=1",
        ):
            self.assertIn(line, text)
        self.assertIn("projects/configs/sparsedrive_stage2_sft_1a1b.py", text)
        self.assertIn('--deterministic "$@"', text)


class TestRiskStratifiedTopkMultiBatch(unittest.TestCase):
    B, N, K = 12, 256, 16
    QUOTAS = {
        "SPARSEDRIVE_K_STOP": "2",
        "SPARSEDRIVE_K_SLOW": "3",
        "SPARSEDRIVE_K_LEFT": "0",
        "SPARSEDRIVE_K_RIGHT": "0",
    }

    def _check_grad(self, scores, sel_scores, sel_idx):
        sel_scores.sum().backward()
        self.assertIsNotNone(scores.grad)
        expected = torch.zeros_like(scores).scatter_(1, sel_idx, 1.0)
        self.assertTrue(torch.equal(scores.grad, expected))
        self.assertTrue((scores.grad.gather(1, sel_idx) != 0).all())

    def test_vel_mode(self):
        gen = torch.Generator().manual_seed(0)
        vocab = torch.full((self.B, self.N, 6), 10.0)  # 30 m: fast
        stop_sets, slow_sets = [], []
        for b in range(self.B):
            perm = torch.randperm(self.N, generator=gen)
            stop, slow = perm[:4 + b % 3], perm[10:15 + b % 2]
            vocab[b, stop] = 0.0   # 0 m: stop bucket
            vocab[b, slow] = 1.0   # 3 m: slow bucket
            stop_sets.append(set(stop.tolist()))
            slow_sets.append(set(slow.tolist()))
        raw = torch.randn(self.B, self.N, generator=gen)
        for b in range(self.B):  # bury bucket anchors under fast ones
            raw[b, list(stop_sets[b] | slow_sets[b])] -= 50.0
        scores = raw.clone().requires_grad_(True)

        with _env(self.QUOTAS, drop=QUOTA_ENV_VARS):
            sel_scores, sel_idx = risk_stratified_topk(scores, vocab, self.K, mode="vel")

        self.assertEqual(tuple(sel_idx.shape), (self.B, self.K))
        self.assertEqual(tuple(sel_scores.shape), (self.B, self.K))
        self.assertTrue(sel_scores.requires_grad)
        for b in range(self.B):
            chosen = sel_idx[b].tolist()
            self.assertEqual(len(set(chosen)), self.K, "duplicate indices")
            self.assertEqual(len(set(chosen) & stop_sets[b]), 2)
            self.assertEqual(len(set(chosen) & slow_sets[b]), 3)
        self.assertTrue((sel_scores[:, :-1] >= sel_scores[:, 1:]).all())
        self._check_grad(scores, sel_scores, sel_idx)

    def test_path_mode_zero_quota_equals_topk(self):
        gen = torch.Generator().manual_seed(1)
        vocab = torch.zeros(self.B, self.N, 15, 2)
        vocab[..., 1] = torch.linspace(0, 30, 15)
        vocab[:, :, -1, 0] = torch.empty(self.B, self.N).uniform_(-5, 5, generator=gen)
        scores = torch.randn(self.B, self.N, generator=gen).requires_grad_(True)

        with _env(self.QUOTAS, drop=QUOTA_ENV_VARS):
            sel_scores, sel_idx = risk_stratified_topk(scores, vocab, self.K, mode="path")

        self.assertEqual(tuple(sel_idx.shape), (self.B, self.K))
        self.assertEqual(tuple(sel_scores.shape), (self.B, self.K))
        for row in sel_idx:
            self.assertEqual(row.unique().numel(), self.K)
        ref_scores, ref_idx = torch.topk(scores.detach(), self.K, dim=1)
        self.assertTrue(torch.equal(sel_idx, ref_idx))
        self.assertTrue(torch.equal(sel_scores.detach(), ref_scores))
        self._check_grad(scores, sel_scores, sel_idx)


class TestZeroInitAdapterDDPSafety(unittest.TestCase):
    def test_all_params_get_grads_from_step0(self):
        torch.manual_seed(0)
        adapter = ZeroInitCrossAttnAdapter(embed_dims=32, num_heads=8)
        opt = torch.optim.SGD(adapter.parameters(), lr=0.1)
        query = torch.randn(12, 5, 32)
        kv = torch.randn(12, 40, 32)
        target = torch.randn(12, 5, 32)

        out = adapter(query, kv)
        self.assertTrue(torch.allclose(out, query))  # identity at step 0
        loss = (out - target).pow(2).mean()
        loss.backward()

        names = [n for n, _ in adapter.named_parameters()]
        for prefix in ("norm_q.", "norm_kv.", "attn.", "out_proj."):
            self.assertTrue(any(n.startswith(prefix) for n in names), prefix)
        for name, p in adapter.named_parameters():
            self.assertIsNotNone(p.grad, "%s.grad is None at step 0" % name)
        self.assertGreater(adapter.out_proj.weight.grad.abs().sum().item(), 0.0)
        self.assertGreater(adapter.out_proj.bias.grad.abs().sum().item(), 0.0)

        opt.step()
        opt.zero_grad()
        self.assertGreater(adapter.out_proj.weight.abs().sum().item(), 0.0)

        loss = (adapter(query, kv) - target).pow(2).mean()
        loss.backward()
        for name, p in adapter.named_parameters():
            self.assertIsNotNone(p.grad, name)
            if name.startswith(("attn.", "norm_q.", "norm_kv.")):
                self.assertGreater(
                    p.grad.abs().sum().item(), 0.0, "%s has zero grad after step 1" % name
                )


if __name__ == "__main__":
    unittest.main()
