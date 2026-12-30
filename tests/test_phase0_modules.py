"""Unit tests for Phase 0 modules (no CARLA / MMCV required).

Run with:  python3 -m pytest tests/test_phase0_modules.py
      or:  python3 tests/test_phase0_modules.py
"""
import importlib.util
import json
import os
import tempfile
import unittest
import xml.etree.ElementTree as ET
from unittest import mock

import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_module(name, rel_path):
    # Load by file path: importing via the ``projects`` package would pull in
    # mmcv/mmdet through the package __init__ files.
    spec = importlib.util.spec_from_file_location(name, os.path.join(REPO_ROOT, rel_path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


safety_utils = _load_module(
    "phase0_safety_utils", "projects/mmdet3d_plugin/models/motion/safety_utils.py"
)
make_failed_subset_xml = _load_module(
    "phase0_make_failed_subset_xml", "scripts/make_failed_subset_xml.py"
)
risk_stratified_topk = safety_utils.risk_stratified_topk
compute_soft_safety_scores = safety_utils.compute_soft_safety_scores

PHASE0_ENV_VARS = (
    "SPARSEDRIVE_K_STOP",
    "SPARSEDRIVE_K_SLOW",
    "SPARSEDRIVE_K_LEFT",
    "SPARSEDRIVE_K_RIGHT",
)


def _clean_env():
    env = {k: v for k, v in os.environ.items() if k not in PHASE0_ENV_VARS}
    return mock.patch.dict(os.environ, env, clear=True)


def _assert_unique_rows(tc, indices):
    for row in indices:
        tc.assertEqual(row.unique().numel(), row.numel(), "duplicate indices")


class TestRiskStratifiedTopkVel(unittest.TestCase):
    B, N, K = 2, 256, 16

    def _make_inputs(self):
        torch.manual_seed(0)
        # Fast anchors by default: 10 m/s * 6 steps * 0.5 s = 30 m displacement.
        vocab = torch.full((self.B, self.N, 6), 10.0)
        stop_idx = [0, 1, 2, 3]      # disp = 0.0 m   (< 1.5)
        slow_idx = [4, 5, 6, 7, 8]   # disp = 3.0 m   (1.5 <= d < 5.0)
        vocab[:, stop_idx] = 0.0
        vocab[:, slow_idx] = 1.0
        scores = torch.randn(self.B, self.N)
        scores[:, stop_idx + slow_idx] = -100.0
        # Make bucket ranking deterministic: higher index -> higher score.
        scores[:, stop_idx] += torch.arange(len(stop_idx), dtype=torch.float32)
        scores[:, slow_idx] += torch.arange(len(slow_idx), dtype=torch.float32)
        return scores, vocab, stop_idx, slow_idx

    def test_quotas_guaranteed_even_with_lowest_scores(self):
        scores, vocab, stop_idx, slow_idx = self._make_inputs()
        with _clean_env():
            sel_scores, sel_idx = risk_stratified_topk(scores, vocab, self.K, mode="vel")
        for b in range(self.B):
            chosen = set(sel_idx[b].tolist())
            self.assertEqual(len(chosen & set(stop_idx)), 2)
            self.assertEqual(len(chosen & set(slow_idx)), 3)
            # Highest-scoring members of each bucket are the ones kept.
            self.assertTrue({2, 3} <= chosen)
            self.assertTrue({6, 7, 8} <= chosen)

    def test_shape_unique_sorted_and_scores_match(self):
        scores, vocab, _, _ = self._make_inputs()
        with _clean_env():
            sel_scores, sel_idx = risk_stratified_topk(scores, vocab, self.K, mode="vel")
        self.assertEqual(tuple(sel_idx.shape), (self.B, self.K))
        self.assertEqual(tuple(sel_scores.shape), (self.B, self.K))
        self.assertEqual(sel_idx.dtype, torch.long)
        _assert_unique_rows(self, sel_idx)
        self.assertTrue(torch.equal(sel_scores, torch.gather(scores, 1, sel_idx)))
        self.assertTrue((sel_scores[:, :-1] >= sel_scores[:, 1:]).all())
        # Remaining 11 slots are the global top-11 among non-bucket anchors.
        for b in range(self.B):
            rest = scores[b].clone()
            rest[:9] = float("-inf")
            expected = set(torch.topk(rest, self.K - 5).indices.tolist())
            self.assertTrue(expected <= set(sel_idx[b].tolist()))

    def test_env_quota_override(self):
        scores, vocab, stop_idx, slow_idx = self._make_inputs()
        with _clean_env(), mock.patch.dict(
            os.environ, {"SPARSEDRIVE_K_STOP": "4", "SPARSEDRIVE_K_SLOW": "0"}
        ):
            _, sel_idx = risk_stratified_topk(scores, vocab, self.K, mode="vel")
        chosen = set(sel_idx[0].tolist())
        self.assertEqual(len(chosen & set(stop_idx)), 4)
        self.assertEqual(len(chosen & set(slow_idx)), 0)

    def test_gradient_flows_through_selected_scores(self):
        scores, vocab, _, _ = self._make_inputs()
        scores.requires_grad_(True)
        with _clean_env():
            sel_scores, _ = risk_stratified_topk(scores, vocab, self.K, mode="vel")
        sel_scores.sum().backward()
        self.assertEqual(int((scores.grad != 0).sum()), self.B * self.K)


class TestRiskStratifiedTopkPath(unittest.TestCase):
    B, N, K = 2, 1024, 64

    def test_left_right_quotas_guaranteed(self):
        torch.manual_seed(1)
        vocab = torch.zeros(self.B, self.N, 15, 2)
        vocab[..., 1] = torch.linspace(1, 15, 15)  # straight ahead, x = 0
        left_idx = list(range(10, 20))     # endpoint x = -3.0
        right_idx = list(range(30, 40))    # endpoint x = +3.0
        vocab[:, left_idx, -1, 0] = -3.0
        vocab[:, right_idx, -1, 0] = 3.0
        scores = torch.randn(self.B, self.N)
        scores[:, left_idx + right_idx] = -100.0

        with _clean_env():
            sel_scores, sel_idx = risk_stratified_topk(scores, vocab, self.K, mode="path")

        self.assertEqual(tuple(sel_idx.shape), (self.B, self.K))
        _assert_unique_rows(self, sel_idx)
        self.assertTrue((sel_scores[:, :-1] >= sel_scores[:, 1:]).all())
        for b in range(self.B):
            chosen = set(sel_idx[b].tolist())
            self.assertEqual(len(chosen & set(left_idx)), 4)
            self.assertEqual(len(chosen & set(right_idx)), 4)

    def test_small_bucket_and_bad_args(self):
        vocab = torch.zeros(1, 10, 15, 2)
        vocab[0, 0, -1, 0] = -2.0  # only one left anchor; no right anchors
        scores = torch.arange(10, dtype=torch.float32)[None]
        with _clean_env():
            _, sel_idx = risk_stratified_topk(scores, vocab, 5, mode="path")
        self.assertEqual(sorted(sel_idx[0].tolist()), [0, 6, 7, 8, 9])
        with self.assertRaises(ValueError):
            risk_stratified_topk(scores, vocab, 5, mode="bogus")
        with self.assertRaises(ValueError):
            risk_stratified_topk(scores, vocab, 11, mode="path")


class TestSoftSafetyScores(unittest.TestCase):
    M, T, S = 1024, 6, 4

    def _straight_trajs(self, speeds):
        t = torch.arange(1, self.T + 1, dtype=torch.float32) * 0.5
        traj = torch.zeros(len(speeds), self.T, 2)
        traj[..., 1] = torch.as_tensor(speeds, dtype=torch.float32)[:, None] * t[None]
        return traj

    def test_safe_beats_colliding_with_higher_prob(self):
        cls = torch.tensor([0.95, 0.30])
        traj = self._straight_trajs([5.0, 5.0])
        step_col = torch.tensor([[0, 0, 0, 1], [0, 0, 0, 0]], dtype=torch.float32)
        score, risk = compute_soft_safety_scores(cls, traj, step_col)
        self.assertEqual(int(score.argmax()), 1)
        self.assertAlmostEqual(float(risk[0]), 0.125)
        self.assertEqual(float(risk[1]), 0.0)

    def test_earlier_collision_penalized_more(self):
        cls = torch.tensor([0.5, 0.5])
        traj = self._straight_trajs([5.0, 5.0])
        step_col = torch.tensor([[1, 0, 0, 0], [0, 0, 0, 1]], dtype=torch.bool)
        score, risk = compute_soft_safety_scores(cls, traj, step_col)
        self.assertAlmostEqual(float(risk[0]), 1.0)
        self.assertAlmostEqual(float(risk[1]), 0.125)
        self.assertGreater(float(score[1]), float(score[0]))

    def test_all_colliding_does_not_degenerate_to_index_zero(self):
        torch.manual_seed(2)
        cls = torch.full((self.M,), 0.5)
        cls[0] = 0.9  # highest raw prob but collides immediately
        traj = self._straight_trajs(torch.rand(self.M) * 10 + 2)
        step_col = torch.zeros(self.M, self.S)
        step_col[:, 0] = 1.0           # everyone collides at t=0 ...
        late = 777
        step_col[late] = torch.tensor([0.0, 0.0, 0.0, 1.0])  # ... except a late collider
        score, risk = compute_soft_safety_scores(cls, traj, step_col)
        self.assertTrue(bool((risk > 0).all()))
        self.assertEqual(int(score.argmax()), late)

        # Hard-zero baseline would have produced index 0 here.
        hard = torch.where(step_col.bool().any(-1), torch.zeros_like(cls), cls)
        self.assertEqual(int(hard.argmax()), 0)

    def test_all_colliding_equal_risk_prefers_braking(self):
        cls = torch.full((self.M,), 0.5)
        speeds = torch.linspace(10.0, 3.0, self.M)
        slowest = int(speeds.argmin())
        traj = self._straight_trajs(speeds)
        step_col = torch.ones(self.M, self.S)
        score, _ = compute_soft_safety_scores(cls, traj, step_col)
        self.assertEqual(int(score.argmax()), slowest)

        # Tie-break applies only when *all* candidates collide.
        step_col[0] = 0.0
        score, _ = compute_soft_safety_scores(cls, traj, step_col)
        self.assertEqual(int(score.argmax()), 0)

    def test_temporal_smoothness_breaks_ties(self):
        cls = torch.tensor([0.5, 0.5, 0.5])
        traj = self._straight_trajs([2.0, 5.0, 8.0])
        step_col = torch.zeros(3, self.S)
        prev = self._straight_trajs([7.5])[0]
        score, _ = compute_soft_safety_scores(cls, traj, step_col, prev_traj_local=prev)
        self.assertEqual(int(score.argmax()), 2)
        prev = self._straight_trajs([2.2])[0]
        score, _ = compute_soft_safety_scores(cls, traj, step_col, prev_traj_local=prev)
        self.assertEqual(int(score.argmax()), 0)
        # Without history the tie stays (all equal scores).
        score, _ = compute_soft_safety_scores(cls, traj, step_col)
        self.assertTrue(torch.allclose(score, score[0].expand_as(score)))

    def test_matches_spec_formula(self):
        torch.manual_seed(3)
        cls = torch.rand(8)
        traj = torch.randn(8, self.T, 2)
        step_col = (torch.rand(8, self.S) > 0.5).float()
        step_col[0] = 0.0
        prev = torch.randn(self.T, 2)
        score, risk = compute_soft_safety_scores(
            cls, traj, step_col, prev, lambda_col=3.0, col_gamma=0.7, lambda_temp=0.2
        )
        w = torch.tensor([1.0, 0.7, 0.49, 0.343])
        exp_risk = (step_col * w).sum(-1)
        exp = torch.log(cls.clamp(min=1e-6)) - 3.0 * exp_risk
        exp = exp - 0.2 * (traj - prev).norm(dim=-1).mean(-1)
        self.assertTrue(torch.allclose(risk, exp_risk, atol=1e-6))
        self.assertTrue(torch.allclose(score, exp, atol=1e-5))


class TestMakeFailedSubsetXml(unittest.TestCase):
    def test_extracts_failed_routes(self):
        clean = {"collisions_vehicle": [], "min_speed_infractions": []}
        records = [
            {"route_id": "RouteScenario_1", "status": "Completed", "infractions": dict(clean)},
            {"route_id": "RouteScenario_2", "status": "Failed - Agent timed out", "infractions": dict(clean)},
            {"route_id": "RouteScenario_3", "status": "Completed",
             "infractions": {"collisions_vehicle": ["hit"], "min_speed_infractions": []}},
            {"route_id": "RouteScenario_4", "status": "Completed",
             "infractions": {"collisions_vehicle": [], "min_speed_infractions": ["slow"]}},
            {"route_id": "RouteScenario_5", "status": "Perfect", "infractions": dict(clean)},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            merged_path = os.path.join(tmp, "merged.json")
            routes_path = os.path.join(tmp, "routes.xml")
            out_path = os.path.join(tmp, "sub", "failed.xml")
            with open(merged_path, "w") as f:
                json.dump({"_checkpoint": {"records": records}}, f)
            root = ET.Element("routes")
            for i in range(1, 7):
                route = ET.SubElement(root, "route", id=str(i), town="Town12")
                ET.SubElement(route, "weathers")
            ET.ElementTree(root).write(routes_path, encoding="utf-8", xml_declaration=True)

            with mock.patch("sys.stdout"):
                count = make_failed_subset_xml.main(
                    ["--merged-json", merged_path, "--routes-xml", routes_path,
                     "--output-xml", out_path]
                )

            self.assertEqual(count, 2)
            out_root = ET.parse(out_path).getroot()
            self.assertEqual(out_root.tag, "routes")
            ids = [r.attrib["id"] for r in out_root.findall("route")]
            self.assertEqual(ids, ["2", "3"])
            self.assertIsNotNone(out_root.find("route").find("weathers"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
