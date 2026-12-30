"""Unit tests for Phase 1 hindsight RL components (no CARLA / MMCV required).

Run with:  python3 -m pytest tests/test_phase1_rl.py
      or:  python3 tests/test_phase1_rl.py
"""
import importlib.util
import json
import math
import os
import tempfile
import unittest
import xml.etree.ElementTree as ET
from unittest import mock

import numpy as np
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
    "phase1_safety_utils", "projects/mmdet3d_plugin/models/motion/safety_utils.py"
)
prefs = _load_module("phase1_build_prefs", "tools/rl/build_hindsight_preferences.py")
rl_losses = _load_module("phase1_rl_losses", "tools/rl/rl_losses.py")

ZeroInitCrossAttnAdapter = safety_utils.ZeroInitCrossAttnAdapter

# --- agent coordinate conventions (leaderboard/team_code/sparsedrive_b2d_agent.py)
LEFTHAND_EGO_TO_LIDAR = np.array(
    [[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float64
)
LEFT2RIGHT = np.eye(4)
LEFT2RIGHT[1, 1] = -1


def carla_lidar2global(x, y, z, yaw_deg):
    """``lidar2global`` exactly as the agent builds it from a CARLA lidar pose."""
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    carla_matrix = np.eye(4)
    carla_matrix[:2, :2] = [[c, -s], [s, c]]
    carla_matrix[:3, 3] = [x, y, z]
    world2lidar = LEFTHAND_EGO_TO_LIDAR @ np.linalg.inv(carla_matrix) @ LEFT2RIGHT
    return np.linalg.inv(world2lidar)


def straight_trajs(speeds, lateral=0.0, steps=6, dt=0.5):
    t = torch.arange(1, steps + 1, dtype=torch.float32) * dt
    speeds = torch.as_tensor(speeds, dtype=torch.float32)
    traj = torch.zeros(len(speeds), steps, 2)
    traj[..., 0] = lateral
    traj[..., 1] = speeds[:, None] * t[None]
    return traj


def actor(aid, x, y, vx=0.0, vy=0.0, ex=2.0, ey=1.0, category="vehicle"):
    return {"id": aid, "category": category, "x": x, "y": y, "z": 0.0, "yaw": 0.0,
            "vx": vx, "vy": vy, "extent_x": ex, "extent_y": ey}


def make_frame(step, lidar2global, actors, red=False, ego_xy=(0.0, 0.0)):
    return {
        "step": step,
        "ego": {"lidar2global": lidar2global.astype(np.float32), "pos": np.asarray(ego_xy, np.float32)},
        "privileged_gt": {
            "ego_gt": {"x": ego_xy[0], "y": ego_xy[1]},
            "actors": actors,
            "traffic_light": {"is_at_tl": red, "state": "Red" if red else "Green", "tl_xy": None},
            "waypoint": None,
        },
    }


# ---------------------------------------------------------------------------
# Module 1B
# ---------------------------------------------------------------------------
class TestZeroInitCrossAttnAdapter(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.adapter = ZeroInitCrossAttnAdapter(embed_dims=32, num_heads=8)
        self.q = torch.randn(2, 16, 32)
        self.kv = torch.randn(2, 40, 32)

    def test_identity_at_init(self):
        out = self.adapter(self.q, self.kv)
        self.assertEqual(out.shape, self.q.shape)
        self.assertTrue(torch.allclose(out, self.q, atol=1e-7))
        self.assertEqual(float((out - self.q).abs().max()), 0.0)

    def test_gradients(self):
        q = self.q.clone().requires_grad_(True)
        self.adapter(q, self.kv).pow(2).sum().backward()
        self.assertGreater(float(self.adapter.out_proj.weight.grad.abs().sum()), 0.0)
        self.assertGreater(float(self.adapter.out_proj.bias.grad.abs().sum()), 0.0)
        # attn gradients are routed through out_proj.weight == 0, so they are
        # exactly zero at step 0 ...
        self.assertEqual(float(self.adapter.attn.in_proj_weight.grad.abs().sum()), 0.0)
        # ... and become non-zero after one optimizer step.
        torch.optim.SGD(self.adapter.parameters(), lr=0.1).step()
        self.adapter.zero_grad()
        self.adapter(self.q, self.kv).pow(2).sum().backward()
        self.assertGreater(float(self.adapter.attn.in_proj_weight.grad.abs().sum()), 0.0)
        self.assertFalse(torch.allclose(self.adapter(self.q, self.kv), self.q))

    def test_init_weight_rezeroes(self):
        torch.nn.init.normal_(self.adapter.out_proj.weight)
        self.adapter.init_weight()
        self.assertTrue(torch.equal(self.adapter(self.q, self.kv), self.q))

    def test_env_flag_default_off(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertFalse(safety_utils.env_flag("SPARSEDRIVE_LON_VISUAL"))
        with mock.patch.dict(os.environ, {"SPARSEDRIVE_LON_VISUAL": "0"}):
            self.assertFalse(safety_utils.env_flag("SPARSEDRIVE_LON_VISUAL"))
        with mock.patch.dict(os.environ, {"SPARSEDRIVE_LON_VISUAL": "1"}):
            self.assertTrue(safety_utils.env_flag("SPARSEDRIVE_LON_VISUAL"))


class TestCoarsestLevelTokens(unittest.TestCase):
    def test_list_and_deformable_format_agree(self):
        torch.manual_seed(1)
        bs, cams, ch = 2, 6, 8
        maps = [torch.randn(bs, cams, ch, 6, 10), torch.randn(bs, cams, ch, 3, 5)]
        tokens = safety_utils.coarsest_level_tokens(maps)
        self.assertEqual(tuple(tokens.shape), (bs, cams * 3 * 5, ch))
        self.assertTrue(torch.equal(tokens[0, 0], maps[-1][0, 0, :, 0, 0]))
        self.assertTrue(torch.equal(tokens[1, 3 * 5 + 7], maps[-1][1, 1, :, 1, 2]))

        # SparseDrive ``deformable_format`` triple (feature_maps[-1] is an index!)
        flat = torch.cat([m.flatten(-2).transpose(-1, -2) for m in maps], dim=-2)
        shapes = torch.tensor([[6, 10], [3, 5]])
        starts = torch.tensor([0, 60])
        tokens_df = safety_utils.coarsest_level_tokens((flat, shapes, starts))
        self.assertTrue(torch.equal(tokens_df, tokens))


# ---------------------------------------------------------------------------
# Hindsight rewards / actor reconstruction
# ---------------------------------------------------------------------------
class TestCoordinateFrame(unittest.TestCase):
    def test_carla_to_lidar_matches_agent_convention(self):
        x0, y0, yaw = 120.0, -340.0, 37.0
        l2g = carla_lidar2global(x0, y0, 1.84, yaw)
        c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        ahead = (x0 + 10 * c, y0 + 10 * s)
        right = (x0 + 3 * math.cos(math.radians(yaw + 90)), y0 + 3 * math.sin(math.radians(yaw + 90)))
        local = prefs.carla_xy_to_local(np.array([ahead, right]), l2g)
        np.testing.assert_allclose(local[0], [0.0, 10.0], atol=1e-6)   # +y forward
        np.testing.assert_allclose(local[1], [3.0, 0.0], atol=1e-6)    # +x right


class TestReconstructFutureActors(unittest.TestCase):
    def test_observed_positions_in_reference_frame(self):
        l2g = carla_lidar2global(50.0, 20.0, 1.84, 90.0)  # heading +y (CARLA)
        frames = [make_frame(s, l2g, [actor(7, 50.0, 30.0 + 0.1 * s)]) for s in range(40)]
        xy, radii, valid = prefs.reconstruct_future_actors_ego(frames, 0)
        self.assertEqual(tuple(xy.shape), (1, 6, 2))
        self.assertTrue(bool(valid.all()))
        expected_fwd = 10.0 + 0.1 * torch.tensor([5, 10, 15, 20, 25, 30], dtype=torch.float32)
        self.assertTrue(torch.allclose(xy[0, :, 1], expected_fwd, atol=1e-4))
        self.assertTrue(torch.allclose(xy[0, :, 0], torch.zeros(6), atol=1e-4))
        self.assertAlmostEqual(float(radii[0]), math.hypot(2.0, 1.0) * 0.75, places=5)

    def test_constant_velocity_extrapolation_past_episode_end(self):
        l2g = carla_lidar2global(0.0, 0.0, 1.84, 0.0)  # heading +x (CARLA)
        vx = 4.0
        frames = [make_frame(s, l2g, [actor(3, 10.0 + vx * 0.1 * s, 0.0, vx=vx)]) for s in range(12)]
        xy, _, valid = prefs.reconstruct_future_actors_ego(frames, 2)
        self.assertTrue(bool(valid.all()))
        targets = 2 + torch.tensor([5, 10, 15, 20, 25, 30], dtype=torch.float32)
        expected_fwd = 10.0 + vx * 0.1 * targets  # last obs at step 11 + CV extrapolation
        self.assertTrue(torch.allclose(xy[0, :, 1], expected_fwd, atol=1e-4))

    def test_gaps_future_actors_and_empty(self):
        l2g = carla_lidar2global(0.0, 0.0, 1.84, 0.0)
        frames = []
        for s in range(40):
            acts = [actor(1, 5.0 + 0.2 * s, 0.0, vx=2.0)]
            if s >= 12:
                acts.append(actor(2, 30.0, 4.0, category="walker", ex=0.3, ey=0.3))
            frames.append(make_frame(s, l2g, acts))
        del frames[10]  # dropped trace frame: lookup is by ``step``, not index
        xy, _, valid, meta = prefs.reconstruct_future_actors_ego(frames, 0, return_meta=True)
        self.assertEqual(meta["ids"], [1, 2])
        self.assertEqual(meta["categories"], ["vehicle", "walker"])
        self.assertTrue(bool(valid[0].all()))
        # step 10 missing -> extrapolated from step 9 at 2 m/s
        self.assertAlmostEqual(float(xy[0, 1, 1]), 5.0 + 0.2 * 9 + 2.0 * 0.1, places=4)
        # actor 2 first seen at step 12: invalid at 0.5 s / 1.0 s, valid from 1.5 s
        self.assertEqual(valid[1].tolist(), [False, False, True, True, True, True])
        xy_cur, _, _ = prefs.reconstruct_future_actors_ego(frames, 0, include_future_actors=False)
        self.assertEqual(xy_cur.shape[0], 1)

        empty = [make_frame(s, l2g, []) for s in range(5)]
        xy_e, r_e, v_e = prefs.reconstruct_future_actors_ego(empty, 0)
        self.assertEqual((tuple(xy_e.shape), tuple(r_e.shape), tuple(v_e.shape)), ((0, 6, 2), (0,), (0, 6)))


class TestHindsightRewards(unittest.TestCase):
    def test_safe_beats_colliding(self):
        trajs = torch.cat([straight_trajs([4.0]), straight_trajs([4.0], lateral=6.0)])
        actor_xy = torch.tensor([[[0.0, 6.0]] * 6])  # static car 6 m ahead
        rewards, comps = prefs.compute_hindsight_rewards(
            trajs, actor_xy, torch.tensor([1.5]), torch.ones(1, 6, dtype=torch.bool)
        )
        self.assertEqual(tuple(rewards.shape), (2,))
        self.assertTrue(bool(comps["collides"][0]))
        self.assertFalse(bool(comps["collides"][1]))
        self.assertGreater(float(rewards[1]), float(rewards[0]))
        # invalid actor steps are ignored
        rewards_inv, comps_inv = prefs.compute_hindsight_rewards(
            trajs, actor_xy, torch.tensor([1.5]), torch.zeros(1, 6, dtype=torch.bool)
        )
        self.assertFalse(bool(comps_inv["collides"].any()))

    def test_earlier_collision_penalized_more(self):
        traj = straight_trajs([4.0])
        early_xy = torch.full((1, 6, 2), 100.0)
        early_xy[0, 0] = traj[0, 0]   # overlap at t=0 only
        rewards, comps = prefs.compute_hindsight_rewards(
            traj, early_xy, torch.tensor([1.0]), torch.ones(1, 6, dtype=torch.bool)
        )
        late_xy = torch.full((1, 6, 2), 100.0)
        late_xy[0, 5] = traj[0, 5]    # overlap at t=5 only
        rewards_late, _ = prefs.compute_hindsight_rewards(
            traj, late_xy, torch.tensor([1.0]), torch.ones(1, 6, dtype=torch.bool)
        )
        self.assertAlmostEqual(float(comps["r_col"][0]), -5.0, places=5)
        self.assertGreater(float(rewards_late[0]), float(rewards[0]))

    def test_red_light_stop_beats_moving(self):
        trajs = straight_trajs([0.3, 8.0])  # endpoints 0.9 m vs 24 m
        no_xy, no_r, no_v = torch.zeros(0, 6, 2), torch.zeros(0), torch.zeros(0, 6, dtype=torch.bool)
        red, comps = prefs.compute_hindsight_rewards(trajs, no_xy, no_r, no_v, is_red_light=True)
        self.assertGreater(float(red[0]), float(red[1]))
        self.assertEqual(float(comps["r_tl"][0]), 0.0)
        self.assertAlmostEqual(float(comps["r_tl"][1]), -4.0 * (24.0 - 1.5) / 10.0, places=4)
        green, _ = prefs.compute_hindsight_rewards(trajs, no_xy, no_r, no_v, is_red_light=False)
        self.assertGreater(float(green[1]), float(green[0]))

    def test_smoothness_and_lane_terms(self):
        trajs = straight_trajs([2.0, 5.0])
        no = (torch.zeros(0, 6, 2), torch.zeros(0), torch.zeros(0, 6, dtype=torch.bool))
        prev = straight_trajs([5.0])[0]
        # w_smooth defaults to 0.0 (Verify32): the term is inert unless overridden.
        _, comps = prefs.compute_hindsight_rewards(trajs, *no, prev_traj_local=prev)
        self.assertEqual(float(comps["r_smooth"].abs().max()), 0.0)
        _, comps = prefs.compute_hindsight_rewards(trajs, *no, prev_traj_local=prev,
                                                   weights={"w_smooth": 0.2})
        self.assertEqual(float(comps["r_smooth"][1]), 0.0)
        self.assertLess(float(comps["r_smooth"][0]), 0.0)
        lane = torch.stack([torch.full((50,), 3.0), torch.linspace(-5, 40, 50)], dim=-1)
        _, comps = prefs.compute_hindsight_rewards(trajs, *no, lane_ref=lane)
        self.assertLess(float(comps["r_lane"][0]), 0.0)
        with self.assertRaises(KeyError):
            prefs.compute_hindsight_rewards(trajs, *no, weights={"w_bogus": 1.0})


class TestPreferencePairs(unittest.TestCase):
    def test_pair_and_factorization(self):
        rewards = torch.zeros(1024)
        rewards[37] = 2.0
        rewards[500] = -1.0
        pair = prefs.extract_preference_pairs(rewards, 500, min_margin=0.5)
        self.assertEqual((pair["chosen_idx"], pair["rejected_idx"]), (37, 500))
        self.assertEqual((pair["chosen_row"], pair["chosen_col"]), divmod(37, 16))
        self.assertEqual((pair["rejected_row"], pair["rejected_col"]), divmod(500, 16))
        self.assertAlmostEqual(pair["margin"], 3.0)
        self.assertIsNone(prefs.extract_preference_pairs(rewards, 37))  # already best
        rewards[500] = 1.8
        self.assertIsNone(prefs.extract_preference_pairs(rewards, 500, min_margin=0.5))

    def test_build_sample_and_cli(self):
        l2g = carla_lidar2global(0.0, 0.0, 1.84, 0.0)
        fine = torch.cat([straight_trajs([4.0] * 8), straight_trajs([4.0] * 8, lateral=6.0)])
        frames = []
        for s in range(60):
            fr = make_frame(s, l2g, [actor(9, 6.0, 0.0, ex=1.0, ey=1.0)], ego_xy=(0.1 * s, 0.0))
            fr["planning_intermediates"] = {
                "fine_traj_reg": fine.half(), "selected_idx_final": 0, "selected_idx_raw": 0,
                "lon_anchor_filter": torch.zeros(8, 6),
            }
            fr["traj_final"] = fine[0]
            frames.append(fr)
        s = prefs.build_sample(frames, 10, "fail")
        self.assertTrue(s["selected_collides"])
        self.assertIsNotNone(s["pair"])
        self.assertGreaterEqual(s["pair"]["chosen_idx"], 8)  # a laterally offset (safe) candidate
        self.assertEqual(s["pair"]["rejected_idx"], 0)
        self.assertEqual(s["num_lon"], 8)
        self.assertIsNotNone(s["prev_traj_local"])

        with tempfile.TemporaryDirectory() as tmp:
            save_dir = os.path.join(tmp, "save")
            for name in ("RouteScenario_1_rep0_a", "RouteScenario_2_rep0_b"):
                os.makedirs(os.path.join(save_dir, name))
                torch.save({"frames": frames}, os.path.join(save_dir, name, "full_trace.pt"))
            records = [
                {"route_id": "RouteScenario_1_rep0", "save_name": "RouteScenario_1_rep0_a",
                 "status": "Completed",
                 "infractions": {"collisions_vehicle": ["Agent collided at (x=4.0, y=0.0, z=0.0)"]}},
                {"route_id": "RouteScenario_2_rep0", "save_name": "RouteScenario_2_rep0_b",
                 "status": "Completed", "infractions": {"collisions_vehicle": []}},
            ]
            merged = os.path.join(tmp, "merged.json")
            with open(merged, "w") as f:
                json.dump({"_checkpoint": {"records": records}}, f)
            out = os.path.join(tmp, "out", "prefs.pt")
            with mock.patch("sys.stdout"):
                summary = prefs.main(["--merged-json", merged, "--save-dir", save_dir,
                                      "--output", out, "--anchor-ratio", "0.5"])
            data = prefs.torch_load(out)
            # fail_idx = frame 40 (x = 4.0) -> window [15, 38]
            self.assertEqual(summary["num_fail_frames"], 24)
            self.assertEqual(summary["num_anchor_frames"], 12)
            fail_steps = sorted(x["step"] for x in data["samples"] if x["kind"] == "fail")
            self.assertEqual((fail_steps[0], fail_steps[-1]), (15, 38))


class TestRewardDefaults(unittest.TestCase):
    def test_smoothness_disabled_by_default(self):
        self.assertEqual(prefs.DEFAULT_REWARD_WEIGHTS["w_smooth"], 0.0)


# ---------------------------------------------------------------------------
# GRPO / DPO losses
# ---------------------------------------------------------------------------
def _expected_reward(logits, rewards):
    return float((torch.softmax(logits, -1) * rewards).sum(-1).mean())


class TestGRPO(unittest.TestCase):
    def test_matches_formula(self):
        torch.manual_seed(2)
        pol, ref, r = torch.randn(3, 50), torch.randn(3, 50), torch.randn(3, 50)
        loss, m = rl_losses.hierarchical_grpo_loss(pol, ref, r, kl_beta=0.1)
        adv = (r - r.mean(-1, keepdim=True)) / (r.std(-1, keepdim=True) + 1e-6)
        lp, lr = torch.log_softmax(pol, -1), torch.log_softmax(ref, -1)
        pg = -(lp.exp() * adv).sum(-1).mean()
        kl = (lp.exp() * (lp - lr)).sum(-1).mean()
        self.assertTrue(torch.allclose(loss, pg + 0.1 * kl, atol=1e-6))
        self.assertTrue(torch.allclose(m["kl"], kl, atol=1e-6))
        # all-ones mask == no mask
        loss_m, _ = rl_losses.hierarchical_grpo_loss(pol, ref, r, kl_beta=0.1,
                                                     ref_mask=torch.ones(3, 50, dtype=torch.bool))
        self.assertTrue(torch.allclose(loss, loss_m, atol=1e-5))

    def test_optimization_increases_expected_reward(self):
        torch.manual_seed(3)
        ref = torch.randn(4, 64)
        rewards = torch.randn(4, 64)
        logits = ref.clone().requires_grad_(True)
        opt = torch.optim.Adam([logits], lr=0.05)
        history = [_expected_reward(logits.detach(), rewards)]
        for _ in range(20):
            loss, m = rl_losses.hierarchical_grpo_loss(logits, ref, rewards, kl_beta=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
            history.append(_expected_reward(logits.detach(), rewards))
        self.assertTrue(all(b > a for a, b in zip(history, history[1:])), history)
        _, m = rl_losses.hierarchical_grpo_loss(logits, ref, rewards)
        self.assertLess(float(m["kl"]), 1.0)
        self.assertGreaterEqual(float(m["kl"]), 0.0)

    def test_coarse_marginal_optimization(self):
        torch.manual_seed(4)
        num_lat, num_lon = 8, 16
        fine_r = torch.randn(2, num_lat * num_lon)
        lat_r, lon_r = rl_losses.marginal_rewards(fine_r, num_lat, num_lon)
        grid = fine_r.reshape(2, num_lat, num_lon)
        self.assertTrue(torch.equal(lat_r[:, 3], grid[:, 3, :].max(-1).values))
        self.assertTrue(torch.equal(lon_r[:, 5], grid[:, :, 5].max(-1).values))
        ref_lat, ref_lon = torch.randn(2, num_lat), torch.randn(2, num_lon)
        lat = ref_lat.clone().requires_grad_(True)
        lon = ref_lon.clone().requires_grad_(True)
        opt = torch.optim.Adam([lat, lon], lr=0.05)

        def score():
            return _expected_reward(lat.detach(), lat_r) + _expected_reward(lon.detach(), lon_r)

        history = [score()]
        for _ in range(20):
            loss, m = rl_losses.coarse_marginal_grpo_loss(
                lat, lon, ref_lat, ref_lon, fine_r, num_lat, num_lon, kl_beta=0.05
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
            history.append(score())
        self.assertTrue(all(b > a for a, b in zip(history, history[1:])), history)
        self.assertLess(float(m["lat_kl"]), 1.0)
        self.assertLess(float(m["lon_kl"]), 1.0)

    def test_marginal_valid_mask(self):
        fine_r = torch.tensor([[5.0, 1.0, 2.0, 3.0]])
        valid = torch.tensor([[False, True, True, True]])
        lat, lon = rl_losses.marginal_rewards(fine_r, 2, 2, valid)
        self.assertEqual(lat.tolist(), [[1.0, 3.0]])
        self.assertEqual(lon.tolist(), [[2.0, 3.0]])

    def test_masked_kl(self):
        torch.manual_seed(5)
        pol, ref = torch.randn(2, 10), torch.randn(2, 10)
        mask = torch.zeros(2, 10, dtype=torch.bool)
        mask[0, :4] = True  # row 1 fully masked -> KL 0
        kl = rl_losses.masked_kl(pol, ref, mask)
        lp, lr = torch.log_softmax(pol[0, :4], -1), torch.log_softmax(ref[0, :4], -1)
        self.assertAlmostEqual(float(kl[0]), float((lp.exp() * (lp - lr)).sum()), places=5)
        self.assertEqual(float(kl[1]), 0.0)
        p = pol.clone().requires_grad_(True)
        rl_losses.masked_kl(p, ref, mask).sum().backward()
        self.assertTrue(bool(torch.isfinite(p.grad).all()))


class TestDPO(unittest.TestCase):
    def test_optimization_drives_accuracy_to_one(self):
        torch.manual_seed(6)
        bsz, num = 64, 32
        ref = torch.randn(bsz, num)
        logits = (ref + 0.5 * torch.randn(bsz, num)).requires_grad_(True)
        chosen = torch.randint(0, num, (bsz,))
        rejected = (chosen + torch.randint(1, num, (bsz,))) % num
        _, m0 = rl_losses.hierarchical_dpo_loss(logits, ref, chosen, rejected, beta=0.1)
        self.assertTrue(0.3 <= float(m0["accuracy"]) <= 0.7, float(m0["accuracy"]))
        opt = torch.optim.Adam([logits], lr=0.1)
        margins = [float(m0["logp_margin"])]
        for _ in range(50):
            loss, m = rl_losses.hierarchical_dpo_loss(logits, ref, chosen, rejected, beta=0.1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            _, m = rl_losses.hierarchical_dpo_loss(logits, ref, chosen, rejected, beta=0.1)
            margins.append(float(m["logp_margin"]))
        self.assertEqual(float(m["accuracy"]), 1.0)
        self.assertTrue(all(b > a for a, b in zip(margins, margins[1:])))
        self.assertLess(float(m["loss"]), float(m0["loss"]))


class TestSFT(unittest.TestCase):
    def test_matches_cross_entropy(self):
        torch.manual_seed(8)
        logits, rewards, ref = torch.randn(3, 40), torch.randn(3, 40), torch.randn(3, 40)
        loss, m = rl_losses.hierarchical_sft_loss(logits, rewards, temperature=2.0)
        ce = torch.nn.functional.cross_entropy(logits / 2.0, rewards.argmax(-1))
        self.assertTrue(torch.allclose(loss, ce, atol=1e-6))
        self.assertEqual(set(m), {"sft_ce", "kl", "expected_reward"})
        self.assertEqual(float(m["kl"]), 0.0)
        # KL term is added only when ref_logits is given and kl_beta > 0
        loss_kl, m_kl = rl_losses.hierarchical_sft_loss(logits, rewards, ref, kl_beta=0.3)
        kl = rl_losses.masked_kl(logits, ref).mean()
        ce1 = torch.nn.functional.cross_entropy(logits, rewards.argmax(-1))
        self.assertTrue(torch.allclose(loss_kl, ce1 + 0.3 * kl, atol=1e-6))
        self.assertTrue(torch.allclose(m_kl["kl"], kl, atol=1e-6))
        loss_nobeta, _ = rl_losses.hierarchical_sft_loss(logits, rewards, ref, kl_beta=0.0)
        self.assertTrue(torch.allclose(loss_nobeta, ce1, atol=1e-6))

    def test_optimization_decreases_ce_with_bounded_kl(self):
        torch.manual_seed(9)
        ref = torch.randn(4, 64)
        rewards = torch.randn(4, 64)
        logits = ref.clone().requires_grad_(True)
        mask = torch.ones(4, 64, dtype=torch.bool)
        mask[:, 50:] = False
        opt = torch.optim.Adam([logits], lr=0.05)
        ces, kls = [], []
        for _ in range(30):
            loss, m = rl_losses.hierarchical_sft_loss(logits, rewards, ref, kl_beta=0.1, ref_mask=mask)
            opt.zero_grad()
            loss.backward()
            opt.step()
            ces.append(float(m["sft_ce"]))
            kls.append(float(m["kl"]))
        self.assertTrue(all(b < a for a, b in zip(ces, ces[1:])), ces)
        self.assertEqual(kls[0], 0.0)  # policy == reference at step 0
        self.assertTrue(all(0.0 <= k < 5.0 for k in kls), kls)
        self.assertTrue(bool(torch.isfinite(logits.grad).all()))
        _, m_end = rl_losses.hierarchical_sft_loss(logits, rewards)
        self.assertGreater(float(m_end["expected_reward"]), _expected_reward(ref, rewards))


# ---------------------------------------------------------------------------
# train_scorer_rl CLI (no MMCV needed: mmcv/mmdet are imported lazily)
# ---------------------------------------------------------------------------
class TestTrainScorerCLI(unittest.TestCase):
    BASE = ["--config", "c.py", "--checkpoint", "x.pth", "--prefs", "p.pt", "--output-dir", "out"]

    @classmethod
    def setUpClass(cls):
        cls.train = _load_module("phase1_train_scorer_rl", "tools/rl/train_scorer_rl.py")

    def test_defaults(self):
        args = self.train.parse_args(self.BASE)
        self.assertEqual(args.loss_type, "grpo")
        self.assertTrue(args.risk_stratified)
        self.assertEqual((args.k_stop, args.k_slow, args.k_left, args.k_right), (2, 3, 0, 0))

    def test_sft_and_risk_flags(self):
        args = self.train.parse_args(self.BASE + [
            "--loss-type", "sft", "--no-risk-stratified",
            "--k-stop", "4", "--k-slow", "5", "--k-left", "1", "--k-right", "2",
        ])
        self.assertEqual(args.loss_type, "sft")
        self.assertFalse(args.risk_stratified)
        self.assertEqual((args.k_stop, args.k_slow, args.k_left, args.k_right), (4, 5, 1, 2))
        self.assertTrue(self.train.parse_args(self.BASE + ["--risk-stratified"]).risk_stratified)
        with mock.patch("sys.stderr"), self.assertRaises(SystemExit):
            self.train.parse_args(self.BASE + ["--loss-type", "ppo"])

    def test_apply_risk_stratified_env(self):
        env = self.train.apply_risk_stratified_env(
            self.train.parse_args(self.BASE + ["--k-left", "1"]), {})
        self.assertEqual(env, {"SPARSEDRIVE_RISK_STRATIFIED": "1", "SPARSEDRIVE_K_STOP": "2",
                               "SPARSEDRIVE_K_SLOW": "3", "SPARSEDRIVE_K_LEFT": "1",
                               "SPARSEDRIVE_K_RIGHT": "0"})
        env = self.train.apply_risk_stratified_env(
            self.train.parse_args(self.BASE + ["--no-risk-stratified"]), {"SPARSEDRIVE_RISK_STRATIFIED": "1"})
        self.assertEqual(env, {"SPARSEDRIVE_RISK_STRATIFIED": "0"})


# ---------------------------------------------------------------------------
# Zero-leakage training route slicer
# ---------------------------------------------------------------------------
routes_xml = _load_module("phase1_make_train_routes", "scripts/make_train_routes_xml.py")


def _route_xml(rid, town, points, scenarios=()):
    wps = "".join('<position x="{}" y="{}" z="0.0"/>'.format(x, y) for x, y in points)
    scens = "".join(
        '<scenario name="{t}_{i}" type="{t}"><trigger_point x="{x}" y="{y}" z="0.0" yaw="0"/></scenario>'
        .format(t=t, i=i, x=x, y=y) for i, (t, x, y) in enumerate(scenarios))
    return ('<route id="{}" town="{}"><weathers><weather route_percentage="0"/></weathers>'
            '<waypoints>{}</waypoints><scenarios>{}</scenarios></route>').format(rid, town, wps, scens)


class TestMakeTrainRoutes(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.pts1 = [(50.0 * i, 0.0) for i in range(21)]          # Town01, 1 km along +x
        self.pts2 = [(0.0, 60.0 * i) for i in range(11)]          # Town02, 600 m along +y
        scen1 = [("EnterActorFlow", 100.0, 0.0), ("EnterActorFlow", 410.0, 0.0),
                 ("EnterActorFlow", 720.0, 0.0), ("ParkingExit", 260.0, 0.0),
                 ("YieldToEmergencyVehicle", 900.0, 0.0)]
        scen2 = [("ParkingExit", 0.0, 300.0), ("Accident", 0.0, 500.0)]
        self.train_xml = os.path.join(self.tmp.name, "train.xml")
        with open(self.train_xml, "w") as f:
            f.write("<routes>" + _route_xml("100", "Town01", self.pts1, scen1)
                    + _route_xml("200", "Town02", self.pts2, scen2) + "</routes>")
        # Leak 1: a test route starting 5 m from the window start of train_100_s1.
        start, _ = routes_xml.select_window(self.pts1, (410.0, 0.0), 120.0, 260.0)
        sx, sy = self.pts1[start]
        # Not a leak: same x/y as train_200_s0's start, but in a different town.
        start2, _ = routes_xml.select_window(self.pts2, (0.0, 300.0), 120.0, 260.0)
        tx, ty = self.pts2[start2]
        # Leak 2: a test route id equal to a generated id (start far away).
        self.test_xml = os.path.join(self.tmp.name, "test.xml")
        with open(self.test_xml, "w") as f:
            f.write("<routes>" + _route_xml("1", "Town01", [(sx + 3.0, sy + 4.0), (sx + 200.0, sy)])
                    + _route_xml("train_200_s1", "Town05", [(9999.0, 9999.0), (9999.0, 9000.0)])
                    + _route_xml("2", "Town03", [(tx, ty), (500.0, 500.0)]) + "</routes>")
        self.out = os.path.join(self.tmp.name, "out", "train_short.xml")

    def _run(self, *extra):
        with mock.patch("sys.stdout"):
            summary = routes_xml.main(["--train-xml", self.train_xml, "--test-xml", self.test_xml,
                                       "--output", self.out] + list(extra))
        return summary, ET.parse(self.out).getroot().findall("route")

    def test_window_brackets_trigger_within_bounds(self):
        for trig in [(100.0, 0.0), (410.0, 0.0), (980.0, 0.0), (5.0, 0.0)]:
            s, e = routes_xml.select_window(self.pts1, trig, 120.0, 260.0)
            length = routes_xml.polyline_length(self.pts1[s:e + 1])
            self.assertTrue(120.0 <= length <= 260.0, (trig, length))
            self.assertTrue(self.pts1[s][0] <= trig[0] <= self.pts1[e][0], trig)
        # fallback: bracketing pair longer than max_dist is kept as-is
        self.assertEqual(routes_xml.select_window([(0.0, 0.0), (500.0, 0.0)], (250.0, 0.0), 120.0, 260.0), (0, 1))
        self.assertIsNone(routes_xml.select_window([(0.0, 0.0), (50.0, 0.0)], (25.0, 0.0), 120.0, 260.0))

    def test_slices_skip_leaks_and_verify(self):
        summary, routes = self._run()
        ids = [r.attrib["id"] for r in routes]
        self.assertEqual(summary["num_routes"], 5)
        self.assertEqual(summary["skipped_leak"], 2)
        self.assertEqual(summary["test_overlap"], 0)
        self.assertNotIn("train_100_s1", ids)     # start within 20 m of a test start
        self.assertNotIn("train_200_s1", ids)     # id collides with a test id
        self.assertEqual(len(ids), len(set(ids)))
        for r in routes:
            self.assertTrue(r.attrib["id"].startswith("train_"))
            self.assertEqual(len(r.find("scenarios").findall("scenario")), 1)
            self.assertIsNotNone(r.find("weathers"))
            self.assertGreaterEqual(len(r.find("waypoints").findall("position")), 2)
        # the Town03 test start coincides in x/y but is a different town -> no leak
        self.assertIn("train_200_s0", ids)

        test_ids, test_starts = routes_xml.load_test_index(self.test_xml)
        leaking = [r for r in routes if r.attrib["town"] == "Town01"][:1]
        first = leaking[0].find("waypoints").find("position")
        first.set("x", str(test_starts["Town01"][0][0] + 1.0))
        first.set("y", str(test_starts["Town01"][0][1]))
        with self.assertRaises(AssertionError):
            routes_xml.verify_zero_leakage(leaking, test_ids, test_starts)

    def test_round_robin_balance(self):
        # Leak-free pools: EnterActorFlow x2, ParkingExit x2, YieldToEmergencyVehicle x1
        # (Accident was removed by the id leak). Priority types lead each cycle.
        summary, routes = self._run("--max-routes", "4")
        types = [r.find("scenarios").find("scenario").attrib["type"] for r in routes]
        self.assertEqual(types, ["EnterActorFlow", "YieldToEmergencyVehicle", "ParkingExit", "EnterActorFlow"])
        self.assertEqual(summary["scenario_types"],
                         {"EnterActorFlow": 2, "YieldToEmergencyVehicle": 1, "ParkingExit": 1})


class TestCandidateIdentity(unittest.TestCase):
    def test_ids_and_alignment(self):
        torch.manual_seed(7)
        path_vocab, vel_vocab = torch.randn(20, 15, 2), torch.randn(10, 6)
        path_sel = torch.tensor([[4, 17, 2], [0, 5, 19]])
        vel_sel = torch.tensor([[9, 1], [3, 3]])
        path_ids = rl_losses.match_vocab_ids(path_vocab[path_sel], path_vocab)
        vel_ids = rl_losses.match_vocab_ids(vel_vocab[vel_sel], vel_vocab)
        self.assertTrue(torch.equal(path_ids, path_sel))
        self.assertTrue(torch.equal(vel_ids, vel_sel))
        ids = rl_losses.fine_candidate_ids(path_ids, vel_ids, 10)
        self.assertEqual(ids[0].tolist(), [49, 41, 179, 171, 29, 21])  # row-major lat x lon

        ref_ids = torch.tensor([[171, 49, 7], [53, 3, 999]])
        ref_vals = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        vals, found = rl_losses.align_by_ids(ids, ref_ids, ref_vals)
        self.assertEqual(found[0].tolist(), [True, False, False, True, False, False])
        self.assertEqual(vals[0].tolist(), [2.0, 0.0, 0.0, 1.0, 0.0, 0.0])
        self.assertEqual(ids[1].tolist(), [3, 3, 53, 53, 193, 193])
        self.assertEqual(vals[1].tolist(), [5.0, 5.0, 4.0, 4.0, 0.0, 0.0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
