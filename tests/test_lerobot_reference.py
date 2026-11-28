"""gradsim_return on a real LeRobot Diffusion Policy (curation/lerobot_reference.py). CPU only, tiny random checkpoint
(launch/rollouts.py write_fake_checkpoints) and a tiny image dataset written with LeRobotDataset.create."""

import numpy as np
import pytest
import torch

from robocurate.config import load_protocol
from robocurate.curation.rollouts import RolloutResult, RolloutService
from robocurate.paths import repo_root

PROTO = load_protocol(repo_root() / "configs/protocol.yaml")
REPO_ID = "robocurate/tiny_pusht"
LENGTHS = (6, 9, 1)  # includes a one-frame episode: every window index clamps to frame 0
K = 4  # timesteps per sample in these tests (the entrant uses 64); speed only


@pytest.fixture(scope="module")
def ckpts(tmp_path_factory):
    from robocurate.launch.rollouts import write_fake_checkpoints

    root = tmp_path_factory.mktemp("ref")
    diff, act = root / "diffusion/pretrained_model", root / "act/pretrained_model"
    write_fake_checkpoints([diff], "diffusion", "pusht", "PushT-v0")
    write_fake_checkpoints([act], "act", "pusht", "PushT-v0")
    return diff, act


@pytest.fixture(scope="module")
def tiny_dataset(tmp_path_factory):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    root = tmp_path_factory.mktemp("ds") / "tiny_pusht"
    rng = np.random.default_rng(0)
    feats = {"observation.image": {"dtype": "image", "shape": (96, 96, 3), "names": ["height", "width", "channel"]},
             "observation.state": {"dtype": "float32", "shape": (2,), "names": None},
             "action": {"dtype": "float32", "shape": (2,), "names": None}}
    ds = LeRobotDataset.create(repo_id=REPO_ID, fps=10, features=feats, root=root, use_videos=False)
    raw = []
    for T in LENGTHS:
        ep = {"observation.image": rng.integers(0, 256, (T, 96, 96, 3), dtype=np.uint8),
              "observation.state": rng.normal(size=(T, 2)).astype(np.float32),
              "action": rng.normal(size=(T, 2)).astype(np.float32)}
        for t in range(T):
            ds.add_frame({"task": "push the T", **{k: v[t] for k, v in ep.items()}})
        ds.save_episode()
        raw.append(ep)
    ds.finalize()
    return root, raw


@pytest.fixture(scope="module")
def ref(ckpts, tiny_dataset):
    from robocurate.curation.lerobot_reference import load_reference

    return load_reference(ckpts[0], "pusht", "PushT-v0", "cpu", tiny_dataset[0], REPO_ID)


def _obs(ep):  # raw episode arrays as the rollout backend records them (images (T, C, H, W) uint8)
    return {"observation.state": ep["observation.state"],
            "observation.image": ep["observation.image"].transpose(0, 3, 1, 2)}


def test_load_reference_wraps_diffusion_only(ref, ckpts):
    from robocurate.curation.lerobot_reference import LeRobotDiffusionReference, load_reference

    assert isinstance(ref, LeRobotDiffusionReference) and ref.policy_family == "diffusion"
    assert ref.config.pretrained_path == str(ckpts[0])
    plain = load_reference(ckpts[1], "pusht", "PushT-v0", "cpu")
    assert plain.config.type == "act" and not hasattr(plain, "square_grad_sum")
    with pytest.raises(ValueError, match="diffusion"):
        LeRobotDiffusionReference(plain, None)


def test_rollout_windows_equal_lerobot_training_windows(ref, tiny_dataset):
    """Rollout samples use our windowing; dataset samples use LeRobotDataset with the policy's delta_timestamps.
    They must be the same tensors for the same frames (incl. clamped padding at both episode edges)."""
    _, raw = tiny_dataset
    for e, ep in enumerate(raw):
        ours = ref.windows(_obs(ep), ep["action"])
        theirs = ref.episode_samples(e)
        assert set(ours) == set(theirs)
        for k in ours:
            assert ours[k].shape == theirs[k].shape, k
            torch.testing.assert_close(ours[k], theirs[k], rtol=0, atol=1e-6, msg=k)
        assert ours["action"].shape == (LENGTHS[e], ref.config.horizon, 2)
        assert ours["observation.image"].shape == (LENGTHS[e], ref.config.n_obs_steps, 3, 96, 96)


def test_grad_of_sum_equals_sum_of_per_sample_grads(ckpts, tiny_dataset):
    """Chunk size 1 is the per-sample gradient, summed. Eval mode keeps samples independent (BatchNorm uses running
    stats), so any chunking gives the same vector. Checked in float64: in float32, CPU conv kernels change with the
    batch size (encoder outputs differ by ~1e-6 from 16 images up), which moves the gradient by ~1e-3 relative."""
    from robocurate.curation.lerobot_reference import load_reference

    ref = load_reference(ckpts[0], "pusht", "PushT-v0", "cpu")
    ep = tiny_dataset[1][1]
    s = {k: v.double() for k, v in ref.windows(_obs(ep), ep["action"]).items()}
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)  # the UNet's timestep embedding is built in the default dtype
    try:
        ref.lerobot_policy.double()
        ref.preprocessor = lambda b: b  # elementwise per sample; not what is under test
        sch = ref.lerobot_policy.diffusion.noise_scheduler
        sch.alphas_cumprod = sch.alphas_cumprod.double()
        g = {}
        for chunk in (1, 4, 64):
            ref.sample_chunk = chunk
            g[chunk] = ref.square_grad_sum(s, torch.Generator().manual_seed(3), n_timesteps=K).double()
    finally:
        torch.set_default_dtype(old)
    assert g[1].shape == (ref.n_params(),) and torch.isfinite(g[1]).all() and g[1].norm() > 0
    for chunk in (4, 64):
        assert float((g[chunk] - g[1]).norm() / g[1].norm()) < 1e-6


class _StubBackend:
    """Replays the tiny dataset's episodes as rollouts (success alternates), with recorded observations."""

    def __init__(self, raw):
        self.raw, self.calls = raw, []

    def run(self, policy, seeds):
        self.calls.append((policy, list(seeds)))
        out = []
        for i, s in enumerate(seeds):
            ep = self.raw[i % len(self.raw)]
            out.append(RolloutResult(int(s), i % 2 == 0, len(ep["action"]), ep["observation.state"], ep["action"],
                                     observations=_obs(ep)))
        return out


def test_gradsim_scores_large_path_matches_toy_definition(ref, tiny_dataset, monkeypatch):
    """gradsim_return on the adapter: one finite score per episode, reproducible for a seed, and equal to the toybed
    definition sum_i g_i . u recomputed from the same draws."""
    from robocurate.cleaners.entrants import gradsim_return as G
    from robocurate.data.episodes import DatasetView, EpisodeData

    root, raw = tiny_dataset
    view = DatasetView([EpisodeData(e, "push the T", ep["action"], ep["observation.state"],
                                    np.arange(len(ep["action"])) / 10) for e, ep in enumerate(raw)], fps=10)
    monkeypatch.setattr(G, "N_ROLLOUTS", 3)
    monkeypatch.setattr(ref, "n_timesteps", K)

    def run():
        be = _StubBackend(raw)
        svc = RolloutService.from_protocol(PROTO, be, cap=3)
        psi, diag = G.gradsim_scores(ref, view, svc, seed=11)
        return psi, diag, be

    psi, diag, be = run()
    psi2, _, _ = run()
    assert set(psi) == {0, 1, 2} and all(np.isfinite(v) for v in psi.values())
    assert psi == psi2
    assert diag["family"] == "diffusion" and diag["n_rollouts"] == 3 and diag["n_success"] == 2
    assert be.calls[0][0] is ref  # the backend gets the wrapper (it unwraps it and records observations)
    lo, hi = PROTO.curation_seed_range
    assert all(lo <= s <= hi for s in be.calls[0][1])

    # Same draws, recomputed by hand: rollouts first (in order, signed by success), then episodes (in view order),
    # as the entrant consumes the generator. Per-sample additivity is the float64 test above.
    gen = torch.Generator().manual_seed(11)
    u = sum((1.0 if r.success else -1.0) * ref.square_grad_sum(ref.rollout_samples(r), gen)
            for r in be.run(None, be.calls[0][1]))
    for e in view:
        g = ref.square_grad_sum(ref.episode_samples(e), gen)
        assert psi[e.episode_index] == pytest.approx(float(g @ u), rel=1e-5, abs=1e-7)


@pytest.mark.slow
def test_lerobot_rollout_backend_runs_pusht_on_cpu(ref):
    """The real rollout path (LeRobot make_env + eval rollout) on CPU: the wrapper is unwrapped and observations are
    recorded for it; a plain policy (demo_score) gets states only. Then the adapter consumes the rollout."""
    from robocurate.curation.rollouts import LeRobotRolloutBackend

    be = LeRobotRolloutBackend("pusht", "PushT-v0", n_envs=2, device="cpu", episode_length=5)
    lo, _ = PROTO.curation_seed_range
    res = be.run(ref, [lo, lo + 1])
    assert [r.seed for r in res] == [lo, lo + 1]
    for r in res:
        assert 1 <= r.length <= 5 and r.states.shape == (r.length, 2) and r.actions.shape == (r.length, 2)
        img = r.observations["observation.image"]
        assert img.dtype == np.uint8 and img.shape == (r.length, 3, 96, 96)
        g = ref.square_grad_sum(ref.rollout_samples(r), torch.Generator().manual_seed(0), n_timesteps=K)
        assert torch.isfinite(g).all() and g.norm() > 0
    plain = be.run(ref.lerobot_policy, [lo + 2])
    assert plain[0].observations is None and plain[0].states.shape[1] == 2


@pytest.mark.slow
def test_gpu_phase_rollouts_dry_run_task_b(tmp_path, scratch_env):
    """launch/rollouts.py on the Task B recipe with fake diffusion checkpoints (it supported ACT only before):
    D-033 checkpoint paths, D-034 seeds, camera frames written into a LeRobot dataset."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from robocurate.launch.rollouts import generate

    repo = repo_root()
    rep = generate(str(repo / "configs/mixtures/pusht_diffusion_v1.yaml"),
                   str(repo / "configs/tasks/pusht_diffusion.yaml"), tmp_path / "out", tmp_path / "m0run", 1000,
                   str(repo / "configs/protocol.yaml"), "cpu",
                   fake=True, max_episodes=1, episode_length=4)
    (name, src), = rep["sources"].items()
    lo, hi = PROTO.generation_seed_range
    assert lo <= src["seed_range"][0] <= src["seed_range"][1] <= hi
    assert sorted(src["checkpoints"]) == ["0.1", "0.3", "0.6", "1.0"] and src["n"] == 4
    ds = LeRobotDataset(f"robocurate/pusht_diffusion_v1_{name}", root=src["root"])
    assert ds.meta.total_episodes == 4 and ds[0]["observation.image"].shape == (3, 96, 96)
