"""LeRobot Diffusion Policy checkpoint as the reference policy of gradsim_return (D-036) on real tasks.

The toybed policy (tests/toybed/diffusion.py) has a flat observation vector, a small MLP denoiser and per-sample
gradients. A LeRobot DiffusionPolicy conditions on camera frames and has ~10^8 parameters, so per-sample gradient
vectors are out of reach. gradsim_return's score is linear in the gradients:

    score(e) = sum_{i in e} g_i . u = (grad of sum_{i in e} f_i) . u,     u = sum_r R_r * grad of sum_{i in r} f_i

so this adapter returns the gradient of a SUM of CUPID "square" outputs over a set of samples (one backward pass per
chunk), never per-sample gradients. The quantity is the same as the toybed path's; only the reduction order differs.

Everything model-side is LeRobot's own code (lerobot 0.6.1, paths relative to site-packages/lerobot/):
  * samples: dataset episodes go through LeRobotDataset with the policy's delta_timestamps
    (datasets/factory.py:34 resolve_delta_timestamps; configuration_diffusion.py:251-256 delta indices), i.e. exactly
    the training windows. Rollouts use the same windows, clamped at the episode edges the way LeRobotDataset pads
    (tested equal to LeRobotDataset in tests/test_lerobot_reference.py).
  * normalization: the checkpoint's own preprocessor pipeline (policies/factory.py:150 make_pre_post_processors).
  * model output: image keys stacked as DiffusionPolicy.forward does (modeling_diffusion.py:163-171), global
    conditioning from DiffusionModel._prepare_global_conditioning (:270-306), noise from the policy's
    noise_scheduler.add_noise (:372), prediction from DiffusionModel.unet (:375).
  * CUPID's "square" output: mean over the action chunk of the model output squared, averaged over NUM_TIMESTEPS (64)
    random timesteps with fresh noise (agiachris/cupid@2941eba modelout_functions.py:116-119; train_trak.sh:316).
  * parameters: every trainable parameter of the policy, observation encoder included. CUPID's default
    (train_trak_diffusion.py:48, 117-121: --model_keys None -> grad_wrt None -> all parameters).

The policy stays in eval mode: BatchNorm uses running statistics, so samples do not interact and the gradient of the
sum equals the sum of per-sample gradients (tested).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from robocurate.cleaners.entrants.cupid import NUM_TIMESTEPS

SAMPLE_CHUNK = 8  # samples per backward pass (x NUM_TIMESTEPS UNet evaluations); memory only, not results


def window_indices(length: int, deltas: Sequence[int]) -> np.ndarray:
    """(length, len(deltas)) frame indices t + delta, clamped to [0, length - 1] as LeRobotDataset pads."""
    t = np.arange(length)[:, None] + np.asarray(list(deltas), dtype=np.int64)[None, :]
    return np.clip(t, 0, length - 1)


class LeRobotDiffusionReference:
    """Read-only wrapper exposing a LeRobot DiffusionPolicy through gradsim_return's large-model interface.

    policy_family          "diffusion" (gradsim_return enablement, D-036)
    reseed(seed)           seeds torch's global RNG, which LeRobot's conditional_sample draws from; returns self
    rollout_samples(r)     windows of a RolloutResult recorded with observations (LeRobotRolloutBackend)
    episode_samples(e)     windows of a dataset episode, read through LeRobotDataset with delta_timestamps
    square_grad_sum(s, g)  flat gradient of the sum of CUPID square outputs over samples s
    lerobot_policy         the wrapped policy, which the rollout backend runs as is
    """

    policy_family = "diffusion"
    wants_rollout_observations = True

    def __init__(self, policy: Any, preprocessor: Any, dataset_root: str | Path | None = None,
                 repo_id: str | None = None, device: str = "cpu", sample_chunk: int = SAMPLE_CHUNK):
        if policy.config.type != "diffusion":
            raise ValueError(f"LeRobotDiffusionReference needs a diffusion policy, got {policy.config.type!r}")
        self.lerobot_policy = policy
        self.preprocessor = preprocessor
        self.dataset_root = None if dataset_root is None else Path(dataset_root)
        self.repo_id = repo_id
        self.device = device
        self.sample_chunk = int(sample_chunk)
        self.n_timesteps = NUM_TIMESTEPS  # CUPID's 64 (train_trak.sh:316); tests lower it for speed
        self._ds = None
        policy.eval()

    # -- passthroughs used by the rollout backend and the entrants --------------------------------------------------
    @property
    def config(self) -> Any:
        return self.lerobot_policy.config

    def eval(self) -> LeRobotDiffusionReference:
        self.lerobot_policy.eval()
        return self

    def reseed(self, seed: int) -> LeRobotDiffusionReference:
        torch.manual_seed(int(seed))
        return self

    @property
    def num_train_timesteps(self) -> int:
        return int(self.lerobot_policy.diffusion.noise_scheduler.config.num_train_timesteps)

    def _params(self) -> list[tuple[str, torch.nn.Parameter]]:
        return [(k, p) for k, p in self.lerobot_policy.named_parameters() if p.requires_grad]

    def n_params(self) -> int:
        return sum(p.numel() for _, p in self._params())

    # -- samples ----------------------------------------------------------------------------------------------------
    def _obs_keys(self) -> list[str]:
        from lerobot.utils.constants import OBS_ENV_STATE, OBS_STATE

        cfg = self.config
        keys = [OBS_STATE, *cfg.image_features]
        if cfg.env_state_feature:
            keys.append(OBS_ENV_STATE)
        return keys

    def windows(self, observations: dict[str, np.ndarray], actions: np.ndarray) -> dict[str, torch.Tensor]:
        """Training windows from one episode's per-frame arrays. Images (T, C, H, W), uint8 or float in [0, 1]."""
        from lerobot.utils.constants import ACTION

        cfg = self.config
        T = int(len(actions))
        oi = window_indices(T, cfg.observation_delta_indices)
        ai = window_indices(T, cfg.action_delta_indices)
        out: dict[str, torch.Tensor] = {}
        for k in self._obs_keys():
            x = np.asarray(observations[k])
            if x.dtype == np.uint8:
                x = x.astype(np.float32) / 255.0
            out[k] = torch.as_tensor(x[oi], dtype=torch.float32)
        out[ACTION] = torch.as_tensor(np.asarray(actions, dtype=np.float32)[ai])
        return out

    def rollout_samples(self, result: Any) -> dict[str, torch.Tensor]:
        obs = getattr(result, "observations", None)
        if not obs:
            raise ValueError("rollout has no recorded observations; LeRobotRolloutBackend records them when the "
                             "policy sets wants_rollout_observations")
        return self.windows(obs, result.actions)

    def _dataset(self):
        if self._ds is None:
            if self.dataset_root is None or self.repo_id is None:
                raise ValueError("episode_samples needs dataset_root and repo_id")
            from lerobot.datasets.factory import resolve_delta_timestamps
            from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata

            meta = LeRobotDatasetMetadata(self.repo_id, root=self.dataset_root)
            self._ds = LeRobotDataset(self.repo_id, root=self.dataset_root,
                                      delta_timestamps=resolve_delta_timestamps(self.config, meta))
        return self._ds

    def episode_samples(self, episode: Any) -> dict[str, torch.Tensor]:
        """Training windows of one dataset episode (EpisodeData or an episode index), via LeRobotDataset."""
        from lerobot.utils.constants import ACTION

        e = int(getattr(episode, "episode_index", episode))
        ds = self._dataset()
        lo, hi = int(ds.meta.episodes["dataset_from_index"][e]), int(ds.meta.episodes["dataset_to_index"][e])
        keys = [*self._obs_keys(), ACTION]
        items = [ds[i] for i in range(lo, hi)]
        if any(int(it["episode_index"]) != e for it in items):
            raise ValueError(f"frame range of episode {e} contains frames of another episode")
        return {k: torch.stack([it[k] for it in items]) for k in keys}

    # -- CUPID square output ----------------------------------------------------------------------------------------
    def _square_sum(self, batch: dict[str, torch.Tensor], ts: torch.Tensor, nz: torch.Tensor) -> torch.Tensor:
        from lerobot.utils.constants import ACTION, OBS_IMAGES

        cfg, model = self.config, self.lerobot_policy.diffusion
        batch = self.preprocessor(dict(batch))
        if cfg.image_features:
            batch[OBS_IMAGES] = torch.stack([batch[k] for k in cfg.image_features], dim=-4)
        gc = model._prepare_global_conditioning(batch)  # (B, global_cond_dim)
        traj = batch[ACTION]  # (B, horizon, action_dim)
        B, K = traj.shape[0], ts.shape[1]
        flat_ts = ts.reshape(-1).to(traj.device)
        noisy = model.noise_scheduler.add_noise(traj.repeat_interleave(K, 0), nz.reshape(B * K, *traj.shape[1:])
                                                .to(traj.device), flat_ts)
        pred = model.unet(noisy, flat_ts, global_cond=gc.repeat_interleave(K, 0))
        return (pred**2).mean(dim=(1, 2)).reshape(B, K).mean(1).sum()

    def draw(self, n: int, gen: torch.Generator, n_timesteps: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Timesteps (n, K) and noise (n, K, horizon, action_dim) for n samples, drawn in one call (chunk-invariant)."""
        cfg = self.config
        n_timesteps = self.n_timesteps if n_timesteps is None else int(n_timesteps)
        ts = torch.randint(0, self.num_train_timesteps, (n, n_timesteps), generator=gen)
        nz = torch.randn((n, n_timesteps, cfg.horizon, cfg.action_feature.shape[0]), generator=gen)
        return ts, nz

    def square_grad_sum(self, samples: dict[str, torch.Tensor], gen: torch.Generator,
                        n_timesteps: int | None = None) -> torch.Tensor:
        """Flat gradient (n_params,) of sum over samples of CUPID's square output, on CPU in float32."""
        names, params = zip(*self._params(), strict=True)
        n = int(next(iter(samples.values())).shape[0])
        ts, nz = self.draw(n, gen, n_timesteps)
        acc = [torch.zeros_like(p) for p in params]
        for i in range(0, n, self.sample_chunk):
            sl = slice(i, i + self.sample_chunk)
            f = self._square_sum({k: v[sl] for k, v in samples.items()}, ts[sl], nz[sl])
            gs = torch.autograd.grad(f, params, allow_unused=True)
            for a, g in zip(acc, gs, strict=True):
                if g is not None:
                    a.add_(g)
        return torch.cat([a.reshape(-1) for a in acc]).detach().float().cpu()


def load_reference(path: str | Path, env_type: str, env_task: str, device: str,
                   dataset_root: str | Path | None = None, repo_id: str | None = None) -> Any:
    """Reference policy for `robocurate prepare --reference-policy`: diffusion checkpoints come wrapped in
    LeRobotDiffusionReference; any other policy type is returned as the plain LeRobot policy."""
    from lerobot.policies.factory import make_pre_post_processors

    from robocurate.curation.rollouts import load_lerobot_policy

    policy = load_lerobot_policy(path, env_type, env_task, device)
    if getattr(policy.config, "type", None) != "diffusion":
        return policy
    pre, _ = make_pre_post_processors(policy_cfg=policy.config, pretrained_path=str(path),
                                      preprocessor_overrides={"device_processor": {"device": device}})
    return LeRobotDiffusionReference(policy, pre, dataset_root, repo_id, device)
