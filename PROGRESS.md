# PROGRESS

**Current status:** B-006 is closed by D-027 (hokkaido scratch `/share/datasets/robocurate`). The morning line that says M0 is BLOCKED on the hokkaido scratch path (B-006) is historical.

## Checker slice: Task A 90-episode CPU part (2026-11-25T02:31Z)

CPU only, on this Mac (`Viveks-Macbook-M5-Pro.local`). GPU-h 0. Thresholds stayed at the installed defaults (lerobot-doctor 0.2.0, kinema 0.1.0, roboaudit 0.3.1, robot-data-audit 0.12.5). The slice was already on disk; it was not rebuilt, and `HF_HUB_OFFLINE=1` blocked any Hub download.

Dataset: `$ROBOCURATE_SCRATCH/datasets/robocurate/task_a_v1_cpu` — 90 episodes, 38,085 frames (40 Hub scripted + 50 human). The labels sidecar sits beside that root and was read only after `prepare` returned: 45 clean, 45 paused. Git `f3601c4` (clean tree). LeRobot 0.6.1.

```
source scripts/env.sh
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 \
  robocurate prepare configs/grids/task_a_v1.yaml \
  --backend local --device cpu \
  --dataset-root $ROBOCURATE_SCRATCH/datasets/robocurate/task_a_v1_cpu \
  --only lerobot_doctor,kinema,roboaudit,rda \
  --selections-dir $ROBOCURATE_SCRATCH/selections/checker-slice-task-a-cpu
```

Budget 0.5 keeps exactly 45/90 episodes for every checker (`budget_count`, `src/robocurate/cleaners/base.py:116-120`). The clean / pause / scripted / human columns are the fraction of that post-hoc group inside those 45. Tool keep / review / exclude are the adapter's rank classes (0 / 1 / 2) over all 90; an episode the tool does not mention is class 0. Tool kept = class 0 / 90.

| checker | wall | keep | review | exclude | tool kept | kept clean | kept pause | kept scripted | kept human |
|---|---|---|---|---|---|---|---|---|---|
| lerobot-doctor | 0.15 s | 70 | 0 | 20 | 70/90 = 0.778 | 31/45 = 0.689 | 14/45 = 0.311 | 16/40 = 0.400 | 29/50 = 0.580 |
| kinema | 0.39 s | 90 | 0 | 0 | 90/90 = 1.000 | 23/45 = 0.511 | 22/45 = 0.489 | 22/40 = 0.550 | 23/50 = 0.460 |
| roboaudit | 83.56 s | 85 | 5 | 0 | 85/90 = 0.944 | 22/45 = 0.489 | 23/45 = 0.511 | 24/40 = 0.600 | 21/50 = 0.420 |
| RDA | 13.65 s | 90 | 0 | 0 | 90/90 = 1.000 | 22/45 = 0.489 | 23/45 = 0.511 | 20/40 = 0.500 | 25/50 = 0.500 |

- **lerobot-doctor, index-order cap.** The tool's own summary is `45/90 episode(s) flagged`, then `...and 25 more flagged episodes` (`lerobot_doctor/checks/per_episode.py:153-160`: at most 20 `Episode {idx}:` lines, lowest indices first). The adapter keeps only those 20 lines (`src/robocurate/cleaners/entrants/checkers.py:73-76`, `:89-95`). Reported indices: 0, 1, 2, 4, 5, 6, 7, 8, 9, 12, 13, 14, 15, 24, 25, 30, 32, 33, 34, 36. The other 25 flagged episodes are scored as unflagged, so the adapter's keep count is 70/90 rather than 45/90. All 20 reported episodes fell outside the 45; the omitted 25 stay in the keep class and can be selected. That is an index-order bias.
- **kinema** returned no per-episode finding, so the 45 are a D-021 tie-break (clean 23, pause 22). During that run the duplicate check printed divide-by-zero, overflow, and invalid-value warnings (`kinema/checks/duplicates.py:235`) and still finished.
- **roboaudit** marked 5 review and 0 exclude. Review ranks below keep, so the 45 are taken from the 85 keep.
- **RDA** marked every episode PASS (class 0 on all 90) and ranked by its score. Clean 22, pause 23.

Selection records: `$ROBOCURATE_SCRATCH/selections/checker-slice-task-a-cpu` (keys `7c47888422ae`, `5f8083033747`, `7071198d40f7`, `7d1c5df14897`). Each record's `gpu_h` is 0.000. Rollouts 0.

| UTC | what changed | commands | outcome |
|---|---|---|---|
| 2026-11-25T02:31Z | checker slice on the existing 90-episode Task A CPU part; kept-fraction table above; no threshold change | `robocurate prepare configs/grids/task_a_v1.yaml --backend local --device cpu --dataset-root $ROBOCURATE_SCRATCH/datasets/robocurate/task_a_v1_cpu --only lerobot_doctor,kinema,roboaudit,rda --selections-dir $ROBOCURATE_SCRATCH/selections/checker-slice-task-a-cpu`; then `pytest -q -m "not gpu and not slow"`; `ruff check .` | four selections, 45 episodes each; pytest 287 passed, 1 xfailed; ruff clean; GPU-h 0 |
| 2026-11-25T02:50Z | `--reference-policy` loads a LeRobot policy (`reference_policy_loader` / `load_lerobot_policy`). The old `lambda p: str(p)` returned a path, so `ReferencePolicy.load()` skipped the missing-loader `PrepareError` and `gradsim_return` died on `policy.eval()`. Regression: `test_cli_reference_policy_loader_returns_a_policy`, `test_checkpoint_dir_uses_pretrained_path_not_the_policy_repr`. Thresholds unchanged. | `pytest -q -m "not gpu and not slow"`; `ruff check .` | pytest 289 passed, 1 xfailed; ruff clean; GPU-h 0 |
| 2026-11-25T02:55Z | `test_ee_stage_is_deterministic_per_seed_and_uses_the_seeded_pose` skips only when `MUJOCO_GL=egl` cannot initialize a display (the Linux runner's `eglQueryString` AttributeError, or dm_control's headless-EGL ImportError). The same assertions still run when that import succeeds, and when `MUJOCO_GL` is anything else (macOS conftest sets `disable`). | `pytest -q -m "not gpu and not slow"`; `ruff check .` | pytest 290 passed, 1 xfailed; ruff clean; GPU-h 0 |

## Morning summary (CPU completion 2)

Overnight 3, 2026-11-19 21:23Z to 08:40Z (about 11.3 wall-clock (the Mac appears to have slept at times; the 10 h budget ended at 07:23Z) h of the 10 h budget). Branch `m1-core`, pushed after
every item. CPU only: no CUDA, no MPS, and rendering on the CPU Apple Software Renderer. No hokkaido, no ssh.
GPU-h 0. Nothing published or deployed; no FROZEN, no tags. m0-calibration untouched (`0218b8c`). **main was NOT fast-forwarded**: item 11 is not fully green, because the full slow-suite rerun did not finish (B-008).

**Items: 10 of 12 done, 1 incomplete, 1 skipped by rule.**
- **Item 11 incomplete:** the full slow-suite rerun did not finish (B-008).
- **Main fast-forward skipped:** it requires item 11 to be fully green.

No item hit "same error after two different fixes".

| item | commits |
|---|---|
| 1 decisions D-033..D-038; generation_seed_range; per-task diffusion eval_batch_size | `5285d0c` |
| 2 `[pusht]` extra locked (one lock); LICENSE Apache-2.0 (canonical); SPDX | `43bc944` |
| 3 scripted policy (ACT port), CPU rendering, 10 perturbed episodes, Task A v1 rebuilt | `a36b267` |
| 4 rollout recorder with camera frames; D-033 rollout script | `50a7c11`, `0a8a549` |
| 5 `prepare --backend local` | `ebbba96` |
| 6 gradsim-return + per-family enablement; findings_cupid.md | `4c6690c` |
| 7 launch kit (D-035, D-033); dry runs | `1ecad70` |
| 8 Task B mixture check | `86173a4` |
| 9 CuraEval comparison | `6aea84a` |
| 10 pre-registration update (not tagged) | `6015e83` |
| 11-12 verification, PROGRESS, this summary | `98f132a` + this commit |

**Tests (final):**
- CI default: **283 passed, 1 xfailed**, 0 skipped. The PushT env test now runs in rcb.
- slow: **not fully verified**. The first full run gave 21 passed, 1 xfailed and 2 failed. Both failures were fixed and pass when rerun individually: the 4 recorder tests and the Task B end-to-end test (4 min). The full rerun stalled inside the Task B end-to-end's DemInf prepare (77 min, against about 5 min in every earlier run). A split rerun was still running at the budget end and was stopped. See B-008.
- integration: **4 passed**.
- gpu: **3 skipped**, none failed.
- ruff: clean.

**Fake end-to-end (FAKE numbers):**
- Task A `task_a_v1`, 84 runs: oracle +0.315 (significant); entrants null; RA-BC vs 8 D-028 permutations runs.
- Task B `pusht_diffusion_v0`, 60 runs incl. gradsim-return: oracle +0.301 (significant).
- reproduce: MATCH 3/3 on a Task A selection cell, the Task A weighting cell and a Task B cell.

**Scripted policy:**
- *Source and license.* Ported from tonyzhaozh/act@742c753c, MIT (Copyright (c) 2023 Tony Z. Zhao), notice in the
  file header.
- *Equivalence.* It is action-identical to ACT's original: max |difference| 0.0 over 4,000 steps.
- *Simulator finding.* ACT's own code succeeds 5/5 under its pinned mujoco 2.3.3 and 0/5 under the benchmark's
  mujoco 3.8.1. So generation is two-stage, as ACT's procedure is:
  - the end-effector stage runs under mujoco 2.3.3 (a scratch env outside the lock);
  - replay and recording run in gym-aloha 0.1.5 / mujoco 3.8.1.
- *Success.* **20/20 = 1.00** on generation seeds 790000-790019. The replay tracks the scripted gripper path with a
  median of at most 3.9 mm and a p95 of at most 1.5 cm.

**10 perturbed episodes:**
- 5 jitter and 5 failed grasps, all 10 failing (bad tier), on generation seeds 700000-700009.
- Recorded with camera frames in LeRobot format. Labels give source, perturbation type and parameters, and success.
- Jitter σ = 0.643 per D-037: it matches the community median HF share among jittery episodes, 0.3856 (22
  episodes, all in kmg0620).
- The Task A v1 CPU part was rebuilt as 40 Hub scripted + 10 perturbed + 50 human. validate-defects against the
  community:
  - interior pause rate 0.50 (community median 0.50);
  - pause p50 0.92 s (community 0.62-1.20 s);
  - 0 exact duplicates;
  - jittered episodes' HF share 0.33-0.38, median 0.352 vs the 0.386 target, because injected pauses lower it on 4
    of the 5;
  - 8 near-duplicate pairs, from scripted trajectories (the community has 0).

**gradsim-return (D-036):** CUPID's return-weighted objective with plain gradient similarity (TracIn), no knobs.
- Toybed AUROC **1.000 on diffusion**: enabled for diffusion and added to the Task B grid.
- Toybed AUROC **0.383 on the ACT-style toybed**: not enabled for ACT.

CUPID stays disabled; the evidence is in docs/findings_cupid.md.

**CuraEval headline:**
- *Shared core controls:* run as the unit of analysis, size-matched random subsets, full-data reference, Holm, 200
  rollouts.
- *Stricter here:* K >= 8 placebo subsets with a balanced test that models subset variance, final checkpoint only,
  frozen disjoint seed blocks, a written pre-registration.
- *CuraEval covers what we do not:* real mixed-skill operators, robomimic tasks, BC-RNN, and analyses of what scores
  measure (docs/related_work.md).

**Dependencies and lock:**
- One `requirements.lock` now includes the `[pusht]` extra: gym-pusht 0.1.8, pymunk 6.11.1, diffusers 0.39.0, and
  opencv-python 4.13.0.92, pinned to the locked headless version (the venv had 4.14.0.94).
- 11 additions and 0 changed pins; `pip check` clean; LICENSE canonical (sha256 cfc7749b…).
- Generation-only scratch env (outside the lock): `$ROBOCURATE_SCRATCH/venvs/mj233`, with python 3.11, mujoco 2.3.3,
  dm_control 1.0.9 and gym-aloha 0.1.5.

**Decisions needed from Vivek:**
1. Review and tag `prereg-v1`.
2. Accept the two-stage scripted generation. Its end-effector stage depends on ACT's old simulator (mujoco 2.3.3,
   outside the lock). The alternative is waiting for a fix that makes the mocap stage work under mujoco 3.x.
3. Jitter σ 0.643 makes every jittered episode fail. Keep it (D-037 as written), or decide whether replay-perturbed
   episodes should be excluded from post-hoc pauses (pauses lower their HF share to 0.35)?
4. Real-task adapters are still needed before demo_score (both tasks) and gradsim-return (Task B) can run in the
   GPU phase. They must expose a LeRobot ACT/Diffusion checkpoint through the entrants' interface: `loss`/`act`; for
   diffusion, `denoiser`/`make_samples`.
5. GPU-host rendering for any re-generation: egl uses the GPU; osmesa is CPU on Linux.
6. Approve the Task B mixture (proposal, unchanged in substance).

**First GPU step** (docs/runbook_gpu.md section 6), on hokkaido:
1. `mkdir -p /share/datasets/robocurate && df -h /share/datasets/robocurate`.
2. Set ROBOCURATE_SCRATCH in `scripts/env.sh` and enable the GPU there, once allowed.
3. `tmux new -s rcb-m0`.
4. `source scripts/env.sh && scripts/m0_pipeline.sh --task a`.


## CPU completion 2 log (overnight 3, branch m1-core, CPU only, no MPS, no hokkaido; GPU-h 0)

Start 2026-11-19T21:23Z (`caffeinate -dims -t 43200`). huggingface.co unreachable at start (HTTP 000; B-007 again);
retried later, items that need the Hub continue when it is back.

| UTC | item | what changed | tests | outcome |
|---|---|---|---|---|
| 2026-11-19T21:25Z | 1 decisions | D-033..D-038 appended verbatim; protocol.yaml generation_seed_range [700000, 799999] (D-034) and eval_batch_size {pusht_diffusion: TBD} (D-035); ProtocolConfig fields + disjointness check + task_eval_batch_size(); data-generation rollouts (mixture.policy_rollout_seeds) moved from curation seeds to generation seeds | default 260 passed + 1 skipped + 1 xfailed (2 seed tests updated, 2 new protocol tests); ruff clean | done |
| 2026-11-19T21:29Z | 2 deps + license | [pusht] extra pinned: gym-pusht 0.1.8, pymunk 6.11.1, diffusers 0.39.0 (the D-030 venv versions) + opencv-python 4.13.0.92 (gym-pusht needs opencv-python; pinned to the locked opencv-python-headless version because both ship cv2 and lerobot needs <4.14; the venv had 4.14.0.94). Installed into rcb: freeze diff = 11 additions, 0 changes; cv2 still 4.13.0; pip check clean. ONE lock: requirements.lock regenerated (pip freeze --exclude-editable). PushT env test now a hard import (runs, passes). LICENSE = apache.org text, sha256 cfc7749b...3d30, identical on www.apache.org, apache.org and 5 copies shipped by other packages; pyproject license = "Apache-2.0" (SPDX) + license-files, build-system setuptools>=77; README License section | default 263 passed + 1 xfailed (0 skipped); build: no deprecation, License-Expression Apache-2.0, twine PASSED x2; ruff clean | done |
| 2026-11-20T03:24Z | 2 deps + license | [pusht] extra locked (one lock), env test runs; LICENSE canonical; SPDX | default green; build + twine PASSED | done |
| 2026-11-20T03:24Z | 3 scripted policy | ACT port (MIT, identical actions); two-stage generation (stage 1 mujoco 2.3.3); CPU Apple Software Renderer; 20/20 validation; 10 perturbed episodes; Task A v1 CPU part rebuilt (100) + validate-defects | test_scripted_aloha 5 + 1 slow; test_mixture_v1 11 | done |
| 2026-11-20T03:24Z | 4 rollout recorder | LeRobot eval rollout with camera frames on generation seeds; gpu_phase_rollouts on D-033 checkpoints; fake-checkpoint dry run | test_rollout_recorder 1 + 3 slow | done |
| 2026-11-20T03:24Z | 5 prepare local | local_context_factory + CLI; CPU entrants on real data; GPU entrants mocked on CPU | test_prepare_local 6 | done |
| 2026-11-20T03:24Z | 6 gradsim-return | entrant (no knobs) + per-family enablement; AUROC diffusion 1.000 (enabled), MLP 0.383 (not); findings_cupid.md; TracIn bib | test_entrants gradsim 2 + 1 slow; family test | done |
| 2026-11-20T03:24Z | 7 launch kit | D-035 stage c/d, D-033 keep, runbook; dry runs both tasks PASS | test_launch 15 | done |
| 2026-11-20T03:24Z | 8 Task B mixture | checked vs D-031/D-037: no deviation (comments + explicit seed offset) | test_mixture_v1 | done |
| 2026-11-20T03:24Z | 9 CuraEval | docs/related_work.md + README summary | n/a | done |
| 2026-11-20T03:24Z | 10 prereg | updated for D-033..D-038, not tagged, deviations log empty | n/a | done |
| 2026-11-20T10:14Z | 11-12 verification + summary | default 283 passed + 1 xfailed; integration 4; gpu 3 skipped; ruff clean; fake e2e both tasks + reproduce MATCH; slow: first run 2 failures fixed (rerun individually green), full rerun stalled (B-008); budget exceeded at 07:23Z | see Final verification (overnight 3) | main NOT fast-forwarded (item 11 not fully green); morning summary on top |
<!-- cpu2-log -->

## Final verification (overnight 3, item 11)

| suite | result |
|---|---|
| CI default (`not gpu and not slow and not integration`) | **283 passed, 1 xfailed**: CUPID on the MLP toybed, strict; 0 skipped, so the PushT env test now runs |
| slow | **not fully verified**. The first full run gave 21 passed, 1 xfailed and 2 failed. Both failures were fixed and pass when rerun individually: the 4 recorder tests and the Task B end-to-end test (4 min). The full rerun stalled inside the Task B end-to-end's DemInf prepare (77 min, against about 5 min in every earlier run). A split rerun was still running at the budget end and was stopped. See B-008. |
| integration | **4 passed** (Hub reachable) |
| gpu | **3 skipped** (no CUDA), none failed |
| ruff | clean |

The first full slow run had 21 passed, 1 xfailed and 2 failed. Both failures were fixed, with regression coverage,
in commit "sim: recorder logs executed actions per episode":
- the rollout recorder lost its executed-action log when the vector env autoreset a sub-env at episode end;
- the Task B end-to-end test hard-coded 19 cells, but the grid now has 20 (gradsim-return).

Fake end-to-end on the launch grids (FAKE numbers): Task A `task_a_v1` (84 runs incl. RA-BC vs 8 D-028
permutations) and Task B `pusht_diffusion_v0` (60 runs incl. gradsim-return).

```text
===== Task a: configs/grids/task_a_v1.yaml
rabc v1 [weighting] budget 1.0: progress + 8 D-028 placebo progress parquets; cached in 0.03s, GPU-h 0.000, rollouts 0
length_heuristic v1 [selection] budget 0.5: 25 episodes; cached in 0.00s, GPU-h 0.000, rollouts 0
lerobot_doctor v1 [selection] budget 0.5: 25 episodes; cached in 0.08s, GPU-h 0.000, rollouts 0
kinema v1 [selection] budget 0.5: 25 episodes; cached in 0.19s, GPU-h 0.000, rollouts 0
roboaudit v1 [selection] budget 0.5: 25 episodes; cached in 0.45s, GPU-h 0.000, rollouts 0
rda v1 [selection] budget 0.5: 25 episodes; cached in 0.29s, GPU-h 0.000, rollouts 0
robometer_filter v1 [selection] budget 0.5: 25 episodes; cached in 0.00s, GPU-h 0.000, rollouts 0
rcb_score v1 [selection] budget 0.5: 25 episodes; cached in 0.01s, GPU-h 0.000, rollouts 0
demo_score v1 [selection] budget 0.5: 25 episodes; cached in 4.01s, GPU-h 0.000, rollouts 100
deminf v1 [selection] budget 0.5: 25 episodes; cached in 266.69s, GPU-h 0.000, rollouts 0
84 runs -> $SCRATCHPAD/e2e3/res_a
done=84 skipped_existing=0 skipped_locked=0 reclaimed_stale_locks=0
*** FAKE RESULTS (synthetic backend) ***
task aloha_transfer_cube budget 0.5 (selection):
  cleaner:lerobot_doctor vs placebo [D-026]: diff=+0.018 SE=0.026 df=7 p_holm=1 not significant   (Welch secondary p_holm=1)
  cleaner:kinema vs placebo [D-026]: diff=-0.009 SE=0.026 df=7 p_holm=1 not significant   (Welch secondary p_holm=1)
  cleaner:rcb_score vs placebo [D-026]: diff=+0.003 SE=0.026 df=7 p_holm=1 not significant   (Welch secondary p_holm=1)
  cleaner:deminf vs placebo [D-026]: diff=+0.013 SE=0.026 df=7 p_holm=1 not significant   (Welch secondary p_holm=1)
  cleaner:demo_score vs placebo [D-026]: diff=+0.001 SE=0.026 df=7 p_holm=1 not significant   (Welch secondary p_holm=1)
  cleaner:rda vs placebo [D-026]: diff=-0.002 SE=0.026 df=7 p_holm=1 not significant   (Welch secondary p_holm=1)
  cleaner:roboaudit vs placebo [D-026]: diff=-0.057 SE=0.026 df=7 p_holm=0.564 not significant   (Welch secondary p_holm=0.0898)
  cleaner:length_heuristic vs placebo [D-026]: diff=-0.000 SE=0.026 df=7 p_holm=1 not significant   (Welch secondary p_holm=1)
  cleaner:robometer_filter vs placebo [D-026]: diff=-0.005 SE=0.026 df=7 p_holm=1 not significant   (Welch secondary p_holm=1)
  [ref] oracle vs placebo: diff=+0.315 p=5.56e-06 SIGNIFICANT
  [ref] full vs placebo: diff=-0.027 p=0.546 not significant
  s_sub=0.000 (truncated) s_seed=0.069 K=8 n_p=3 n_c=3  MDE (80% power): 0.129
task aloha_transfer_cube full data (weighting):
  weighting:rabc vs placebo [D-026]: diff=+0.005 SE=0.035 df=7 p_holm=0.895 not significant   (Welch secondary p_holm=0.917)
  [ref] full vs placebo: diff=-0.027 p=0.479 not significant
  s_sub=0.000 (truncated) s_seed=0.059 K=8 n_p=3 n_c=3  MDE (80% power): 0.115
===== Task b: configs/grids/pusht_diffusion_v0.yaml
length_heuristic v1 [selection] budget 0.5: 25 episodes; computed in 0.00s, GPU-h 0.000, rollouts 0
lerobot_doctor v1 [selection] budget 0.5: 25 episodes; computed in 0.06s, GPU-h 0.000, rollouts 0
kinema v1 [selection] budget 0.5: 25 episodes; computed in 0.17s, GPU-h 0.000, rollouts 0
roboaudit v1 [selection] budget 0.5: 25 episodes; computed in 0.48s, GPU-h 0.000, rollouts 0
rda v1 [selection] budget 0.5: 25 episodes; computed in 0.29s, GPU-h 0.000, rollouts 0
robometer_filter v1 [selection] budget 0.5: 25 episodes; computed in 0.00s, GPU-h 0.000, rollouts 0
rcb_score v1 [selection] budget 0.5: 25 episodes; computed in 0.00s, GPU-h 0.000, rollouts 0
demo_score v1 [selection] budget 0.5: 25 episodes; computed in 4.03s, GPU-h 0.000, rollouts 100
deminf v1 [selection] budget 0.5: 25 episodes; computed in 295.97s, GPU-h 0.000, rollouts 0
gradsim_return v1 [selection] budget 0.5: 25 episodes; computed in 0.29s, GPU-h 0.000, rollouts 100
60 runs -> $SCRATCHPAD/e2e3/res_b
done=60 skipped_existing=0 skipped_locked=0 reclaimed_stale_locks=0
*** FAKE RESULTS (synthetic backend) ***
task pusht_diffusion budget 0.5 (selection):
  cleaner:roboaudit vs placebo [D-026]: diff=-0.012 SE=0.046 df=7 p_holm=1 not significant   (Welch secondary p_holm=1)
  cleaner:rcb_score vs placebo [D-026]: diff=-0.052 SE=0.046 df=7 p_holm=1 not significant   (Welch secondary p_holm=1)
  cleaner:gradsim_return vs placebo [D-026]: diff=-0.008 SE=0.046 df=7 p_holm=1 not significant   (Welch secondary p_holm=1)
  cleaner:length_heuristic vs placebo [D-026]: diff=+0.011 SE=0.046 df=7 p_holm=1 not significant   (Welch secondary p_holm=1)
  cleaner:kinema vs placebo [D-026]: diff=-0.044 SE=0.046 df=7 p_holm=1 not significant   (Welch secondary p_holm=1)
  cleaner:rda vs placebo [D-026]: diff=-0.052 SE=0.046 df=7 p_holm=1 not significant   (Welch secondary p_holm=0.0522)
  cleaner:deminf vs placebo [D-026]: diff=-0.031 SE=0.046 df=7 p_holm=1 not significant   (Welch secondary p_holm=1)
  cleaner:demo_score vs placebo [D-026]: diff=+0.014 SE=0.046 df=7 p_holm=1 not significant   (Welch secondary p_holm=1)
  cleaner:robometer_filter vs placebo [D-026]: diff=-0.029 SE=0.046 df=7 p_holm=1 not significant   (Welch secondary p_holm=1)
  cleaner:lerobot_doctor vs placebo [D-026]: diff=-0.041 SE=0.046 df=7 p_holm=1 not significant   (Welch secondary p_holm=1)
  [ref] oracle vs placebo: diff=+0.301 p=0.000325 SIGNIFICANT
  [ref] full vs placebo: diff=-0.031 p=0.511 not significant
  s_sub=0.012 s_seed=0.072 K=8 n_p=3 n_c=3  MDE (80% power): 0.235
```

reproduce (one Task A selection cell, the Task A weighting cell, one Task B cell):

```text
cell 186cc0bd36cb: task aloha_transfer_cube budget 0.5 condition {'kind': 'cleaner', 'name': 'length_heuristic', 'version': '1'} (3 runs, kind fake)
re-executed: MATCH 3/3
cell a03b0f077b04: task aloha_transfer_cube budget 1.0 condition {'kind': 'weighting', 'name': 'rabc', 'version': '1'} (3 runs, kind fake)
re-executed: MATCH 3/3
cell 6a064fb26beb: task pusht_diffusion budget 0.5 condition {'kind': 'cleaner', 'name': 'gradsim_return', 'version': '1'} (3 runs, kind fake)
re-executed: MATCH 3/3
```

## CPU completion 2 details (overnight 3)

**Item 2: dependencies, lock, license**
- `[pusht]` extra: gym-pusht 0.1.8, pymunk 6.11.1 and diffusers 0.39.0 (the versions from the D-030 venv), plus
  opencv-python 4.13.0.92.
  - opencv-python is pinned to the same version as the locked opencv-python-headless. gym-pusht requires
    opencv-python, both distributions ship `cv2`, and lerobot requires `<4.14`. The venv had 4.14.0.94; installing
    that would have replaced the locked cv2.
- Installed into rcb: the freeze diff is 11 additions and 0 changes, cv2 stays 4.13.0, and `pip check` is clean.
- **One lock:** `requirements.lock` regenerated with `pip freeze --exclude-editable`. The PushT env test is now a
  hard import, and it runs and passes in rcb.
- LICENSE is the apache.org text: sha256 cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30,
  identical on www.apache.org, apache.org, and five copies shipped by absl-py, datasets, dm-tree, labmaze and
  lazy-importer.
- pyproject: `license = "Apache-2.0"` plus `license-files`; build-system setuptools>=77 (PEP 639). The build has no
  deprecation warning and shows License-Expression Apache-2.0; `twine check` PASSED.

**Item 3: scripted transfer-cube policy and the 10 perturbed episodes**
- *Source.* tonyzhaozh/act@742c753c0d4a5d87076c8f69e5628c79a8cc5488, MIT (Copyright (c) 2023 Tony Z. Zhao).
  Ported with the MIT notice to `src/robocurate/sim/scripted_aloha.py`:
  - `scripted_policy.py:12-104`: the policy;
  - `record_sim_episodes.py:46-155`: the procedure.

  Quaternions follow pyquaternion@99025c17 (`quaternion.py:238-258, 389-391, 580-587`), with no new dependency.
  **The port is identical to ACT's original:** max |difference in action| = 0.0 over 10 episodes × 400 steps, run
  side by side under mujoco 2.3.3.
- *Mapping to gym-aloha 0.1.5.*
  - The end-effector env refuses to construct in gym-aloha (`env.py:120-124` raises NotImplementedError), so it is
    built the way that code would build it.
  - gym-aloha samples the cube pose unseeded (`sim_end_effector.py:148`). The port uses `sample_box_pose(seed)`,
    the same pose `AlohaEnv.reset(seed)` uses (`env.py:159-160`).
  - The replay runs in `AlohaEnv("transfer_cube", obs_type="pixels_agent_pos")`.
- *Simulator finding.* ACT's own unmodified code succeeds 5/5 under its pinned mujoco 2.3.3 / dm_control 1.0.9
  (act conda_env.yaml) and **0/5 under mujoco 3.8.1** (the benchmark's version). The models are identical; only
  trailing newlines differ.
  - The weld semantics are documented the same in both versions: relpose from qpos0 (XMLreference 2.3.3:4418-4424,
    3.8.1:4689-4697). A raw hold test drifts the same in both.
  - The cause is a 3.x dynamics change in the end-effector (mocap) stage. No documented switch exists for it, and
    I tuned no simulator flags.
- *Procedure therefore.*
  - **Stage 1** (end-effector rollout): ACT's simulator, in a scratch env (`$ROBOCURATE_SCRATCH/venvs/mj233`:
    python 3.11, mujoco 2.3.3, dm_control 1.0.9, gym-aloha 0.1.5 --no-deps; not part of the lock).
  - **Stage 2** (joint replay, recording, success): the benchmark env, gym-aloha 0.1.5 / mujoco 3.8.1.
  - Stage 2 renders on the CPU **Apple Software Renderer** through CGL (`src/robocurate/sim/cpu_render.py`):
    kCGLPFARendererID 70 with kCGLRendererGenericFloatID 0x00020400 (SDK CGLTypes.h:69, CGLRenderers.h:15), and the
    renderer string is checked. This is needed because dm_control counts glfw/egl as GPU (`_render/__init__.py:109`)
    and MuJoCo refuses osmesa on macOS (`gl_context.py:25-34`). An OSMesa attempt (conda-forge mesalib 24.3.4 in
    scratch) was dropped and its prefix deleted.
- *Validation* (generation seeds 790000-790019): stage 1 succeeded 30/30. **Stage 2 success
  1.00 (20/20).**
  - Replay vs scripted gripper path: median at most 3.9
    mm and p95 at most 1.47 cm.
  - Tolerances from ACT: p95 within the cube half-size 0.02 m (model geom size), median within ACT's end-effector
    noise scale 0.01 m (scripted_policy.py:56).
  - The worst single step is 4.7 cm, in the first two steps
    (start-up transient).
- *D-037 jitter.* The community HF-power-share median among jittery episodes is **0.3856**: 22 episodes, all in
  kmg0620 (recomputed per episode; it reproduces the stats-file p95 of 0.4058). **sigma = 0.643** (whole episode,
  all 14 actions) puts the median share of the 50 Hub scripted episodes at 0.3856. Failed grasp: right gripper
  (dim 13) forced to 1.0 from frame 135.
- *10 perturbed episodes* (generation seeds 700000-700009; `configs/mixtures/task_a_v1_scripted_replay.yaml`): 5
  jitter and 5 gripper_drop, **all 10 fail**, as expected for the bad tier.
  - LeRobot dataset with top-camera video, `$ROBOCURATE_SCRATCH/generation/task_a_v1/scripted_replay`.
  - Labels: source scripted; defects; `perturbation_params` (a new optional label field, JSON); success.
- *Task A v1 CPU part rebuilt:* 40 Hub scripted + 10 perturbed + 50 human = 100 episodes, 337 s.
  - New `sources[].root` and `labels: sidecar` carry the source labels. Explicit `seed_offset: 10` keeps the policy
    rollouts off the replay seeds.
  - validate-defects:
    - matches the community: interior pause rate 0.50 (community median 0.50), interior pause p50 0.92 s
      (community medians 0.62-1.20 s), exact duplicates 0;
    - episodes with share > 0.10: 0.05 (the 5 jittered; the community has 0 in 4 datasets and 0.147 in kmg0620);
    - jittered episodes' HF share 0.33-0.38, median 0.352 vs the 0.386 target: 4 of the 5 also received an
      injected pause, whose held frames lower the share; the jitter-only episode reaches 0.381;
    - near-duplicate pairs: 8 (scripted trajectories are near-identical by design; the community has 0).

**Item 4: rollout recorder.**
- `src/robocurate/sim/rollout_recorder.py` loads a checkpoint as lerobot-eval does
  (scripts/lerobot_eval.py:740-781) and runs LeRobot's `rollout(..., return_observations=True)` (:167-182,
  :391-405) on generation seeds only (D-034 guard).
- It records camera frames, state and executed actions, optionally with replay perturbations wrapped around each
  sub-env, and writes the labels (policy, checkpoint step, success, perturbation parameters).
- Tested with a tiny random ACT saved like lerobot-train saves one (common/train_utils.py:156-166): 2 episodes,
  the dataset loads, labels are correct, and the perturbation is executed.
- `launch/rollouts.py` and `scripts/gpu_phase_rollouts.sh` use the D-033 checkpoints (`checkpoints/<round(f·S)>`)
  with generation seeds from each source's offset. The `--fake-checkpoints` dry run is a slow test: 4 checkpoints,
  seeds from 700010.

**Item 5: `prepare --backend local`.**
- `LocalResources` + `local_context_factory` inject the dataset root, the progress model, the rollout backend and
  the reference policy. The CLI loads the real mixture view (`hub.load_view`).
- GPU entrants run on the given device; `cpu` is allowed with tiny or mocked models, and a cuda request without
  CUDA is refused.
- Tests:
  - length and kinema on a real LeRobot dataset;
  - robometer_filter, rcb_score and rabc with a mocked progress model on CPU;
  - gradsim_return and demo_score with toybed policies (100 curation-seed rollouts);
  - missing resources refused;
  - the CLI end to end.
- **CPU entrants on the real Task A v1 CPU part** (100 episodes, budget 0.5; `robocurate prepare --backend local`
  with `--dataset-root`). Only runtime and selection size were recorded. The selection files were not opened, and
  no quality metric was computed.

  | entrant | selected | runtime |
  |---|---|---|
  | length_heuristic | 50 | 0.00 s |
  | lerobot_doctor | 50 | 0.15 s |
  | kinema | 50 | 0.35 s |
  | roboaudit | 50 | 123 s |
  | rda | 50 | 542 s |
  | deminf | 50 | 788 s |

  All six run end to end on real data.

**Item 6: gradsim-return (D-036).**
- `src/robocurate/cleaners/entrants/gradsim_return.py`:
  - CUPID's return-weighted rollout objective with CUPID's model-output gradients (diffusion: square output, 64
    timesteps; unimodal: BC loss);
  - an exact dot product, with no Hessian, no Gram matrix, no projection and no parameters of its own;
  - credits CUPID and TracIn; TracIn bib entry verified (arXiv 2002.08484v3, NeurIPS 2020).
- Toybed AUROC with the pre-declared setups:

  | toybed | AUROC | rollouts | enabled |
  |---|---|---|---|
  | diffusion | **1.000** | 8/100 succeed | **yes** |
  | MLP/ACT-style | **0.383** | 42/100 succeed | **no** |

- `enabled_policy_families = ("diffusion",)`. Per-family enablement lives in the registry and planner (ACT grids
  refuse it; test). It is added to the Task B grid.
- `docs/findings_cupid.md` written and linked from the README. CUPID stays disabled.

**Item 7: launch kit.**
- Stage c for diffusion runs after stage d and checks determinism at the protocol batch (D-035); ACT keeps batch
  invariance (tests/test_gpu.py).
- Stage d for diffusion writes `eval_batch_size.<task>` into protocol.yaml. In the dry run it writes to a copy;
  repeat writes are refused.
- Stage e keeps the D-033 checkpoints. The local backend uses the protocol batch for diffusion evals.
- Dry run (fake backend, temp scratch):

```text
===== task a
[a] GPU free after 0.33 h
[b2] I/O-bound (util 35% < 50%, data 45% > 30%); retry with num_workers=8
[b2] smoke: {'step_s': 0.12, 'data_frac': 0.08, 'gpu_util': 82.0, 'peak_mem_gb': 9.5, 'eval_s': 40.0, 'num_workers': 8, 'checkpoint': 'fake://smoke'}
[c] GPU tests (determinism / batch invariance): PASS: fake: GPU tests not run (no GPU in the dry run)
[d] eval timings (50 eps): {5: (300.0, 3.0), 10: (170.0, 5.0), 25: (95.0, 9.0), 50: (80.0, 14.0)}; eval batch 25; steps {'default': 100000, 'cap': 64708, 'S': 64700, 'capped': True, 'frac': 0.647, 'per_run_h': 2.499722222222222}; 
[e] 11 runs to do (0 already done)
[e] packing enabled: solo full-data run used 38% GPU, 6.0 GB
[e] done=11 skipped=0 GPU-h=0.00 stop=None
[f] analysis written to $TMP/state_a/m0_summary.md
finished
===== task b
[a] GPU free after 0.33 h
[b2] I/O-bound (util 35% < 50%, data 45% > 30%); retry with num_workers=8
[b2] smoke: {'step_s': 0.12, 'data_frac': 0.08, 'gpu_util': 82.0, 'peak_mem_gb': 9.5, 'eval_s': 40.0, 'num_workers': 8, 'checkpoint': 'fake://smoke'}
[d] eval timings (50 eps): {5: (300.0, 3.0), 10: (170.0, 5.0), 25: (95.0, 9.0), 50: (80.0, 14.0)}; eval batch 25; steps {'default': 100000, 'cap': 64708, 'S': 64700, 'capped': True, 'frac': 0.647, 'per_run_h': 2.499722222222222}; 
[d] D-035: wrote eval_batch_size.pusht_diffusion = 25 -> $TMP/state_b/protocol.yaml (the only protocol write bef
[c] GPU tests (determinism at the protocol eval batch (D-035)): PASS: fake: GPU tests not run (no GPU in the dry run)
[e] 11 runs to do (0 already done)
[e] packing enabled: solo full-data run used 38% GPU, 6.0 GB
[e] done=11 skipped=0 GPU-h=0.00 stop=None
[f] analysis written to $TMP/state_b/m0_summary.md
finished
```

**Item 8: Task B mixture.**
- Final composition: all 206 human demos plus 100 policy rollouts from the D-033 checkpoints (25 each at
  10/30/60/100%; generation seeds 700000-700099, `seed_offset: 0`).
- Pauses at rate 0.50, 6-12 frames; duplicates at rate 0; no wrong-task strings.
- No replay perturbations: D-031's apply to scripted episodes, and PushT has none. D-037 would apply to policy
  rollouts if they were added.
- Only comments and the explicit offset changed; there was no deviation.

**Item 9: CuraEval.** `docs/related_work.md` holds the comparison table (sections of arXiv 2610.38221v1, all
paraphrased, no quotes) and the stricter / equal / theirs-covers summary. The README has a three-sentence summary.

**Item 10: pre-registration (not tagged).** Updated for:
- generation seeds;
- the D-035 eval-batch rule;
- the D-037 jitter and composition rows;
- rollout sources (D-033/D-034);
- gradsim-return in, enabled for diffusion only;
- CUPID disabled, with the finding;
- the license.

The deviations log stays empty.


## Morning summary (non-GPU completion)

Overnight 2, 2026-11-19 16:32Z to 19:25Z (about 2.9 h of the 10 h budget). Branch `m1-core`, pushed after
every item. CPU only: `CUDA_VISIBLE_DEVICES=""`, MPS fallback off, `--policy.device=cpu`. No hokkaido, no ssh.
GPU-h 0. Nothing launched, published or deployed; no FROZEN, no tags. m0-calibration was not touched (`0218b8c`).
**main was fast-forwarded to `8502d86`** after item 11 went fully green (`ee06c92..8502d86`, pushed). This summary
commit lands on m1-core only.

**Items: 13 of 13 done, 0 blocked, 0 skipped.**

B-007 (huggingface.co failing TLS from this network, 18:35–19:18Z) delayed the integration suite and the
Task A CPU-part build. Both completed once the Hub came back. TLS was never bypassed.

| item | commits |
|---|---|
| 1 decisions D-027..D-032, protocol seeds 2000–2011 / 3000–3011 | `49149cf` |
| 2 D-028 progress-curve placebo through LeRobot RA-BC; B-005 closed | `3d5364d` |
| 3 CUPID diffusion toybed: FAIL, stays disabled | `7338ce3` |
| bug fix: calibration evals used EVAL seeds (D-017 / rule 10 violation, never executed) | `268bfc3` |
| 4 Task B (D-030) + 5 Task A mixture v1 (D-031) + M0 K-subset design | `0a70343`, `fdafefc` |
| 6 launch kit + dry run | `e824970` |
| 7 pre-registration draft + outcome labels in the report | `cbcc970` |
| 8 verified references | `40135a6` |
| 9 external submission path | `06e8aa1` |
| 10 packaging + Space prep | `20ebbd6` |
| 11 final verification; Task A v1 CPU part built; B-007 resolved | `8502d86` |
| 12 main fast-forward | main `ee06c92..8502d86` |
| 13 this summary | (this commit) |

**Tests (Mac, CPU, final):**
- CI default (`not gpu and not slow and not integration`): **260 passed, 1 skipped, 1 xfailed**. The skip is the
  PushT env test, because gym-pusht is not in the lock; it passes in the scratch venv. The xfail is CUPID on the
  MLP toybed.
- slow: **18 passed, 1 xfailed**: CUPID diffusion, strict; 23 min. Includes the Task B fake end-to-end, the
  diffusion premise, the template/CI submit end-to-ends and the D-026 null calibration.
- gpu: **2 skipped** (no CUDA; they run only in launch-kit stage c).
- integration: **4 passed**: run at 19:18Z, once the Hub was reachable again.
- ruff: clean.

**Fake end-to-end (FAKE numbers):**
- **Task A** (`task_a_v1`: 84 runs, every entrant, RA-BC vs 8 D-028 permutations):
  - oracle +0.305 (p = 2e-5), significant;
  - all entrants null, labelled inconclusive (MDE 0.15);
  - RA-BC −0.046 (p_holm 0.34);
  - reproduce MATCH 3/3 for length_heuristic and for the weighting cell.
- **Task B** (`pusht_diffusion_v0`: 57 runs):
  - oracle +0.285 (p = 3e-4);
  - entrants null;
  - reproduce MATCH 3/3 (deminf).

**Task B decision: PushT + Diffusion Policy.** All three D-030 checks pass on CPU.
- `lerobot/pusht` @7628202a loads as v3.0 without conversion (206 episodes, 25,650 frames, fps 10).
- LeRobot's env factory resets and renders PushT on CPU (pixels 96x96, render 384x384).
- A 2-step CPU diffusion checkpoint, built by our train builder, runs through `lerobot-eval` (our eval builder,
  calibration seed block).
- How the checks ran: lerobot's `pusht` extra and diffusers are not installed or locked. To keep the rcb env and
  `requirements.lock` unchanged, they were installed into a scratch venv layered on rcb.
- No weighting track for Task B: RA-BC needs `chunk_size`, which Diffusion Policy lacks.

**Task A mixture v1 (D-031):** `configs/mixtures/task_a_v1.yaml`. Its rates are taken from the measured data:
pauses at rate 0.50 lasting 0.62–1.20 s, duplicates at rate 0, no wrong-task strings.
- **Built on CPU:** the 90-episode part (40 scripted + 50 human) is materialized as a LeRobot dataset with
  video (140 MB, 301 s) and its labels sidecar. `validate-defects` on it: interior pause rate 0.50 and median
  0.94 s, both at the community medians; jitter 0; 0 exact duplicates. Two differences from community data: no
  boundary idle, and 2 scripted near-duplicate pairs.
- **Deferred to the GPU phase:**
  - 10 replay-mode scripted episodes. No scripted transfer-cube policy exists in gym-aloha 0.1.5 or lerobot
    0.6.1, so the generation path was implemented and toybed-tested instead. Measured intensities: jitter σ
    0.173–0.726 rad, matching community HF share 0.10–0.41; failed grasp from frame 135.
  - 100 policy rollouts.

**CUPID (D-029): fails in its native setting; stays disabled everywhere.**
- **Premise holds:** a diffusion toybed with 300 demos (60 of them a wrong-direction mode) succeeds 0.07 with all
  data vs 1.00 without the wrong mode.
- **Fails the bar:** the official settings (square output, 64 timesteps, d = 4000, λ = 0, m = 100, net/sum_of_sum;
  agiachris/cupid@2941eba) give AUROC 0.52 (0.51–0.52 over 3 seeds; TRAK's exact float32 inverse gives
  0.48–0.50) against the 0.8 bar.
- **Diagnostic only:** the Gram matrix is numerically singular. Damping recovers the signal (λ = 100: 0.82; H ≈ I:
  1.00). The README states the ACT finding as a limitation of influence methods on unimodal policies.

**Launch kit dry run: PASS** (output in "Launch kit" below). Both tasks complete stages a–f with the fake
backend and a temp scratch:
- the GPU wait;
- the I/O check (doubles num_workers 4 → 8);
- autoconf (eval batch 25 because batch 50 exceeds 12 GB; S capped at 64,700);
- 11 runs with packing;
- the power table and proposal.

Resume works, the real-run guard refuses a non-D-027 scratch, and commits are printed, not executed. Rollouts
(fake) give the two deferred sources disjoint curation seeds.

**PyPI:** `robocurate-bench` and `robocurate` both return 404, so both are free. Build + `twine check` PASSED for
0.0.1; the wheel holds only `robocurate`, and the sdist is pruned to src.

**Unverified references:** QoQ official code (none found). Everything else was verified, and CuraEval exists
(arXiv 2610.38221, CoRL 2026 workshop).

**Decisions needed from Vivek:**
1. Review and tag `prereg-v1` (docs/preregistration.md; D-032).
2. Task B extras on hokkaido: pin lerobot[pusht] (gym-pusht 0.1.8, pymunk 6.11.1) and diffusers 0.39.0 in the
   lock.
3. D-027 vs D-031: the kit keeps the 10/30/60% checkpoints of the M0 full-data seed-1000 run as rollout sources.
   D-027 says only final checkpoints are kept. Approve the exception?
4. The rollout source is the M0 checkpoints, trained on human-only data. Is that the intended "full-data ACT"?
5. Task B eval batch invariance: diffusion inference is stochastic, so stage c may fail for Task B. If it does,
   fix one eval batch size per task?
6. CUPID: keep disabled (the default), or define a damped variant as a separate, pre-registered entrant? That
   would be a deviation from the published defaults.
7. Approve the Task B mixture proposal (all 206 human + 100 rollouts) and the jitter calibration statistic (HF
   share; σ up to 0.73 rad is strong).
8. Confirm that Task A's M0 config gained the K = 4 × 2-seed block. It had only full × 3; the prompt's M0 design
   includes K = 4 × 2.
9. Packaging: add a LICENSE file and switch to an SPDX license string (setuptools deprecation, 2027-02).
10. GPU-phase pieces not yet built:
    - `prepare --backend local`;
    - a LeRobot rollout adapter that records camera frames;
    - a scripted transfer-cube policy.
11. Bug found and fixed: calibration evals would have used EVAL seeds (`runs/backends/local.py`). It never ran
    (M0 never launched) and now has a regression test. Please confirm no other copy of the kit predates
    `268bfc3`.

**Exact GPU-phase starting point** (docs/runbook_gpu.md section 6), on hokkaido:
1. `mkdir -p /share/datasets/robocurate && df -h /share/datasets/robocurate`.
2. In `scripts/env.sh`, set `ROBOCURATE_SCRATCH=/share/datasets/robocurate` and drop the CPU-only line, once the
   task allows GPU use.
3. `tmux new -s rcb-m0`.
4. `source scripts/env.sh && scripts/m0_pipeline.sh --task a`.


## Status 2026-11-19 (D-026 task, branch m1-core)

Commits on m1-core (pushed): `0003aa3` D-026 test + refusals + tables; `2fec523` D-025 placebo; `cb3a8d2` CUPID
outcome (c); `33c196f` checkers installed; `d8e593e` eligibility labels; `896b22e` test-order fix; plus this
summary. m0-calibration untouched (Step 3 skipped). GPU-h 0 (CPU only, Mac).

- **Step 1 — D-026: done.** All 32 result-eligible FPR cells pass (max upper 95% 0.0451, MC SE <= 0.0005); fake
  e2e K = 8, n = 3: oracle +0.197 (p = 0.0068) significant, length_heuristic −0.003 (p_holm 0.957) not. Refusals
  for n_c != n_p, n < 3, K < 8 (subsets and permutations) unit-tested; protocol loader floor 3.
- **Step 2 — scratch: outcome (c), B-006.** The lab wiki's scratch convention is local `/disk/u/<user>`; hokkaido
  has no `/disk`. No directory created, no D-027. Candidates under B-006.
- **Step 3 — skipped** (Step 2 unresolved). rcb-m0 does not exist. Hokkaido 15:10 UTC (read-only): GPU 82% /
  27.6 GB used by another user's ~7-day process; no tmux server for this user.
- **Step 4 — D-025: done (transform + tests + prepare artifacts); training path blocked, B-005.** LeRobot 0.6.1
  takes RA-BC progress, not weights; the local backend refuses weight_placebo runs until a path is decided.
- **Step 5 — checkers: done.** 4 installed + pinned (+ lock), all PASS `robocurate submit` and toybed sanity;
  trajlens and retake skipped (reasons in the table).
- **Step 6 — CUPID: outcome (c).** Disabled ("disabled — failed sanity"), refused in grids, excluded from the
  leaderboard; LOO test confirms the influence formula; reference "square" output does not port to an MLP policy.
- **Step 7 — labels: done.** "NOT RESULT-ELIGIBLE (design below protocol minimum)" on json/md/site/CLI.
- Tests: default 227 passed + 1 xfailed (CUPID); slow 15 passed (incl. the hard D-026 null calibration, checker conformance, DemInf sanity, help-flag test); ruff clean.

**Decisions needed:** (1) B-006 scratch path (or provision `/disk` on hokkaido); (2) B-005 how the D-025 placebo
reaches lerobot-train; (3) confirm the protocol.yaml edits made for D-026 (`test: d026_balanced`; seed-floor
comments 6 -> 3); (4) `random_subset_seeds` lists 3 seeds: K >= 8 result runs need 8 (e.g. 2000–2007) and the M0
grid's K = 4 needs 2000–2003; (5) CUPID: build the diffusion-policy toybed variant (outcome b) or leave disabled.

## Non-GPU completion log (overnight 2, branch m1-core, CPU only, no MPS, no hokkaido; GPU-h 0)

Start 2026-11-19T16:32Z (`caffeinate -dims -t 43200`). Env: rcb (py3.12, lerobot 0.6.1), `source scripts/env.sh`,
`CUDA_VISIBLE_DEVICES=""`, `PYTORCH_ENABLE_MPS_FALLBACK=0`, device=cpu forced in every new code path.

| UTC | item | what changed | tests | outcome |
|---|---|---|---|---|
| 2026-11-19T16:34Z | 1 decisions | D-027..D-032 appended verbatim to DECISIONS.md; protocol.yaml random_subset_seeds 2000–2011, weight_permutation_seeds 3000–3011 (approved); test:d026_balanced and floor-3 comments kept; two tests updated for the new lists | default 227 passed + 1 xfailed; ruff clean | done |
| 2026-11-19T16:37Z | 2 D-028 | weights.py: permute_progress_curves replaces permute_weight_curves/write_weights_parquet (no rescale); prepare writes perm{i}_progress.parquet (RA-BC schema, rabc.py:101-126) and records placebo_progress_parquets, weighting_placebo D-028; local backend placebo refusal removed (permutation subset_index -> its parquet); CLI print updated. Tests: shapes, identity exact, seeded, resample/no-rescale, golden rabc vs placebo cmd differ only in progress path, LeRobot make_sample_weighter/RABCWeights (utils/sample_weighting.py:103-185, rabc.py:175-233) accept placebo files with finite weights. B-005 and B-006 closed. | default 227 passed + 1 xfailed; test_curation 23 passed; ruff clean | done |
| 2026-11-19T16:51Z | 3 CUPID diffusion | tests/toybed/diffusion.py (DDPM toy policy, LeRobot Diffusion defaults); cupid.py native diffusion path (official square output, 64 timesteps, d 4000, lambda 0, net/sum_of_sum; agiachris/cupid@2941eba); rollouts reset chunked policies; tests (autograd parity, AUROC helper, premise, strict-xfail sanity); README limitation per D-029 | new tests 3 passed + 1 xfailed (slow incl.); ruff clean | FAIL: AUROC 0.52 < 0.8 (3 seeds 0.51-0.52); premise holds (0.07 vs 1.00); CUPID stays disabled everywhere; damping diagnostics recorded |
| 2026-11-19T16:55Z | 4 (bug fix) | runs/backends/local.py: calibration runs evaluated on protocol EVAL seeds (eval_seed_start) — violates D-017 / CLAUDE.md rule 10; never executed (M0 not launched). Now eval_seed_start() returns calibration_seed_start for calibration plans (final and intermediate evals), n_final_rollouts from the calibration config, seeds record has seed_block. Regression test test_local_backend_eval_seed_block (mocked run()) | default 231 passed + 1 xfailed; ruff clean | fixed |
| 2026-11-19T18:39Z | 4 Task B | D-030 checks PASS on CPU (scratch venv with lerobot's pusht extra + diffusers; rcb + lock untouched); configs task/mixture/grid/M0 for pusht_diffusion; calibration random_subsets + per-unit seeds (Task A M0 config gained K=4x2); num_workers plumbing (D-027); tests/test_task_b.py | test_task_b 6 passed + 1 skipped (rcb), env test passes in venv; default (non-integration) green; ruff clean | done; Task B = PushT + Diffusion |
| 2026-11-19T18:39Z | 5 Task A mixture | configs/mixtures/task_a_v1.yaml per D-031 (rates from docs/defect_validation.md); recipe rate + deferred_sources schema; no scripted transfer-cube policy installed -> replay-mode generation path implemented + toybed-tested, real generation deferred; jitter sigma [0.173, 0.726] and grasp onset 135 measured from scripted actions | tests/test_mixture_v1.py 9 passed | done (CPU build + validate-defects pending: HF Hub TLS failure, see below) |
| 2026-11-19T18:47Z | 6 launch kit | m0_pipeline.sh + launch/m0.py (stages a-f), gpu_phase_rollouts.sh + launch/rollouts.py, prepare_gpu_scores.sh (+ prepare --only), tests/test_gpu.py (gpu marker), task_a_v1 grid, runbook_gpu.md; calibration batch/eval-batch/num_workers fields | test_launch 13 passed; non-integration suite 253 passed + 1 skipped + 1 xfailed; ruff clean | dry run PASS both tasks (fake, temp scratch, no commits); output in the Launch kit section; nothing launched |
| 2026-11-19T18:48Z | 7 pre-registration | docs/preregistration.md (question, hypotheses, D-026 primary test + t-based 95% CI, design rules, references, tasks/mixtures, entrants with versions/status, outcome labels, M0 rule for n/K/R/S with MDE target 12 pp, empty deviations log); report computes ci95/mde/label per entrant (stats.outcome_label, t_ci95) | test_stats + test_cli_report 57 passed; ruff clean | done; NOT tagged (Vivek tags prereg-v1) |
| 2026-11-19T18:48Z | 8 references | docs/references.bib (14 verified entries) + README credits; CuraEval verified (arXiv 2610.38221, CoRL 2026 workshop); DataMIL code verified; QoQ code TODO unverified | n/a (docs) | done |
| 2026-11-19T18:50Z | 9 submission path | .github/ISSUE_TEMPLATE/cleaner_submission.yml (issue form), .github/workflows/submit.yml (PR paths submissions/** examples/**; read-only; runs scripts/ci_submit.py -> job summary), scripts/ci_submit.py, submissions/README.md, docs/submit.md sections 5-6 (flow; D-026 replaces the stale D-016 text) | tests/test_ci_submit.py 4 passed (incl. slow end-to-end: venv + pip -e template + submit -> PASS table) | done; workflow logic tested locally against examples/cleaner_template (not run on GitHub) |
| 2026-11-19T18:52Z | 10 packaging + Space | PyPI robocurate-bench and robocurate both 404 (free); build + twine check PASSED (0.0.1; wheel = robocurate only; MANIFEST.in prunes sdist to src); space/ static Space (keys per hub-docs@37ae8ca8); report --site Space-aware, refuses FAKE | tests/test_space.py 3 passed; ruff clean | done; nothing uploaded or deployed |
| 2026-11-19T19:24Z | 11 final verification | all suites + fake e2e both launch grids (weighting track, reproduce one cell per task) + Task A v1 CPU-part build (after the Hub came back) | CI 260 passed + 1 skipped + 1 xfailed; slow 18 passed + 1 xfailed; integration 4 passed; gpu 2 skipped; ruff clean | fully green; B-007 resolved |
| 2026-11-19T19:25Z | 12-13 main ff + summary | main fast-forwarded ee06c92..8502d86 and pushed (ancestor verified); morning summary at the top of PROGRESS.md | n/a | done |
<!-- ng-log -->

## Previous status (B-003/M0-launch task, STOPPED at Step 1, B-004; superseded by D-026)

Branch `m1-core`. D-024 is recorded and implemented (result mode refuses n_p < 2). The hard FPR test, run on the
result-eligible designs of the M0 power table (K in {8, 12}, n_p = 2, n_c in {3, 5}), **fails 6 eligible cells, all
with n_c = 5** (upper 95% up to 0.0773 > 0.06). Stop condition: "If any allowed cell fails the bound, STOP and report
the table. Do not adjust the test." Steps 2–7 were not started: m0-calibration was not fast-forwarded, nothing was
launched on hokkaido, no checker was installed. GPU-h 0.

Hokkaido read-only check (13:51 UTC) found two further Step 3 blockers, independent of B-004:
- `/disk/u/vivek` does not exist (there is no `/disk` mount). Candidates, NOT chosen: `/share/datasets` (NFS, 42 T
  free), `/share/NFS/...` outside `$HOME` (NFS, 32 T free; `$HOME` = `/share/NFS/u/vivek`), local NVMe `/` (98% full,
  52 G free).
- GPU busy: one process of another user, 27 556 MiB, 58% utilization, running for ~7 days. The 2 h poll limit would
  very likely expire.

Tests (Mac, CPU, `dba6618`): default incl. integration 203 passed + 1 xfailed (CUPID); slow 10 passed, 1 failed
(`test_primary_test_null_calibration`, B-004, intended; `test_flags_exist_in_help_or_dataclasses` needs the rcb env's
bin on PATH and passes with it); ruff clean.

See B-004 under "## Blocked" for the table, the cause, and the options.

## Morning summary (overnight m1-core)

Branch `m1-core` (from `m0-calibration` @ `0218b8c`), pushed after every item. Overnight run 2026-11-19
06:19–07:30 UTC, about 1.2 h of the 10 h budget; CPU only; GPU-h 0. m0-calibration and main were not touched.

**Items: 10 of 10 done, 0 blocked.** Two acceptance gaps are inherited or depend on a permission, listed below:
the slow suite has one failing test (B-003), and the checker adapters have never run because the tools were never installed.

| item | commit |
|---|---|
| 1 decisions D-020..D-023, protocol additions, weighting-track config | `c97155c` |
| 2 D-021 tie-break; mixture shuffle verified | `4fad1bd` |
| 3 curation infra (prepare cache, rollout service, reference policy, RA-BC wiring) | `bcf182f` |
| 4 toybed | `909d60c`, `63f3eb4` |
| 5 entrants | `1052270` |
| 6 policy-rollout mixture source | `d1f983c` |
| 7 validate-defects + docs/defect_validation.md | `90fec7f` |
| 8 D-019 report, `report --site`, `reproduce`, CI | `c5fa733` |
| 9 cleaner template, docs/submit.md | `c8a5f06`, `02567e5` |
| 10 README draft, docs/task_b_readiness.md | `7614d81` |

**Tests (Mac, CPU):**
- default (`not gpu and not slow and not integration`, = CI): **197 passed, 1 xfailed**
- integration: **3 passed**
- slow: **10 passed, 1 failed** (12 min). The failure is `test_primary_test_null_calibration`: B-003, the K=8, n_p=1 cell, inherited and intended. It includes the DemInf sanity + conformance tests, the template install test and the help-flag test.
- ruff: clean
- import-graph tests: cleaners/ and curation/ cannot reach eval/, labels or oracle (pass)

**Entrants:**

| entrant | track | impl. | source | resources | toybed sanity (published defaults) |
|---|---|---|---|---|---|
| lerobot_doctor | selection | wrapped | PyPI 0.2.0 | dataset_root | not run (tool not installed); mapping unit-tested |
| kinema | selection | wrapped | PyPI 0.1.0 | dataset_root | not run (tool not installed); mapping unit-tested |
| roboaudit | selection | wrapped | PyPI 0.3.1 | dataset_root | not run (tool not installed); mapping unit-tested |
| rda | selection | wrapped | liesliy/rda@47c6945 | dataset_root | not run (tool not installed); mapping unit-tested |
| robometer_filter | selection | wrapped (LeRobot) | rewards/robometer | gpu | pass (mock progress) |
| rabc | weighting | wrapped (LeRobot RA-BC) | rewards/sarm/rabc.py | gpu | pass (mock progress) |
| rcb_score v1 | selection | original, frozen (digest test) | D-023 | gpu | pass (mock progress) |
| demo_score | selection | reimplementation | arXiv 2503.03707 §IV | 100 rollouts, ref policy | pass: keeps 2/8 wrong-direction vs 18/30 clean |
| deminf | selection | reimplementation | arXiv 2502.08623 §V | none | pass (slow: 222 s at 50k VAE steps): keeps 1/8 wrong, 0/6 jitter, 18/30 clean, and **6/6 pause** |
| cupid | selection | reimplementation | arXiv 2506.19121 Def. 1, Eq. 2-5 | 100 rollouts, ref policy | **FAILS** with defaults (keeps 5/8 wrong); strict xfail; plumbing tests pass |

`submit` conformance passes for robometer_filter, rabc, rcb_score, demo_score and cupid (default suite), and for
deminf (slow). The checkers cannot pass `submit` until installed and given a dataset_root.

**Checker availability:**

| tool | where | license | installs? | adapter |
|---|---|---|---|---|
| lerobot-doctor | PyPI 0.2.0 | Apache-2.0 | dry-run OK (+rich, markdown-it-py, mdurl) | yes. Reports at most 20 flagged episodes, lowest indices first: an index-order bias |
| kinema | PyPI 0.1.0 | Apache-2.0 | dry-run OK | yes (FAIL→2, WARN→1, count of WARN+) |
| roboaudit | PyPI 0.3.1 | MIT | dry-run OK, no new deps | yes (exclude/review/keep) |
| RDA | GitHub liesliy/rda@47c6945 | MIT | dry-run OK, no new deps | yes (EXCLUDE/REVIEW/UNVERIFIABLE/PASS, combined_score) |
| trajlens | PyPI 0.4.0 | Apache-2.0 | conflicts: needs pyarrow<25 (lock 26.0.1) | no |
| retake | GitHub TheNandinee/retake (PyPI name is an unrelated package) | Apache-2.0 | would upgrade numpy/pandas/huggingface_hub/pillow; calls external LLM APIs | no |

Common mapping: flagged episodes rank last, then the tool's own score, ties per D-021.

**Defect validation** (5 pinned SO-100/101 datasets, 331 episodes, parquet only):
- Interior pauses appear in 6–90% of episodes, median segment 0.6–1.2 s. Ours: 11% of episodes at 0.5–1.5 s.
  Our lengths are realistic; our rate is low.
- Duplicates: 0 exact and 0 near-duplicates observed. Ours: 7%.
- Jitter above 0.10 occurs only in one dataset (15% of its episodes).
- Timestamp gaps in 22/150 episodes of one dataset.
- All five datasets are single-task.

**hokkaido (read-only, start and end):** no tmux session for this user, so `rcb-m0` does not exist. M0 was never
launched: the previous task stopped at B-003. There is no M0 log path. The GPU was busy with another user's job
(start: 66% / 27.6 GB; end: 100% / 27.6 GB).

**Needs Vivek's decision:**
1. **B-003 (still open):** require n_p ≥ 2 for result runs, or build the parametric-bootstrap fallback. Until then
   the slow suite has one failing test by design. M0 is still not launched.
2. **Checker install:** installing `.[checkers]` into the shared env was blocked by the permission system. Run
   `pip install -e ".[checkers]" --no-deps` plus the 3 small deps, or approve it, then run the adapters once on a real
   dataset.
3. **Weighting placebo interpretation (D-020):** RA-BC weights are per frame, so we permute each episode's
   progress *curve* across episodes, time-resampled. Confirm.
4. **Weighting-track Holm family** is separate from the selection track. Confirm.
5. **rcb-score v1 uses final-frame Robometer progress, not success probability.** Lerobot 0.6.1 exposes only a
   0.5-thresholded success. It is frozen as v1 in code. If you want success probability, that is v2 (D-023).
6. **CUPID fails its toy sanity check with defaults.** On the toy, 786 training samples < d = 4000, so H = ΦᵀΦ is
   singular. Influence also comes from 100 stochastic rollouts. Keep it as an entrant as-is (reported), or decide on
   an investigation (no tuning)?
7. **Declared adaptations** for Demo-SCORE (one reference checkpoint, 80/20 rollout split, top-k instead of a
   threshold, no rollout augmentation) and CUPID (stochastic rollout policy with σ = RMS BC residual). Accept?
8. **The report now uses D-019 as primary** (D-019 is accepted; its n_p = 1 calibration gap is B-003). OK?

**Next step:** decide B-003. Then launch M0 (Part 2–4 of the M0 task) when hokkaido's GPU is free.

**Current milestone: M0 — test calibrated (D-026, all 32 eligible cells pass); BLOCKED on the hokkaido scratch path (B-006); GPU busy; GPU work not started**

## D-026 calibration and fake end-to-end (Step 1 of the D-026 task)

Primary test (D-026): t = (mean_c − mean_p) / sqrt((1 + 1/K) · var(subset means)), df = K − 1, balanced
n_c = n_p = n >= 3, K >= 8, Holm across the entrants of a track (`stats.balanced_test`, `balanced_test_arrays`,
`compare_entrants_d026`; power/MDE `balanced_power`, `balanced_mde`: exact noncentral t with
nc = effect / sqrt((1 + 1/K)(sigma_sub^2 + sigma_run^2/n)/R), df = R(K − 1), Bonferroni alpha/m). The D-016/D-019
variance-components test and Welch are attached to every comparison as labeled secondary diagnostics.
Result mode refuses: K < 8 random subsets (`check_result_subsets`), and in `check_result_design` any unbalanced
design (seeds per unit differ), n < 3, or < 8 weight permutations. Protocol loader floor: 3 seeds (D-015's 6
retired); `protocol.test` must be `d026_balanced`.

Null calibration: 7 null entrants, 200 rollouts, base 0.5, 200 000 grids per cell (`python scripts/null_grid.py`,
57 s; hard slow test `test_primary_test_null_calibration`). All 32 result-eligible cells pass (max upper 95% bound
0.0451; FWER 0.039–0.044 in every cell, as expected for an exact test with Holm over 7 correlated tests). MC power (Holm) and
analytic power (Bonferroni, conservative) agree to <= 0.010. The unit test `test_balanced_test_is_exact_under_normal_model` checks the single
test's size is 0.05 within 4 MC SE (200 000 grids, no clipping or binomial).

Result-eligible (D-026 test):

| sigma_sub | sigma_seed | K, n_p, n_c | test | eligibility | grids | FWER | MC SE | upper 95% | criterion | power 15pp (MC) | power 15pp (analytic) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.00 | 0.03 | 8, 3, 3 | d026 | result-eligible | 200000 | 0.0401 | 0.0004 | 0.0410 | upper95 <= 0.06 ok | 0.884 | 0.880 |
| 0.00 | 0.03 | 8, 5, 5 | d026 | result-eligible | 200000 | 0.0397 | 0.0004 | 0.0406 | upper95 <= 0.06 ok | 0.987 | 0.987 |
| 0.00 | 0.03 | 12, 3, 3 | d026 | result-eligible | 200000 | 0.0432 | 0.0005 | 0.0440 | upper95 <= 0.06 ok | 0.965 | 0.961 |
| 0.00 | 0.03 | 12, 5, 5 | d026 | result-eligible | 200000 | 0.0428 | 0.0005 | 0.0437 | upper95 <= 0.06 ok | 0.999 | 0.999 |
| 0.00 | 0.06 | 8, 3, 3 | d026 | result-eligible | 200000 | 0.0398 | 0.0004 | 0.0406 | upper95 <= 0.06 ok | 0.483 | 0.477 |
| 0.00 | 0.06 | 8, 5, 5 | d026 | result-eligible | 200000 | 0.0391 | 0.0004 | 0.0399 | upper95 <= 0.06 ok | 0.747 | 0.747 |
| 0.00 | 0.06 | 12, 3, 3 | d026 | result-eligible | 200000 | 0.0424 | 0.0005 | 0.0433 | upper95 <= 0.06 ok | 0.624 | 0.620 |
| 0.00 | 0.06 | 12, 5, 5 | d026 | result-eligible | 200000 | 0.0430 | 0.0005 | 0.0439 | upper95 <= 0.06 ok | 0.876 | 0.876 |
| 0.02 | 0.03 | 8, 3, 3 | d026 | result-eligible | 200000 | 0.0394 | 0.0004 | 0.0403 | upper95 <= 0.06 ok | 0.683 | 0.673 |
| 0.02 | 0.03 | 8, 5, 5 | d026 | result-eligible | 200000 | 0.0402 | 0.0004 | 0.0410 | upper95 <= 0.06 ok | 0.825 | 0.821 |
| 0.02 | 0.03 | 12, 3, 3 | d026 | result-eligible | 200000 | 0.0429 | 0.0005 | 0.0438 | upper95 <= 0.06 ok | 0.819 | 0.815 |
| 0.02 | 0.03 | 12, 5, 5 | d026 | result-eligible | 200000 | 0.0436 | 0.0005 | 0.0445 | upper95 <= 0.06 ok | 0.929 | 0.927 |
| 0.02 | 0.06 | 8, 3, 3 | d026 | result-eligible | 200000 | 0.0401 | 0.0004 | 0.0409 | upper95 <= 0.06 ok | 0.382 | 0.374 |
| 0.02 | 0.06 | 8, 5, 5 | d026 | result-eligible | 200000 | 0.0399 | 0.0004 | 0.0408 | upper95 <= 0.06 ok | 0.569 | 0.563 |
| 0.02 | 0.06 | 12, 3, 3 | d026 | result-eligible | 200000 | 0.0431 | 0.0005 | 0.0440 | upper95 <= 0.06 ok | 0.501 | 0.499 |
| 0.02 | 0.06 | 12, 5, 5 | d026 | result-eligible | 200000 | 0.0441 | 0.0005 | 0.0450 | upper95 <= 0.06 ok | 0.717 | 0.711 |
| 0.04 | 0.03 | 8, 3, 3 | d026 | result-eligible | 200000 | 0.0400 | 0.0004 | 0.0408 | upper95 <= 0.06 ok | 0.319 | 0.318 |
| 0.04 | 0.03 | 8, 5, 5 | d026 | result-eligible | 200000 | 0.0393 | 0.0004 | 0.0402 | upper95 <= 0.06 ok | 0.374 | 0.371 |
| 0.04 | 0.03 | 12, 3, 3 | d026 | result-eligible | 200000 | 0.0434 | 0.0005 | 0.0443 | upper95 <= 0.06 ok | 0.437 | 0.429 |
| 0.04 | 0.03 | 12, 5, 5 | d026 | result-eligible | 200000 | 0.0426 | 0.0005 | 0.0434 | upper95 <= 0.06 ok | 0.497 | 0.495 |
| 0.04 | 0.06 | 8, 3, 3 | d026 | result-eligible | 200000 | 0.0396 | 0.0004 | 0.0405 | upper95 <= 0.06 ok | 0.216 | 0.213 |
| 0.04 | 0.06 | 8, 5, 5 | d026 | result-eligible | 200000 | 0.0396 | 0.0004 | 0.0404 | upper95 <= 0.06 ok | 0.277 | 0.280 |
| 0.04 | 0.06 | 12, 3, 3 | d026 | result-eligible | 200000 | 0.0437 | 0.0005 | 0.0446 | upper95 <= 0.06 ok | 0.294 | 0.290 |
| 0.04 | 0.06 | 12, 5, 5 | d026 | result-eligible | 200000 | 0.0442 | 0.0005 | 0.0451 | upper95 <= 0.06 ok | 0.382 | 0.380 |
| 0.06 | 0.03 | 8, 3, 3 | d026 | result-eligible | 200000 | 0.0399 | 0.0004 | 0.0408 | upper95 <= 0.06 ok | 0.148 | 0.147 |
| 0.06 | 0.03 | 8, 5, 5 | d026 | result-eligible | 200000 | 0.0388 | 0.0004 | 0.0396 | upper95 <= 0.06 ok | 0.161 | 0.160 |
| 0.06 | 0.03 | 12, 3, 3 | d026 | result-eligible | 200000 | 0.0431 | 0.0005 | 0.0440 | upper95 <= 0.06 ok | 0.204 | 0.200 |
| 0.06 | 0.03 | 12, 5, 5 | d026 | result-eligible | 200000 | 0.0435 | 0.0005 | 0.0444 | upper95 <= 0.06 ok | 0.220 | 0.218 |
| 0.06 | 0.06 | 8, 3, 3 | d026 | result-eligible | 200000 | 0.0397 | 0.0004 | 0.0405 | upper95 <= 0.06 ok | 0.120 | 0.116 |
| 0.06 | 0.06 | 8, 5, 5 | d026 | result-eligible | 200000 | 0.0395 | 0.0004 | 0.0404 | upper95 <= 0.06 ok | 0.135 | 0.137 |
| 0.06 | 0.06 | 12, 3, 3 | d026 | result-eligible | 200000 | 0.0435 | 0.0005 | 0.0444 | upper95 <= 0.06 ok | 0.158 | 0.157 |
| 0.06 | 0.06 | 12, 5, 5 | d026 | result-eligible | 200000 | 0.0436 | 0.0005 | 0.0445 | upper95 <= 0.06 ok | 0.188 | 0.186 |

Informational, not result-eligible (old D-016/D-019 test, unbalanced):

| sigma_sub | sigma_seed | K, n_p, n_c | test | eligibility | grids | FWER | MC SE | upper 95% | criterion | power 15pp (MC) | power 15pp (analytic) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.00 | 0.03 | 8, 1, 3 | d016 | not result-eligible (informational) | 200000 | 0.0027 | 0.0001 | 0.0029 | — (no pass/fail) | 0.591 | 0.797 |
| 0.00 | 0.03 | 8, 2, 3 | d016 | not result-eligible (informational) | 200000 | 0.0024 | 0.0001 | 0.0026 | — (no pass/fail) | 0.767 | 0.860 |
| 0.00 | 0.03 | 12, 2, 3 | d016 | not result-eligible (informational) | 200000 | 0.0070 | 0.0002 | 0.0074 | — (no pass/fail) | 0.917 | 0.954 |
| 0.00 | 0.03 | 8, 2, 5 | d016 | not result-eligible (informational) | 200000 | 0.0016 | 0.0001 | 0.0018 | — (no pass/fail) | 0.896 | 0.970 |
| 0.00 | 0.03 | 12, 2, 5 | d016 | not result-eligible (informational) | 200000 | 0.0057 | 0.0002 | 0.0061 | — (no pass/fail) | 0.976 | 0.997 |
| 0.00 | 0.06 | 8, 1, 3 | d016 | not result-eligible (informational) | 200000 | 0.0026 | 0.0001 | 0.0028 | — (no pass/fail) | 0.183 | 0.383 |
| 0.00 | 0.06 | 8, 2, 3 | d016 | not result-eligible (informational) | 200000 | 0.0023 | 0.0001 | 0.0025 | — (no pass/fail) | 0.269 | 0.451 |
| 0.00 | 0.06 | 12, 2, 3 | d016 | not result-eligible (informational) | 200000 | 0.0067 | 0.0002 | 0.0070 | — (no pass/fail) | 0.456 | 0.599 |
| 0.00 | 0.06 | 8, 2, 5 | d016 | not result-eligible (informational) | 200000 | 0.0016 | 0.0001 | 0.0018 | — (no pass/fail) | 0.476 | 0.666 |
| 0.00 | 0.06 | 12, 2, 5 | d016 | not result-eligible (informational) | 200000 | 0.0055 | 0.0002 | 0.0058 | — (no pass/fail) | 0.690 | 0.830 |
| 0.02 | 0.03 | 8, 1, 3 | d016 | not result-eligible (informational) | 200000 | 0.0105 | 0.0002 | 0.0109 | — (no pass/fail) | 0.492 | 0.601 |
| 0.02 | 0.03 | 8, 2, 3 | d016 | not result-eligible (informational) | 200000 | 0.0100 | 0.0002 | 0.0104 | — (no pass/fail) | 0.610 | 0.654 |
| 0.02 | 0.03 | 12, 2, 3 | d016 | not result-eligible (informational) | 200000 | 0.0221 | 0.0003 | 0.0228 | — (no pass/fail) | 0.781 | 0.804 |
| 0.02 | 0.03 | 8, 2, 5 | d016 | not result-eligible (informational) | 200000 | 0.0157 | 0.0003 | 0.0163 | — (no pass/fail) | 0.734 | 0.783 |
| 0.02 | 0.03 | 12, 2, 5 | d016 | not result-eligible (informational) | 200000 | 0.0367 | 0.0004 | 0.0375 | — (no pass/fail) | 0.866 | 0.910 |
| 0.02 | 0.06 | 8, 1, 3 | d016 | not result-eligible (informational) | 200000 | 0.0054 | 0.0002 | 0.0058 | — (no pass/fail) | 0.174 | 0.308 |
| 0.02 | 0.06 | 8, 2, 3 | d016 | not result-eligible (informational) | 200000 | 0.0052 | 0.0002 | 0.0055 | — (no pass/fail) | 0.240 | 0.356 |
| 0.02 | 0.06 | 12, 2, 3 | d016 | not result-eligible (informational) | 200000 | 0.0133 | 0.0003 | 0.0138 | — (no pass/fail) | 0.399 | 0.483 |
| 0.02 | 0.06 | 8, 2, 5 | d016 | not result-eligible (informational) | 200000 | 0.0061 | 0.0002 | 0.0065 | — (no pass/fail) | 0.413 | 0.505 |
| 0.02 | 0.06 | 12, 2, 5 | d016 | not result-eligible (informational) | 200000 | 0.0180 | 0.0003 | 0.0186 | — (no pass/fail) | 0.590 | 0.668 |
| 0.04 | 0.03 | 8, 1, 3 | d016 | not result-eligible (informational) | 200000 | 0.0433 | 0.0005 | 0.0442 | — (no pass/fail) | 0.312 | 0.293 |
| 0.04 | 0.03 | 8, 2, 3 | d016 | not result-eligible (informational) | 200000 | 0.0362 | 0.0004 | 0.0370 | — (no pass/fail) | 0.324 | 0.311 |
| 0.04 | 0.03 | 12, 2, 3 | d016 | not result-eligible (informational) | 200000 | 0.0507 | 0.0005 | 0.0517 | — (no pass/fail) | 0.436 | 0.423 |
| 0.04 | 0.03 | 8, 2, 5 | d016 | not result-eligible (informational) | 200000 | 0.0612 | 0.0005 | 0.0622 | — (no pass/fail) | 0.390 | 0.357 |
| 0.04 | 0.03 | 12, 2, 5 | d016 | not result-eligible (informational) | 200000 | 0.0761 | 0.0006 | 0.0773 | — (no pass/fail) | 0.502 | 0.483 |
| 0.04 | 0.06 | 8, 1, 3 | d016 | not result-eligible (informational) | 200000 | 0.0178 | 0.0003 | 0.0184 | — (no pass/fail) | 0.159 | 0.186 |
| 0.04 | 0.06 | 8, 2, 3 | d016 | not result-eligible (informational) | 200000 | 0.0174 | 0.0003 | 0.0179 | — (no pass/fail) | 0.182 | 0.205 |
| 0.04 | 0.06 | 12, 2, 3 | d016 | not result-eligible (informational) | 200000 | 0.0341 | 0.0004 | 0.0349 | — (no pass/fail) | 0.276 | 0.283 |
| 0.04 | 0.06 | 8, 2, 5 | d016 | not result-eligible (informational) | 200000 | 0.0326 | 0.0004 | 0.0334 | — (no pass/fail) | 0.278 | 0.260 |
| 0.04 | 0.06 | 12, 2, 5 | d016 | not result-eligible (informational) | 200000 | 0.0586 | 0.0005 | 0.0597 | — (no pass/fail) | 0.383 | 0.362 |
| 0.06 | 0.03 | 8, 1, 3 | d016 | not result-eligible (informational) | 200000 | 0.0699 | 0.0006 | 0.0711 | — (no pass/fail) | 0.179 | 0.141 |
| 0.06 | 0.03 | 8, 2, 3 | d016 | not result-eligible (informational) | 200000 | 0.0478 | 0.0005 | 0.0487 | — (no pass/fail) | 0.157 | 0.146 |
| 0.06 | 0.03 | 12, 2, 3 | d016 | not result-eligible (informational) | 200000 | 0.0520 | 0.0005 | 0.0529 | — (no pass/fail) | 0.209 | 0.198 |
| 0.06 | 0.03 | 8, 2, 5 | d016 | not result-eligible (informational) | 200000 | 0.0646 | 0.0005 | 0.0657 | — (no pass/fail) | 0.182 | 0.157 |
| 0.06 | 0.03 | 12, 2, 5 | d016 | not result-eligible (informational) | 200000 | 0.0643 | 0.0005 | 0.0654 | — (no pass/fail) | 0.235 | 0.215 |
| 0.06 | 0.06 | 8, 1, 3 | d016 | not result-eligible (informational) | 200000 | 0.0428 | 0.0005 | 0.0437 | — (no pass/fail) | 0.126 | 0.107 |
| 0.06 | 0.06 | 8, 2, 3 | d016 | not result-eligible (informational) | 200000 | 0.0365 | 0.0004 | 0.0373 | — (no pass/fail) | 0.122 | 0.114 |
| 0.06 | 0.06 | 12, 2, 3 | d016 | not result-eligible (informational) | 200000 | 0.0496 | 0.0005 | 0.0506 | — (no pass/fail) | 0.167 | 0.155 |
| 0.06 | 0.06 | 8, 2, 5 | d016 | not result-eligible (informational) | 200000 | 0.0618 | 0.0005 | 0.0628 | — (no pass/fail) | 0.169 | 0.131 |
| 0.06 | 0.06 | 12, 2, 5 | d016 | not result-eligible (informational) | 200000 | 0.0745 | 0.0006 | 0.0756 | — (no pass/fail) | 0.215 | 0.180 |

Fake end-to-end, K = 8, n = 3, oracle +0.25, length_heuristic 0 (configs in the scratchpad: protocol copy with 8
`random_subset_seeds` 2000–2007, grid copy with n_subsets 8, fake params with train_seeds [0, 1, 2], sleep 0; the
repo protocol still lists 3 subset seeds, see decisions):
```
rabc v1 [weighting] budget 1.0: progress + 8 permutation parquets; computed in 0.21s, GPU-h 0.000, rollouts 0, key a54930fab8b0
length_heuristic v1 [selection] budget 0.5: 25 episodes; computed in 0.00s, GPU-h 0.000, rollouts 0, key ad56eba12505
selections -> /Users/vivek/robocurate-scratch/selections/m1-e2e-d026
[done]    bc5c5f6fb94af264  oracle b=0.5 seed=2
done=60 skipped_existing=0 skipped_locked=0 reclaimed_stale_locks=0
site: /Users/vivek/robocurate-scratch/site-fake-d026/index.html
*** FAKE RESULTS (synthetic backend) ***
task aloha_transfer_cube budget 0.5 (selection):
  full                         runs=3   mean=0.528  cell 5c055b8f910e
  random                       runs=24  mean=0.500  cell e5267b2f86c9
  oracle                       runs=3   mean=0.697  cell b8be368d553c
  cleaner:length_heuristic     runs=3   mean=0.497  cell 186cc0bd36cb
  cleaner:length_heuristic vs placebo [D-026]: diff=-0.003 SE=0.052 df=7 p_holm=0.957 not significant   (Welch secondary p_holm=0.891)
  [ref] oracle vs placebo: diff=+0.197 p=0.00684 SIGNIFICANT
  [ref] full vs placebo: diff=+0.029 p=0.459 not significant
  s_sub=0.037 s_seed=0.056 K=8 n_p=3 n_c=3  MDE (80% power): 0.170
task aloha_transfer_cube full data (weighting):
  full                         runs=3   mean=0.528  cell 5c055b8f910e
  weighting:rabc               runs=3   mean=0.495  cell a03b0f077b04
  weight_placebo:rabc          runs=24  mean=0.478  cell 167857559e44
  weighting:rabc vs placebo [D-026]: diff=+0.017 SE=0.039 df=7 p_holm=0.664 not significant   (Welch secondary p_holm=0.838)
  [ref] full vs placebo: diff=+0.051 p=0.244 not significant
  s_sub=0.000 (truncated) s_seed=0.065 K=8 n_p=3 n_c=3  MDE (80% power): 0.126
wrote /Users/vivek/robocurate-scratch/results/m1-e2e-d026/report.md, /Users/vivek/robocurate-scratch/results/m1-e2e-d026/leaderboard.json
cell b8be368d553c: task aloha_transfer_cube budget 0.5 condition {'kind': 'oracle'} (3 runs, kind fake)
git: 35e8b78d76 (dirty)
config <scratchpad>/e2e_d026/protocol_k8.yaml: sha256 8d28b83b7b42 ok
config /Users/vivek/Developer/CODES/RoboCurate-Bench/configs/tasks/aloha_transfer_cube.yaml: sha256 37eef6888ecb ok
config <scratchpad>/e2e_d026/grid_k8.yaml: sha256 6ac27745efb4 ok
config <scratchpad>/e2e_d026/fake_n3.yaml: sha256 3e3db93deabc ok
commands:
  robocurate prepare <scratchpad>/e2e_d026/grid_k8.yaml --backend fake --selections-dir <SELECTIONS>
  robocurate run <scratchpad>/e2e_d026/grid_k8.yaml --backend fake --fake-params <scratchpad>/e2e_d026/fake_n3.yaml --results-dir /Users/vivek/robocurate-scratch/results/m1-e2e-d026 --selections-dir /Users/vivek/robocurate-scratch/selections/m1-e2e-d026
re-executed: MATCH 3/3
```
Oracle (reference, D-026 test): +0.197, p = 0.0068, significant. length_heuristic: −0.003, p_holm 0.957, not
significant. rabc vs its 8 permutations: +0.017, p_holm 0.664. Full vs placebo: not significant. Reproduce MATCH 3/3.

## Report eligibility labels (Step 7 of the D-026 task)

Every selection budget and weighting panel gets `result_eligible` + `eligibility` reasons from
`report.design_eligibility` (K >= 8 placebo subsets/permutations; every condition and placebo unit with the same
run count n; n >= 3). Ineligible panels carry "NOT RESULT-ELIGIBLE (design below protocol minimum)" in
leaderboard.json, report.md, the site (a bordered banner per panel, in addition to the FAKE banner and watermark)
and the CLI output; `leaderboard.json` also has a top-level `result_eligible`. Tests:
`test_design_eligibility_rules`, `test_ineligible_designs_labeled_on_report_and_site`,
`test_balanced_k8_design_is_eligible`. Regenerated fake sites (scratch, not committed):
`$ROBOCURATE_SCRATCH/site-m1-e2e-d026/index.html` (K = 8, n = 3: both panels eligible, no label) and
`$ROBOCURATE_SCRATCH/site-m1-e2e-fake/index.html` (old K = 3 selection panel labeled "K = 3 < 8"; its weighting
panel, K = 8, n = 6 balanced, is eligible).

## Checker installs (Step 5 of the D-026 task)

Installed 2026-11-19 into the Mac rcb env with exact pins (`pip install` of the four pins below; before/after
`pip freeze` diff: + kinema, lerobot-doctor, roboaudit, robot-data-audit, rich 15.0.0, markdown-it-py 4.3.0,
mdurl 0.1.2; nothing upgraded or removed). requirements.lock regenerated (= `pip freeze --exclude-editable`, +7
lines). No sudo, system packages, Docker or GPU; each download < 1 MB. Sources checked against the PyPI JSON API
(project URLs) and installed-distribution metadata (license). Conformance = `robocurate submit <name>` (fake curation
context now writes the label-free view as a LeRobot dataset for cleaners that declare `requires_dataset_root`, via
the new labels-free `data/lerobot_write.py`). Sanity = real tool on the toybed LeRobot dataset (50 demos: 30 clean,
6 pause, 6 jitter, 8 wrong-direction), fraction kept at a 50% budget; criterion: some planted defect type kept less
than clean (tests `test_checker_toybed_sanity`, `test_checker_conformance_with_installed_tool`). Not tuned.

| checker | source | version | license | installed | conformance | sanity: kept clean / pause / jitter / wrong |
|---|---|---|---|---|---|---|
| lerobot-doctor | PyPI `lerobot-doctor` | 0.2.0 | Apache-2.0 | yes | PASS | 0.50 / 0.00 / 0.83 / 0.62 (pass) |
| kinema | PyPI `kinema` (links github.com/vedevpatel/kinema) | 0.1.0 (0.1.1 exists; adapter built for 0.1.0) | Apache-2.0 | yes | PASS | 0.63 / 0.00 / 0.00 / 0.75 (pass) |
| roboaudit | PyPI `roboaudit` | 0.3.1 | MIT | yes | PASS | 0.67 / 0.00 / 0.83 / 0.00 (pass; flags all 50 as at least "review") |
| RDA | github.com/liesliy/rda (the PyPI project `robot-data-audit` 0.12.5 links it) | commit 47c69459 (= 0.12.5) | MIT | yes | PASS | 0.63 / 0.00 / 1.00 / 0.00 (pass; ranks by score, no episode flagged) |
| trajlens | PyPI `trajlens` | 0.4.0 | Apache-2.0 | no | — | — (pyarrow<25 conflicts with the lock's 26.0.1; PyPI links a placeholder repo `yourusername/trajlens`) |
| retake | github.com/TheNandinee/retake (PyPI `retake` is an unrelated vector-DB package) | — | Apache-2.0 (overnight read) | no | — | — (upgrades core packages; calls external LLM APIs) |

## CUPID sanity investigation (Step 6 of the D-026 task) — outcome (c): unresolved, entrant disabled

Timebox 3 h; used ~1.2 h (CPU only). No hyperparameter of the entrant was changed. Diagnostics:
`scripts/diagnostics/cupid/{diag,premise,m_sweep,rank}.py` (some vary d or m as DIAGNOSTICS only; the entrant keeps
d = 4000, lambda = 0, m = 100).

- *Official code.* github.com/agiachris/cupid@2941eba9 exists but is built into the Diffusion Policy codebase on
  the `trak` library (not installed; not an approved dependency), so it was not run. Its TRAK files were read
  instead (raw GitHub, read-only): `scripts/train/train_trak.sh:309,311,315-316` (proj_dim 4000, lambda_reg 0.0,
  `loss_fn="square"` with `"ddpm"` commented out, num_timesteps 64); `diffusion_policy/data_attribution/
  modelout_functions.py:111-136` ("ddpm" = mse(pred, target); "square" = mean(pred^2) of the denoiser output;
  `get_out_to_loss_grad` = 1).
- *Divergence found.* Our docstring said the model output is "the per-sample BC loss (our reading of 'square')".
  That reading was wrong: "square" is the squared network prediction, not the loss. So our H = Phi^T Phi of LOSS
  gradients is an empirical Fisher (each sample weighted by its squared residual), not the reference's features.
  For a non-diffusion (MLP) policy the "square" analogue f = mean(mu(s)^2) ignores the action labels entirely
  (the denoiser sees the noisy action as input; an MLP mu(s) does not), so it cannot be ported faithfully to our
  toybed policy class.
- *Formula check.* New unit test `test_cupid_influence_matches_leave_one_out_refit`: with the exact Hessian, our
  influence (per-sample grads from `per_sample_projected_grads`, Eq. 2 sign, Eq. 3 "net" aggregation, factored out
  as `performance_influence`) predicts brute-force leave-one-out refits of a linear least-squares policy
  (corr > 0.99, sign agreement > 95%). The per-sample gradient test (vs autograd) already passed.
- *Premise holds on the toybed.* BC success over 300 toy seeds (3 train seeds): all data 0.39/0.43/0.40; without
  the 8 wrong-direction demos 0.75/0.83/0.77; clean only 1.0. The wrong demos are strongly harmful.
- *Influence does not find them under any variant* (50 demos, 800 frames, 100 rollouts, 41 successes; fraction of
  wrong vs clean demos kept at a 50% budget): ours (empirical Fisher, d = 4000) 0.625 vs 0.467; same, no
  projection 0.625 vs 0.5; EXACT Hessian of the training loss 0.625 vs 0.5; Gauss-Newton on mu(s) 0.625 vs 0.5;
  official "square" analogue 0.5 vs 0.533 (passes `wrong < clean` only by noise; its features ignore actions).
- *Not rollout variance.* m = 100 / 1000 / 4000 (3 reps each): AUC P(wrong ranked below clean) 0.65/0.47/0.42,
  0.60/0.64/0.53, 0.53/0.47/0.60 — no trend to 1.
- *Rank of Phi^T Phi.* N = 800 frames < d = 4000 (rank-deficient, pinv with lambda = 0). Diagnostic d = 400:
  wrong 0.375 vs clean 0.567 (AUC 0.667); 10x toybed (N ~ 7900 > d): AUC 0.49 / 0.55, but there 98–100 of 100
  rollouts succeed, so the +-1 contrast vanishes. Inconclusive.
- *Outcome (c).* Not a bug in the influence formula (LOO test), not a TRAK-approximation artifact (exact Hessian
  fails too), not rollout count; a toybed variant that satisfies CUPID's assumptions would need a diffusion policy
  (the "square" output depends on it), which does not fit the timebox. `Cupid.status = "disabled — failed sanity"`;
  `make_plan` refuses disabled entrants in any grid; `robocurate report` drops disabled entrants with an issue
  (tests `test_disabled_entrant_refused_in_grids_and_excluded_from_report`). It is not listed under CUPID's name.
- *Next step if wanted.* (b): a toy diffusion policy (DDPM loss, the reference "square" output, Q = 1) on the
  toybed, then require the sanity pass there.

## Final verification (overnight 2, item 11) — all suites green

Mac, CPU, `CUDA_VISIBLE_DEVICES=""`, HEAD `fdafefc` + PROGRESS edits.

| suite | command | result |
|---|---|---|
| CI default | `pytest -q -m "not gpu and not slow and not integration"` | **260 passed, 1 skipped, 1 xfailed** (skip: PushT env test, gym-pusht not in the lock, passes in the scratch venv; xfail: CUPID on the MLP toybed, strict) |
| slow | `pytest -q -m slow` | **18 passed, 1 xfailed** (CUPID diffusion, strict) in 23 min |
| integration | `pytest -q -m integration` | **4 passed** (run at 19:18Z, after B-007 cleared) |
| gpu | `pytest -q -m gpu` | **2 skipped** (no CUDA), none failed |
| ruff | `ruff check .` | clean |

Fake end-to-end on the launch grids (FAKE numbers):
- Task A (`task_a_v1`): prepare (every entrant + RA-BC with 8 D-028 permutations) -> run (84) -> report.
- Task B (`pusht_diffusion_v0`): prepare -> run (57) -> report.
- reproduce on one cell per task, plus the weighting cell.

```text
===== Task a: configs/grids/task_a_v1.yaml
rabc v1 [weighting] budget 1.0: progress + 8 D-028 placebo progress parquets; computed in 0.02s, GPU-h 0.000, rollouts 0, key cc2aad47c17a
length_heuristic v1 [selection] budget 0.5: 25 episodes; computed in 0.00s, GPU-h 0.000, rollouts 0, key f4b64547c6c6
lerobot_doctor v1 [selection] budget 0.5: 25 episodes; computed in 0.07s, GPU-h 0.000, rollouts 0, key d5084e2c5328
kinema v1 [selection] budget 0.5: 25 episodes; computed in 0.18s, GPU-h 0.000, rollouts 0, key 17258141dc50
roboaudit v1 [selection] budget 0.5: 25 episodes; computed in 0.45s, GPU-h 0.000, rollouts 0, key 873a63d3d6ec
rda v1 [selection] budget 0.5: 25 episodes; computed in 0.32s, GPU-h 0.000, rollouts 0, key e36f4117aed7
robometer_filter v1 [selection] budget 0.5: 25 episodes; computed in 0.00s, GPU-h 0.000, rollouts 0, key 8f3db9f4b352
rcb_score v1 [selection] budget 0.5: 25 episodes; computed in 0.00s, GPU-h 0.000, rollouts 0, key 07ef0d428b25
demo_score v1 [selection] budget 0.5: 25 episodes; computed in 4.08s, GPU-h 0.000, rollouts 100, key 296c6beef144
deminf v1 [selection] budget 0.5: 25 episodes; computed in 334.00s, GPU-h 0.000, rollouts 0, key 8940c30f3672
selections -> $SCRATCHPAD/e2e_final/sel_a
84 runs -> $SCRATCHPAD/e2e_final/res_a
done=84 skipped_existing=0 skipped_locked=0 reclaimed_stale_locks=0
site: $SCRATCHPAD/e2e_final/site_a/index.html
*** FAKE RESULTS (synthetic backend) ***
task aloha_transfer_cube budget 0.5 (selection):
  full                         runs=3   mean=0.522  cell 5c055b8f910e
  random                       runs=24  mean=0.485  cell e5267b2f86c9
  oracle                       runs=3   mean=0.790  cell b8be368d553c
  cleaner:deminf               runs=3   mean=0.562  cell 0a7812ffd66a
  cleaner:demo_score           runs=3   mean=0.485  cell 976eef21b3a3
  cleaner:kinema               runs=3   mean=0.517  cell 593952775593
  cleaner:length_heuristic     runs=3   mean=0.532  cell 186cc0bd36cb
  cleaner:lerobot_doctor       runs=3   mean=0.475  cell 7f015a52f6a6
  cleaner:rcb_score            runs=3   mean=0.505  cell 6903bda1a3e0
  cleaner:rda                  runs=3   mean=0.493  cell 83227380db90
  cleaner:roboaudit            runs=3   mean=0.520  cell 17b6ce60352f
  cleaner:robometer_filter     runs=3   mean=0.493  cell f4c401dca28a
  cleaner:length_heuristic vs placebo [D-026]: diff=+0.047 SE=0.030 df=7 p_holm=1 not significant   (Welch secondary p_holm=0.679)
  cleaner:robometer_filter vs placebo [D-026]: diff=+0.009 SE=0.030 df=7 p_holm=1 not significant   (Welch secondary p_holm=1)
  cleaner:rda vs placebo [D-026]: diff=+0.009 SE=0.030 df=7 p_holm=1 not significant   (Welch secondary p_holm=1)
  cleaner:roboaudit vs placebo [D-026]: diff=+0.035 SE=0.030 df=7 p_holm=1 not significant   (Welch secondary p_holm=1)
  cleaner:kinema vs placebo [D-026]: diff=+0.032 SE=0.030 df=7 p_holm=1 not significant   (Welch secondary p_holm=1)
  cleaner:deminf vs placebo [D-026]: diff=+0.077 SE=0.030 df=7 p_holm=0.341 not significant   (Welch secondary p_holm=1)
  cleaner:lerobot_doctor vs placebo [D-026]: diff=-0.010 SE=0.030 df=7 p_holm=1 not significant   (Welch secondary p_holm=1)
  cleaner:demo_score vs placebo [D-026]: diff=+0.000 SE=0.030 df=7 p_holm=1 not significant   (Welch secondary p_holm=1)
  cleaner:rcb_score vs placebo [D-026]: diff=+0.020 SE=0.030 df=7 p_holm=1 not significant   (Welch secondary p_holm=1)
  [ref] oracle vs placebo: diff=+0.305 p=1.96e-05 SIGNIFICANT
  [ref] full vs placebo: diff=+0.037 p=0.355 not significant
  s_sub=0.000 (truncated) s_seed=0.061 K=8 n_p=3 n_c=3  MDE (80% power): 0.151
task aloha_transfer_cube full data (weighting):
  full                         runs=3   mean=0.522  cell 5c055b8f910e
  weighting:rabc               runs=3   mean=0.465  cell a03b0f077b04
  weight_placebo:rabc          runs=24  mean=0.511  cell 167857559e44
  weighting:rabc vs placebo [D-026]: diff=-0.046 SE=0.045 df=7 p_holm=0.338 not significant   (Welch secondary p_holm=0.716)
  [ref] full vs placebo: diff=+0.010 p=0.861 not significant
  s_sub=0.000 (truncated) s_seed=0.094 K=8 n_p=3 n_c=3  MDE (80% power): 0.147
wrote $SCRATCHPAD/e2e_final/res_a/report.md, $SCRATCHPAD/e2e_final/res_a/leaderboard.json
===== Task b: configs/grids/pusht_diffusion_v0.yaml
length_heuristic v1 [selection] budget 0.5: 25 episodes; computed in 0.00s, GPU-h 0.000, rollouts 0, key 07a71b41887d
lerobot_doctor v1 [selection] budget 0.5: 25 episodes; computed in 0.07s, GPU-h 0.000, rollouts 0, key 6aac56c65d43
kinema v1 [selection] budget 0.5: 25 episodes; computed in 0.18s, GPU-h 0.000, rollouts 0, key 877df2644cc9
roboaudit v1 [selection] budget 0.5: 25 episodes; computed in 0.53s, GPU-h 0.000, rollouts 0, key 549d54416c90
rda v1 [selection] budget 0.5: 25 episodes; computed in 0.26s, GPU-h 0.000, rollouts 0, key 5b188f298999
robometer_filter v1 [selection] budget 0.5: 25 episodes; computed in 0.00s, GPU-h 0.000, rollouts 0, key 5b2706109dfd
rcb_score v1 [selection] budget 0.5: 25 episodes; computed in 0.01s, GPU-h 0.000, rollouts 0, key 06c8c0c6015a
demo_score v1 [selection] budget 0.5: 25 episodes; computed in 4.01s, GPU-h 0.000, rollouts 100, key 7b7c36ca7f66
deminf v1 [selection] budget 0.5: 25 episodes; computed in 283.33s, GPU-h 0.000, rollouts 0, key ed6a35bfc969
selections -> $SCRATCHPAD/e2e_final/sel_b
57 runs -> $SCRATCHPAD/e2e_final/res_b
done=57 skipped_existing=0 skipped_locked=0 reclaimed_stale_locks=0
site: $SCRATCHPAD/e2e_final/site_b/index.html
*** FAKE RESULTS (synthetic backend) ***
task pusht_diffusion budget 0.5 (selection):
  full                         runs=3   mean=0.555  cell c870d3f09d6b
  random                       runs=24  mean=0.515  cell a435f8131f00
  oracle                       runs=3   mean=0.800  cell df0fb959c41b
  cleaner:deminf               runs=3   mean=0.470  cell 50bb4a05fd9c
  cleaner:demo_score           runs=3   mean=0.477  cell 209ab554b614
  cleaner:kinema               runs=3   mean=0.462  cell 71e34dadda29
  cleaner:length_heuristic     runs=3   mean=0.500  cell fc964e0d8e86
  cleaner:lerobot_doctor       runs=3   mean=0.477  cell dfff6c3fa799
  cleaner:rcb_score            runs=3   mean=0.553  cell 9dd3daef149b
  cleaner:rda                  runs=3   mean=0.467  cell f6fc2c7180b6
  cleaner:roboaudit            runs=3   mean=0.518  cell 4d49063723fc
  cleaner:robometer_filter     runs=3   mean=0.500  cell 1ba47d9b1ded
  cleaner:roboaudit vs placebo [D-026]: diff=+0.003 SE=0.044 df=7 p_holm=1 not significant   (Welch secondary p_holm=1)
  cleaner:kinema vs placebo [D-026]: diff=-0.054 SE=0.044 df=7 p_holm=1 not significant   (Welch secondary p_holm=0.0765)
  cleaner:deminf vs placebo [D-026]: diff=-0.045 SE=0.044 df=7 p_holm=1 not significant   (Welch secondary p_holm=1)
  cleaner:rda vs placebo [D-026]: diff=-0.049 SE=0.044 df=7 p_holm=1 not significant   (Welch secondary p_holm=1)
  cleaner:rcb_score vs placebo [D-026]: diff=+0.038 SE=0.044 df=7 p_holm=1 not significant   (Welch secondary p_holm=1)
  cleaner:lerobot_doctor vs placebo [D-026]: diff=-0.039 SE=0.044 df=7 p_holm=1 not significant   (Welch secondary p_holm=0.873)
  cleaner:length_heuristic vs placebo [D-026]: diff=-0.015 SE=0.044 df=7 p_holm=1 not significant   (Welch secondary p_holm=1)
  cleaner:demo_score vs placebo [D-026]: diff=-0.039 SE=0.044 df=7 p_holm=1 not significant   (Welch secondary p_holm=1)
  cleaner:robometer_filter vs placebo [D-026]: diff=-0.015 SE=0.044 df=7 p_holm=1 not significant   (Welch secondary p_holm=1)
  [ref] oracle vs placebo: diff=+0.285 p=0.000332 SIGNIFICANT
  [ref] full vs placebo: diff=+0.040 p=0.391 not significant
  s_sub=0.005 s_seed=0.071 K=8 n_p=3 n_c=3  MDE (80% power): 0.219
wrote $SCRATCHPAD/e2e_final/res_b/report.md, $SCRATCHPAD/e2e_final/res_b/leaderboard.json
```

```text
== reproduce, Task A (length_heuristic cell, then the RA-BC weighting cell)
config configs/grids/task_a_v1.yaml: sha256 25c845c26226 ok
config $SCRATCHPAD/e2e_final/fake_a.yaml: sha256 05f77128b8cb ok
selection cache keys: f4b64547c6c6
commands:
  git checkout 20ebbd65d14ad6ac02d4d0c950cc5448ee577a6b   # NOTE: original tree was dirty
  robocurate prepare configs/grids/task_a_v1.yaml --backend fake --selections-dir <SELECTIONS>
  robocurate run configs/grids/task_a_v1.yaml --backend fake --fake-params $SCRATCHPAD/e2e_final/fake_a.yaml --results-dir $SCRATCHPAD/e2e_final/res_a --selections-dir $SCRATCHPAD/e2e_final/sel_a
re-executed: MATCH 3/3

config configs/grids/task_a_v1.yaml: sha256 25c845c26226 ok
config $SCRATCHPAD/e2e_final/fake_a.yaml: sha256 05f77128b8cb ok
selection cache keys: cc2aad47c17a
commands:
  git checkout 20ebbd65d14ad6ac02d4d0c950cc5448ee577a6b   # NOTE: original tree was dirty
  robocurate prepare configs/grids/task_a_v1.yaml --backend fake --selections-dir <SELECTIONS>
  robocurate run configs/grids/task_a_v1.yaml --backend fake --fake-params $SCRATCHPAD/e2e_final/fake_a.yaml --results-dir $SCRATCHPAD/e2e_final/res_a --selections-dir $SCRATCHPAD/e2e_final/sel_a
re-executed: MATCH 3/3
== reproduce, Task B (deminf cell)
cell 50bb4a05fd9c: task pusht_diffusion budget 0.5 condition {'kind': 'cleaner', 'name': 'deminf', 'version': '1'} (3 runs, kind fake)
re-executed: MATCH 3/3
```

## Packaging and Space prep (overnight 2, item 10) — nothing published, nothing deployed

- **PyPI names** (JSON API, 2026-11-19): `https://pypi.org/pypi/robocurate-bench/json` -> 404 and
  `https://pypi.org/pypi/robocurate/json` -> 404: **both free**. Nothing uploaded.
- **Build** (throwaway venv in scratch: build 1.6.1, twine 7.0.0; build isolation pulled setuptools 84.2.1,
  wheel 0.48.0): `robocurate_bench-0.0.1-py3-none-any.whl` and `robocurate_bench-0.0.1.tar.gz`, version 0.0.1;
  `twine check`: **PASSED** for both.
  - Wheel: only `robocurate/` + dist-info (57 package files).
  - sdist: originally also shipped `tests/` (a setuptools default); a new `MANIFEST.in` prunes tests, examples,
    scripts, configs, docs, results, submissions and space, so it now contains src/robocurate, README,
    pyproject, setup.cfg, PKG-INFO and MANIFEST.in.
  - Warnings (not changed, decision for Vivek): `project.license` as a TOML table is deprecated (setuptools wants
    an SPDX string, setuptools >= 77; deadline 2027-02-18); there is no LICENSE file in the repo.
- **Space** (`space/`): a static Space. Front-matter keys were checked against the Spaces configuration reference,
  read from GitHub (huggingface/hub-docs@37ae8ca8 `docs/hub/spaces-config-reference.md`,
  `docs/hub/spaces-sdks-static.md`) because huggingface.co itself failed TLS from this network.
  - Keys used: title, emoji, colorFrom/colorTo (documented colour list), sdk: static, app_file: index.html,
    pinned, short_description, tags. `license` is not in that reference, so it was left out.
  - `space/index.html` is a placeholder ("No results yet").
- **`robocurate report --site space/`**: recognizes a Space (README front matter), validates the keys, keeps the
  README, writes index.html + leaderboard.json, and refuses FAKE results (`--allow-fake-site` = local preview only).
- Tests: `tests/test_space.py`, 3 passed.

## References (overnight 2, item 8)

Every citation was checked on 2026-11-19 against:
- the arXiv API (export.arxiv.org: title, full author list, version, comments);
- the venue page (roboticsproceedings.org, iclr.cc);
- Crossref (DOI);
- PyPI JSON (checkers);
- the GitHub API (code repos and licenses).

`docs/references.bib` (14 entries) and the README credits were written from that data only.

| item | verified |
|---|---|
| CuraEval | **exists**: arXiv 2610.38221v1, "CuraEval: Evaluating Demonstration Curation on Mixed-Skill Robot Data", Jiuyi Xu, Meida Chen, Yang Ye, Yangming Shi, submitted 2026-10-28, CoRL 2026 Workshop "Oops, I Erred" (arXiv comment); code github.com/jiuyixu25/CuraEval (MIT). The earlier README note "no paper found" was wrong and was replaced. Nothing in the repo attributed claims to it. The README now says, in our words, what its abstract says: it compares curation with size-matched random subsets and full data on mixed-skill robomimic (Diffusion Policy, BC-RNN), and apparent gains shrink when checkpoint reporting, rollout count and eval seeds change together. |
| CUPID | arXiv 2506.19121v2, 8 authors (Agia ... Bohg), CoRL 2025 (arXiv comment); code agiachris/cupid (MIT) |
| DemInf | arXiv 2502.08623v3, 10 authors (Hejna ... Sadigh), RSS 2025 (arXiv comment); code jhejna/demonstration-information (MIT) |
| QoQ | arXiv 2603.09056v1, 7 authors (Lee ... Lee), "Accepted to ICRA 2026" (arXiv comment); **official code: TODO unverified** (none found) |
| Demo-SCORE | arXiv 2503.03707v2, Chen, Lessing, Liu, Finn; RSS XXI 2025, DOI 10.15607/RSS.2025.XXI.071 (proceedings page); code alessing/demo-score (no license) |
| DataMIL | arXiv 2505.09603v2, 6 authors (Dass ... Martín-Martín); ICLR 2026 (iclr.cc poster 10011019); code UT-Austin-RobIn/datamil (MIT) |
| LeRobot | arXiv 2602.22818v1, 17 authors (Cadene et al.), ICLR 2026 (iclr.cc poster 10010831) |
| SARM (RA-BC) | arXiv 2509.25358v4, 6 authors (Chen ... Wu); no venue listed |
| Robometer | arXiv 2603.02115v2, 17 authors (Liang et al.); no venue listed |
| KSG | Kraskov, Stögbauer, Grassberger, Phys. Rev. E 69, 066138 (2004), DOI 10.1103/PhysRevE.69.066138 (Crossref) |
| checkers | lerobot-doctor 0.2.0 Apache-2.0; kinema 0.1.0 Apache-2.0 (PyPI latest 0.1.1); roboaudit 0.3.1 MIT; robot-data-audit 0.12.5 MIT (= liesliy/rda @47c69459) |

Unverified, so kept out of the bib: QoQ official code.

## Launch kit (overnight 2, item 6) — built and dry-run on CPU; NOT launched, no ssh

Files:
- `scripts/m0_pipeline.sh` (bash guard: env.sh sourced, D-027 scratch, tmux, CUDA_VISIBLE_DEVICES, clean tree; then
  `python -m robocurate.launch.m0`) and `src/robocurate/launch/m0.py`, stages a-f as specified.
- `scripts/gpu_phase_rollouts.sh` -> `robocurate.launch.rollouts`.
- `scripts/prepare_gpu_scores.sh` -> `robocurate prepare --only <GPU entrants>` (new `--only` flag).
- `tests/test_gpu.py` (marker gpu: seed determinism, eval batch invariance; run by stage c only).
- `configs/grids/task_a_v1.yaml` (K = 8, every enabled entrant, RA-BC with 8 permutations).
- `configs/fake/m0_dryrun.yaml`.
- `docs/runbook_gpu.md`.

Sources:
- LeRobot defaults read from `TrainPipelineConfig`: steps 100,000 (configs/train.py:111), batch 8 (:102),
  num_workers 4 (:101).
- Train-log metrics `updt_s` / `data_s`: scripts/lerobot_train.py:568-569, rendered by utils/logging_utils.py:63-65.
- `cudnn_deterministic` exists (configs/train.py:99, lerobot_train.py:287-291), but is not set (no per-method
  change).

Supporting changes:
- Calibration configs gain `batch_size`, `eval_batch_size` and `num_workers` (written by stage d).
- The local backend prefers them for calibration plans.

Tests: `tests/test_launch.py`, 13 passed. They cover:
- startup refusals, including env.sh sourced after the lerobot import;
- the 72 h give-up (432 polls of 10 min);
- b2 doubles only num_workers, at most twice;
- eval-batch choice under 12 GB;
- the S cap, and the exit below 25%;
- the YAML write-back keeps comments and validates;
- cleanup keeps the final checkpoint and the rollout checkpoints;
- stage e: fail twice -> skip, 3 skipped -> stop, the GPU-h cap, the disk guard, the 72 h run cap;
- the power table and proposal;
- the full dry run via the shell script (HEAD unchanged, the real-run guard refuses).

Dry-run outputs:
- `--task a`: stages a-f pass, as in the log below.
- `--task b`: stages a-f pass, done = 11.
- Resume: 0 runs to do, 11 already done.
- Real-run guard: refuses (D-027).
- Rollouts (fake): scripted_replay 10 episodes, seeds 599990-599999; policy_rollouts 100 episodes, seeds
  599890-599989; disjoint, offset 10.
- Rollouts (local): refuses with the list of missing pieces.
- prepare_gpu_scores (fake): rabc, robometer_filter and rcb_score prepared.

```text
2026-11-19T18:44:43Z start task a backend fake cal $TMP/state_a/m0_act_transfer_cube_human.yaml state $TMP/state_a
2026-11-19T18:44:43Z disk: {'scratch': '$TMP/scratch', 'free_gb': 219.757555712, 'used_by_us_gb': 0.0, 'cap_gb': 200.0, 'quota': ''}
2026-11-19T18:44:43Z [a] GPU busy (fake: pid 4242 (otheruser) uses 27556 MB > 2048 MB); next poll in 10 min
2026-11-19T18:44:43Z [a] GPU busy (fake: pid 4242 (otheruser) uses 27556 MB > 2048 MB); next poll in 10 min
2026-11-19T18:44:43Z [a] GPU free after 0.33 h
2026-11-19T18:44:43Z [b] smoke: {'step_s': 0.2, 'data_frac': 0.45, 'gpu_util': 35.0, 'peak_mem_gb': 9.5, 'eval_s': 40.0, 'num_workers': 4, 'checkpoint': 'fake://smoke'}
2026-11-19T18:44:43Z [b2] I/O-bound (util 35% < 50%, data 45% > 30%); retry with num_workers=8
2026-11-19T18:44:43Z [b2] smoke: {'step_s': 0.12, 'data_frac': 0.08, 'gpu_util': 82.0, 'peak_mem_gb': 9.5, 'eval_s': 40.0, 'num_workers': 8, 'checkpoint': 'fake://smoke'}
2026-11-19T18:44:43Z [c] GPU determinism / batch-invariance tests: PASS: fake: GPU tests not run (no GPU in the dry run)
2026-11-19T18:44:43Z [d] eval timings (50 eps): {5: (300.0, 3.0), 10: (170.0, 5.0), 25: (95.0, 9.0), 50: (80.0, 14.0)}; eval batch 25; steps {'default': 100000, 'cap': 64708, 'S': 64700, 'capped': True, 'frac': 0.647, 'per_run_h': 2.499722222222222}; wrote {'steps': 64700, 'intermediate_save_freq': 6470, 'eval_batch_size': 25, 'batch_size': 8, 'num_workers': 8} -> $TMP/state_a/m0_act_transfer_cube_human.yaml
2026-11-19T18:44:44Z [e] 11 runs to do (0 already done)
2026-11-19T18:44:44Z [a] GPU free after 0.00 h
2026-11-19T18:44:44Z [done]    8477debc9a90bc89  full b=1.0 seed=1000
2026-11-19T18:44:44Z [e] (dry run, not executed) git -C /Users/vivek/Developer/CODES/RoboCurate-Bench add $TMP/state_a/results/8477debc9a90bc89.json $TMP/state_a/PROGRESS_dryrun.md ; git -C /Users/viv ...
2026-11-19T18:44:44Z [e] packing enabled: solo full-data run used 38% GPU, 6.0 GB
2026-11-19T18:44:44Z [a] GPU free after 0.00 h
2026-11-19T18:44:44Z [done]    fea60cfb44a17d89  full b=1.0 seed=1002
2026-11-19T18:44:44Z [done]    26b69c73d1b61c64  full b=1.0 seed=1001
2026-11-19T18:44:44Z [e] (dry run, not executed) git -C /Users/vivek/Developer/CODES/RoboCurate-Bench add $TMP/state_a/results/26b69c73d1b61c64.json $TMP/state_a/PROGRESS_dryrun.md ; git -C /Users/viv ...
2026-11-19T18:44:44Z [e] (dry run, not executed) git -C /Users/vivek/Developer/CODES/RoboCurate-Bench add $TMP/state_a/results/fea60cfb44a17d89.json $TMP/state_a/PROGRESS_dryrun.md ; git -C /Users/viv ...
2026-11-19T18:44:44Z [a] GPU free after 0.00 h
2026-11-19T18:44:44Z [done]    e6012b9e0289262c  random b=0.5 seed=1000
2026-11-19T18:44:44Z [done]    fd4392ae2fd204ab  random b=0.5 seed=1000
2026-11-19T18:44:44Z [e] (dry run, not executed) git -C /Users/vivek/Developer/CODES/RoboCurate-Bench add $TMP/state_a/results/e6012b9e0289262c.json $TMP/state_a/PROGRESS_dryrun.md ; git -C /Users/viv ...
2026-11-19T18:44:44Z [e] (dry run, not executed) git -C /Users/vivek/Developer/CODES/RoboCurate-Bench add $TMP/state_a/results/fd4392ae2fd204ab.json $TMP/state_a/PROGRESS_dryrun.md ; git -C /Users/viv ...
2026-11-19T18:44:44Z [a] GPU free after 0.00 h
2026-11-19T18:44:44Z [done]    ee9647313527e7fc  random b=0.5 seed=1000
2026-11-19T18:44:44Z [done]    c3cb13b83535cbc7  random b=0.5 seed=1000
2026-11-19T18:44:44Z [e] (dry run, not executed) git -C /Users/vivek/Developer/CODES/RoboCurate-Bench add $TMP/state_a/results/c3cb13b83535cbc7.json $TMP/state_a/PROGRESS_dryrun.md ; git -C /Users/viv ...
2026-11-19T18:44:44Z [e] (dry run, not executed) git -C /Users/vivek/Developer/CODES/RoboCurate-Bench add $TMP/state_a/results/ee9647313527e7fc.json $TMP/state_a/PROGRESS_dryrun.md ; git -C /Users/viv ...
2026-11-19T18:44:44Z [a] GPU free after 0.00 h
2026-11-19T18:44:44Z [done]    88a3641885d6824f  random b=0.5 seed=1001
2026-11-19T18:44:44Z [done]    77710a3deb345cf2  random b=0.5 seed=1001
2026-11-19T18:44:44Z [e] (dry run, not executed) git -C /Users/vivek/Developer/CODES/RoboCurate-Bench add $TMP/state_a/results/77710a3deb345cf2.json $TMP/state_a/PROGRESS_dryrun.md ; git -C /Users/viv ...
2026-11-19T18:44:44Z [e] (dry run, not executed) git -C /Users/vivek/Developer/CODES/RoboCurate-Bench add $TMP/state_a/results/88a3641885d6824f.json $TMP/state_a/PROGRESS_dryrun.md ; git -C /Users/viv ...
2026-11-19T18:44:44Z [a] GPU free after 0.00 h
2026-11-19T18:44:44Z [done]    440ef7136b164f37  random b=0.5 seed=1001
2026-11-19T18:44:44Z [done]    8c2105eb402e0214  random b=0.5 seed=1001
2026-11-19T18:44:44Z [e] (dry run, not executed) git -C /Users/vivek/Developer/CODES/RoboCurate-Bench add $TMP/state_a/results/8c2105eb402e0214.json $TMP/state_a/PROGRESS_dryrun.md ; git -C /Users/viv ...
2026-11-19T18:44:44Z [e] (dry run, not executed) git -C /Users/vivek/Developer/CODES/RoboCurate-Bench add $TMP/state_a/results/440ef7136b164f37.json $TMP/state_a/PROGRESS_dryrun.md ; git -C /Users/viv ...
...
== resume Task A (stages e,f)
2026-11-19T18:45:13Z [e] 0 runs to do (11 already done)
2026-11-19T18:45:13Z [e] done=0 skipped=0 GPU-h=0.00 stop=None
2026-11-19T18:45:13Z [f] analysis written to $TMP/state_a/m0_summary.md
== Task B full dry run
2026-11-19T18:45:13Z [a] GPU free after 0.33 h
2026-11-19T18:45:14Z [b2] I/O-bound (util 35% < 50%, data 45% > 30%); retry with num_workers=8
2026-11-19T18:45:14Z [b2] smoke: {'step_s': 0.12, 'data_frac': 0.08, 'gpu_util': 82.0, 'peak_mem_gb': 9.5, 'eval_s': 40.0, 'num_workers': 8, 'checkpoint': 'fake://smoke'}
2026-11-19T18:45:14Z [c] GPU determinism / batch-invariance tests: PASS: fake: GPU tests not run (no GPU in the dry run)
2026-11-19T18:45:14Z [d] eval timings (50 eps): {5: (300.0, 3.0), 10: (170.0, 5.0), 25: (95.0, 9.0), 50: (80.0, 14.0)}; eval batch 25; steps {'default': 100000, 'cap': 64708, 'S': 64700, 'capped': True, 'frac': 0.647, 'per_run_h': 2.499722222222222}; wrote {'s
2026-11-19T18:45:14Z [e] 11 runs to do (0 already done)
2026-11-19T18:45:14Z [a] GPU free after 0.00 h
2026-11-19T18:45:14Z [e] packing enabled: solo full-data run used 38% GPU, 6.0 GB
2026-11-19T18:45:14Z [a] GPU free after 0.00 h
2026-11-19T18:45:14Z [a] GPU free after 0.00 h
2026-11-19T18:45:14Z [a] GPU free after 0.00 h
2026-11-19T18:45:14Z [a] GPU free after 0.00 h
2026-11-19T18:45:14Z [a] GPU free after 0.00 h
2026-11-19T18:45:14Z [e] done=11 skipped=0 GPU-h=0.00 stop=None
2026-11-19T18:45:14Z [f] analysis written to $TMP/state_b/m0_summary.md
2026-11-19T18:45:14Z finished
== real-run guard
m0_pipeline: ROBOCURATE_SCRATCH must be /share/datasets/robocurate (D-027), got $TMP/scratch
== rollouts (fake)
scripted_replay 10 [599990, 599999] 1.0 0
policy_rollouts 100 [599890, 599989] 0.74 10
== rollouts (local refuses)
gpu_phase_rollouts: local backend not built yet. Missing: LeRobot checkpoint -> obs/action adapter recording camera frames (rollout writer stores state and action only; ACT/Diffusion mixtures need images); a scripted transfer-cube policy (none in gym-aloha 0.1.5 or lerobot 0.6.1)
== prepare_gpu_scores (fake)
rabc v1 [weighting] budget 1.0: progress + 8 D-028 placebo progress parquets; computed in 0.02s, GPU-h 0.000, rollouts 0, key cc2aad47c17a
robometer_filter v1 [selection] budget 0.5: 25 episodes; computed in 0.00s, GPU-h 0.000, rollouts 0, key 8f3db9f4b352
rcb_score v1 [selection] budget 0.5: 25 episodes; computed in 0.00s, GPU-h 0.000, rollouts 0, key 07ef0d428b25
selections -> $TMP/sel

```

Stage f output of the Task A dry run (FAKE numbers; every GPU-h is 0 because the fake backend takes no time):

### M0 morning summary: task a (m0_act_transfer_cube_human)

- dry run (fake): True
- num_workers: None
- autoconf: {'S': None, 'per_run_h': None}
- grid: done 0, skipped 0, GPU-h 0.00, stop: completed
- s_seed 0.058 (95% CI 0.037-0.127), s_sub 0.000 (truncated) (approx. 95% CI 0.000-0.124)

| n | K | R | runs | MDE (80%) | power at 15 pp | GPU-h |
|---|---|---|---|---|---|---|
| 3 | 8 | 1 | 84 | 0.178 | 0.62 | 0.0 |
| 3 | 8 | 2 | 168 | 0.105 | 0.99 | 0.0 |
| 3 | 8 | 3 | 252 | 0.081 | 1.00 | 0.0 |
| 3 | 12 | 1 | 108 | 0.153 | 0.78 | 0.0 |
| 3 | 12 | 2 | 216 | 0.097 | 1.00 | 0.0 |
| 3 | 12 | 3 | 324 | 0.077 | 1.00 | 0.0 |
| 5 | 8 | 1 | 140 | 0.138 | 0.87 | 0.0 |
| 5 | 8 | 2 | 280 | 0.081 | 1.00 | 0.0 |
| 5 | 8 | 3 | 420 | 0.063 | 1.00 | 0.0 |
| 5 | 12 | 1 | 180 | 0.118 | 0.96 | 0.0 |
| 5 | 12 | 2 | 360 | 0.075 | 1.00 | 0.0 |
| 5 | 12 | 3 | 540 | 0.060 | 1.00 | 0.0 |

Proposed (not adopted): n=3 K=8 R=2, MDE 0.105, 0.0 GPU-h, meets 12 pp: True.
- step curve (full data, mean over seeds): {}
- cost: {'per_run_h_mean': 1.8469613007824832e-07, 'per_run_h_max': 2.586841583251953e-07, 'total_run_h': 2.0316574308607315e-06, 'peak_gpu_mem_mb_max': 0}; disk 0.00 GB

Gaps found while building the kit (GPU-phase prerequisites, not built):
1. `robocurate prepare --backend local`, which needs the mixture, the Robometer weights and the reference checkpoint.
2. A LeRobot checkpoint -> obs/action adapter that records camera frames, for the policy-rollout source.
3. A scripted transfer-cube policy.
4. lerobot[pusht] and diffusers in the lock (Task B).

Conflicts that need decisions:
- D-027 ("only final checkpoints kept") vs D-031 (rollouts from 10/30/60% checkpoints). The kit keeps those three
  checkpoints of the seed-1000 full-data run only.
- Diffusion inference is stochastic, so stage c's batch-invariance test may fail for Task B.

## Task B setup (overnight 2, item 4, D-030) — all three checks PASS: Task B = PushT + Diffusion Policy

CPU only (CUDA_VISIBLE_DEVICES="", MPS fallback off, `--policy.device=cpu`). The checks need lerobot's own `pusht`
extra (gym-pusht >=0.1.5,<0.2.0, pymunk >=6.6,<7; METADATA:260-262) and, for Diffusion Policy, diffusers
>=0.38,<0.40 (METADATA:92), none of them installed or locked. To keep the rcb env and `requirements.lock` unchanged,
they were installed into a throwaway venv layered on rcb (`$ROBOCURATE_SCRATCH/venvs/taskb`,
`--system-site-packages`): gym-pusht 0.1.8, pymunk 6.11.1, diffusers 0.39.0 (+ pygame 2.6.1, shapely 2.2.0,
opencv-python 4.14.0.94, cffi, pycparser, regex, lazy-importer, importlib_metadata), after a dry run. rcb still has
no gym_pusht. Adding these to the lock is a decision for Vivek (needed on hokkaido for the Task B GPU phase).

| check | how | result |
|---|---|---|
| lerobot/pusht loads without conversion | `LeRobotDataset("lerobot/pusht", revision=7628202a…)` (datasets/lerobot_dataset.py:47-61), item 0 decoded on CPU | **pass**: v3.0, 206 episodes, 25650 frames, fps 10; image 3x96x96, state 2, action 2 (7.7 MB download) |
| CPU reset/render | `make_env(make_env_config("pusht"), n_envs=1)` (envs/factory.py:26-34, 58-64; PushtEnv envs/configs.py:191-215), reset(seed=[300000]), render(), one step | **pass**: SyncVectorEnv; obs agent_pos (1, 2), pixels (1, 96, 96, 3); render (384, 384, 3) |
| runnable through lerobot-eval | our `build_train_cmd` (policy diffusion, 2 steps, batch 2, cpu) -> `lerobot.scripts.lerobot_train`; our `build_eval_cmd` (pusht, PushT-v0, 1 episode, seed 300000 = calibration block, cpu, + `--env.episode_length=16`) -> `lerobot.scripts.lerobot_eval`; `parse_eval_info` | **pass**: train 9.4 s, eval 8.2 s, per-episode success [False] (a 2-step policy; only runnability is checked) |

Configs: `configs/tasks/pusht_diffusion.yaml` (steps / per_run_gpu_h / batch sizes TBD),
`configs/mixtures/pusht_diffusion_v1.yaml` (proposal: all 206 human demos + 100 policy rollouts, GPU phase; pauses
at rate 0.50, 6-12 frames; duplicates rate 0), `configs/grids/pusht_diffusion_v0.yaml` (budget 0.5, K = 8, full /
random / oracle / 9 enabled selection entrants incl. the length baseline; n = protocol train_seeds TBD),
`configs/calibration/pusht_diffusion_m0.yaml` (full x 3 seeds + K = 4 x 2 seeds, calibration seeds).
**No weighting track for Task B:** RA-BC needs `policy.config.chunk_size` (utils/sample_weighting.py:150-158);
DiffusionConfig has horizon / n_action_steps instead.

Infrastructure added for the M0 design (both tasks): `CalibrationConfig.random_subsets` {budget, n_subsets,
train_seeds} and per-unit train seeds in the planner (`Unit.train_seeds`), so M0 = full x [1000, 1001, 1002] +
4 subsets (seeds 2000-2003) x [1000, 1001] = 11 runs per task; Task A's M0 config gained the same block (it had only
the full-data cells). `num_workers` (D-027) on task and calibration configs -> `--num_workers` (configs/train.py:101).

Tests (`tests/test_task_b.py`): configs load; grid lists every enabled selection entrant; diffusion train + PushT
eval flags exist in the installed dataclasses; RA-BC refuses diffusion; PushT metadata loads (integration); CPU
env reset/render (skipped without gym-pusht; passes in the venv); fake end-to-end prepare -> run -> report on the
Task B grid (slow, 4 min: 57 runs). Result: 6 passed + 1 skipped (rcb); env test 2 passed (venv).

## Task A mixture recipe v1 (overnight 2, item 5, D-031)

- `configs/mixtures/task_a_v1.yaml`: 40 scripted + 50 human (CPU-buildable) + deferred 10 scripted replay-mode
  (5 jitter, 5 failed grasp) + 100 policy rollouts (4 checkpoints x 25) = 200. Pauses at rate 0.50 (median interior
  rate of 0.06/0.50/0.90/0.30/0.83), 31-60 frames (range of per-dataset median interior segment 0.62-1.20 s at 50 fps);
  duplicates rate 0 (0 exact / 0 near in 331 episodes); no wrong_task (ACT ignores it); recipe seed 31 shuffles order.
- Recipe schema: `defects.<kind>.rate` (exactly one of n_episodes / rate; round half up), `deferred_sources`
  (validated: kind policy | scripted_replay, generated_in gpu_phase, parts sum to n_episodes, known perturbations).
- **Scripted transfer-cube policy: none installed.** gym-aloha 0.1.5 ships only the end-effector (mocap) task
  (`gym_aloha/tasks/sim_end_effector.py:139 TransferCubeEndEffectorTask`; `:123` comment "used in scripted policy")
  and no policy; lerobot 0.6.1 has none (grep PickAndTransferPolicy/scripted_policy: no hits). So the replay-mode
  path was implemented and tested on the toybed, and the real generation is deferred to the GPU phase:
  `replay_policy_sources` (one PolicySource per episode; jitter sigma drawn from the episode's curation seed),
  `deferred_seed_offset` (the two deferred sources never share curation seeds), `collect_policy_episodes(...,
  seed_offset)`, `write_policy_dataset(..., source_label)`. Test `test_replay_mode_generation_on_toybed`:
  observations follow executed actions, gripper dim forced, labels (source scripted, defects, tier bad, success)
  and LeRobot-loadable.
- **Intensities from data** (scripted dataset @c5467ba9 actions, parquet only, CPU): whole-episode Gaussian jitter
  with sigma 0.173 puts the median hf_power_share of the 50 scripted episodes at 0.10 (community flag) and sigma
  0.726 at 0.406 (p95 of kmg0620, the only community dataset with jitter); per-episode sigma uniform in
  [0.173, 0.726]. Clean scripted share p50 1.05e-3. These sigmas are large in joint-angle terms (rad); the HF share
  is a relative measure (noise power vs motion power), so matching community levels on smooth scripted motion
  needs strong noise. Failed grasp: right gripper (dim 13) forced to 1.0 (open, its max) from frame 135 (where the
  scripted right gripper starts closing in all 50 episodes; it crosses 0.5 at frame 152) to the end.

- **CPU part built as a LeRobot dataset** after B-007 cleared (19:20Z):
  - `build_mixture(configs/mixtures/task_a_v1.yaml)` -> `$ROBOCURATE_SCRATCH/datasets/robocurate/task_a_v1_cpu`:
    90 episodes, 38,085 frames, 140 MB, 301 s on CPU, video re-encoded.
  - It loads with `LeRobotDataset` (observation.images.top, observation.state).
  - The labels sidecar sits beside the root, not inside it: 45 paused (26 scripted, 19 human), 45 clean.
  - `robocurate validate-defects` on the built dataset gives exactly the parquet-level numbers below: interior
    pause rate 0.50, interior pause p50 0.94 s, jitter 0, 0 exact / 2 near duplicates, HF share p50 8.9e-4.
- **validate-defects on the CPU-buildable part** (`scripts/diagnostics/task_a_v1_validate.py`; offline HF cache,
  actions/state/timestamps only). The video build of the 90 episodes is blocked tonight: huggingface.co presents a
  self-signed certificate chain from this network (TLS not bypassed), and the scripted source is cached as parquet
  only. So the recipe plan and its post-hoc pauses were applied to the cached parquet episodes, exactly as
  `build_mixture` applies them (`inject_pause` on frames, timestamps regenerated at 50 fps).

  | | n | any pause | interior pause | interior pause s p50 | jitter > 0.10 | HF share p50 | exact dups | near-dup pairs |
  |---|---|---|---|---|---|---|---|---|
  | task_a_v1 CPU part (40 scripted + 50 human; 45 paused) | 90 | 0.50 | 0.50 | 0.94 | 0.00 | 8.9e-4 | 0 | 2 |
  | aloha scripted (source) | 50 | 0.00 | 0.00 | - | 0.00 | 1.1e-3 | 0 | 13 |
  | aloha human (source) | 50 | 0.00 | 0.00 | - | 0.00 | 4.7e-4 | 0 | 0 |
  | community (5 SO-100/101 sets) | 331 | 0.85-1.00 | median 0.50 (0.06-0.90) | medians 0.62-1.20 | 0 in 4 sets, 0.15 in 1 | 9e-6 to 8e-4 | 0 | 0 |

  How it compares:
  - **Matches:** the interior pause rate and pause length are at the community medians; there are no exact
    duplicates; the sources have no natural pauses, so injected pauses do not double-count.
  - **Differs:**
    - No boundary idle. Community data idles at episode start/end in 85-100% of episodes; we do not inject
      this (D-011 lists interior pauses only).
    - The scripted source has 13 near-duplicate pairs by construction; 2 survive in the mixture's 40 scripted
      episodes, while the community has 0.
    - Jitter comes only from the deferred replay-mode episodes.

## CUPID diffusion toybed (overnight 2, item 3, D-029) — FAIL: stays disabled

Timebox 4 h; used ~1 h. CPU only. Nothing about the entrant was tuned; the toybed was fixed before the first CUPID run.

- *Official code read (raw GitHub, read-only).* agiachris/cupid@2941eba9: `modelout_functions.py:79-82` (fresh
  noise, scheduler add_noise), `:116-119` ("square" = mean(pred^2) of the denoiser output), `:128-136` (Q = 1);
  `gradient_computers.py:110-128` (per-sample grads averaged over num_timesteps); `train_trak_diffusion.py:175-182,
  214-221` (timesteps ~ randint(num_train_timesteps), same output for train samples and rollout targets);
  `scripts/train/train_trak.sh:309,311,315-316` (proj_dim 4000, lambda_reg 0.0, loss_fn "square", num_timesteps 64);
  `error_util.py:17-19, 299-330` (sum_of_sum, "net" = successes minus failures). TRAK submodule
  agiachris/trak@ff2fdc84 `trak/score_computers.py:157-166`: `inv(X^T X + lambda I)` in float32, rescaled by its mean
  absolute value.
- *Toybed* (`tests/toybed/diffusion.py`): same 2D reach env; `make_dataset(n_clean=240, n_wrong=60, n_pause=0,
  n_jitter=0, seed=0)` = 300 demos, 4230 frames (N > d = 4000); DDPM with LeRobot's Diffusion defaults
  (configuration_diffusion.py:139-147: 100 train timesteps, squaredcos_cap_v2, epsilon, clip 1.0, 100 inference
  steps); declared toy simplifications: MLP denoiser (23,312 params), 1 obs step, chunk 8 executed open-loop, no EMA.
  Trained 4000 steps, batch 256, AdamW lr 1e-3.
- *Premise holds.* Success over 200 toy seeds (900000+): all demos 0.075 / 0.070 / 0.075; without the wrong mode
  1.000 / 1.000 / 1.000 (train seeds 0/1/2). Test `test_diffusion_toybed_premise` (slow).
- *Entrant.* `cupid.py` gained the native path (used when the reference policy declares `policy_family ==
  "diffusion"`): official "square" output, 64 timesteps, d = 4000, lambda 0, m = 100 rollouts of the diffusion
  policy itself, net + sum_of_sum. Unit test: vmap features equal per-sample autograd
  (`test_cupid_diffusion_square_features_match_autograd`). The rollout backend now calls `policy.reset()` per
  episode (chunked policies).
- *Result (pass rule AUROC >= 0.8 for wrong demos ranked most harmful).* Entrant run: **AUROC 0.52** (kept 47% of
  wrong vs 51% of clean at a 50% budget; 8/100 rollouts succeeded; 13 s). Same config, policy seeds 0/1/2:
  0.514 / 0.518 / 0.518. **FAIL → CUPID stays disabled for all policy families**; no per-family enablement was
  added. `test_sanity_cupid_diffusion` is a strict xfail (slow).
- *Diagnostics only (not adopted; the entrant keeps lambda = 0).* The Gram matrix Phi^T Phi is numerically singular
  (min eigenvalue ~ -3e-5 vs max 7e3) although N > d. TRAK's exact float32 `inv` + mean-abs rescale: 0.482 / 0.500.
  "ddpm" output: 0.512. d = 400: 0.586. 4x data (N = 16,939): 0.470 (but only 1/100 rollouts succeed). Damping:
  lambda = 1: 0.578; 10: 0.714 / 0.779 / 0.724 (seeds 0/1/2); 100: 0.819; 1e6 (H ~ lambda I, plain gradient
  similarity): 1.000. Reading: the "square" features carry the signal; the undamped inverse of a near-singular
  Gram matrix destroys it on this toybed. A damped variant would be a deviation from the published defaults:
  decision for Vivek (it would have to be fixed before any task result and reported as a variant, not as CUPID).
- Scripts: scratchpad `diff_premise.py`, `diff_cupid.py`, `diff_diag.py` (not committed; numbers above).

## Blocked

- **B-008 update (2026-11-25T23:18Z): not reproduced; cleared for the PR #2 merge, root cause not found.** One full
  `pytest -q -m slow` on CPU at `c316eb9` (Mac, `CUDA_VISIBLE_DEVICES=""`, `PYTORCH_ENABLE_MPS_FALLBACK=0`, tmux,
  single process; the recorder tests ran before the Task B end-to-end in collection order) finished in 1439 s:
  23 passed, 1 xfailed, exit 0. `test_task_b_fake_end_to_end` took 331 s, with no stall. If the stall reappears, use the
  original entry below.
- **B-008 (2026-11-20T05:45Z, OPEN) — the full slow suite stalls in the Task B fake end-to-end after the recorder tests.**
  - *Symptom.* In the full slow run, `test_task_b_fake_end_to_end` sat in DemInf's prepare for 77+ min at about
    27% CPU. That step took about 5 min in every earlier run (standalone runs and the first full run).
  - *Context.* The first full slow run, where the recorder perturbation test failed early, completed in 22.5 min.
    After the recorder fix (the perturbation test now runs a full LeRobot rollout on the CPU software renderer), the
    stall appeared.
  - *What passed.* Each affected test passes alone: recorder 4/4, Task B end-to-end 1/1 in 4 min, and the default
    suite.
  - *Hypothesis.* Thread or OpenMP state left behind by the LeRobot rollout or the CGL context, which slows the later
    torch training in DemInf.
  - *Attempt.* A split rerun (recorder tests in their own process) was still running at the budget end (Mac sleep
    suspected) and was stopped.
  - *What would resolve it.* Run `pytest -m slow --deselect tests/test_rollout_recorder.py`, then the recorder
    tests alone. If both are green, consider running the recorder tests in a subprocess.

- **B-007 (2026-11-19T18:35Z; RESOLVED 19:18Z, the Hub is reachable again; integration 4 passed, environment) — huggingface.co unreachable from this Mac: TLS "self-signed
  certificate in certificate chain".**
  - *Symptom.* curl, httpx, huggingface_hub and WebFetch all fail for huggingface.co and cdn-lfs.huggingface.co
    (HTTP 000). PyPI, GitHub and arXiv work. Hub downloads worked earlier tonight (16:58Z, pusht, 7.7 MB).
  - *Effects.* The 2 Hub-dependent integration tests (`test_integration_data.py::test_mixture_reloads_with_lerobot`,
    `::test_subset_stats_come_from_subset_only`) error, and `test_task_b.py::test_pusht_metadata_loads_on_cpu`
    fails. All three passed before the network changed (start-of-night default run, 227 passed). The Task A v1
    CPU-part video build cannot run; it was validated on parquet instead. HF docs were read from GitHub
    (hub-docs) instead.
  - *Not done.* TLS verification was not bypassed. `HF_HUB_OFFLINE=1` does not help (LeRobot's metadata loader
    still needs the snapshot download).
  - *Consequence.* Item 11 is not fully green, so main was **not** fast-forwarded (item 12 rule).
  - *Resolves when:* the Hub is reachable again. Then run `pytest -q -m integration` and, if green, the
    fast-forward.

- **B-006 (2026-11-19T15:10Z; CLOSED by D-027: /share/datasets/robocurate) — no scratch path on hokkaido; Step 2 outcome (c), Step 3 skipped.**
  - *Evidence (read-only).* `ssh hokkaido 'ls -ld /disk /disk/u; ls /disk; ...'`: "ls: cannot access '/disk': No such
    file or directory" (twice). Mounts: `/` = local NVMe `/dev/nvme0n1p2` (1.8 T, 98% used, 52 G free);
    `/share/NFS` (baushare, 104 T, 31 T free); `/share/datasets` (baunas24, 98 T, 42 T free). `$HOME` =
    `/share/NFS/u/vivek`. `id`: uid 1176, group `research`. `/share/projects`, `/share/u`, `/share/data/datasets` do
    not exist on hokkaido; `/share/NFS/projects` exists (`dr-xr-xr-x`, owner uid 1027: not writable for us);
    `/share/datasets` is `drwxrwxr-x root:research` (group-writable; 18 entries, other users' dirs inside).
  - *Wiki* (github.com/thebaulab/onramp.wiki @ ec6b6665, 2026-10-27). Filesystems-on-bau-clusters.md: "On some
    machines there is a local `/disk` directory ... `/disk/u/[username]` for your own personal directories";
    NFS-Storage-Administration.md "Where Should I Put My Files?": temporary/scratch files → `/disk/` (local disk);
    large datasets (>10GB) → `/share/datasets/` ("baunas24 has space; baushare is full"); shared project files →
    `/share/projects/projectname/`. Network-Architecture.md: "Each GPU machine also has local disk at `/disk/`" (not
    true for hokkaido today). Accessing-Clusters.md lists hokkaido as "Shared".
  - *Decision rule.* (a) The wiki's scratch convention is `/disk/u/<user>`, which cannot be followed (no `/disk`).
    (b) `/disk/u` does not exist. → (c): stop Step 2, no directory created, no D-027.
  - *Candidates (not chosen).* (1) Ask the lab admin to provision `/disk` on hokkaido (the wiki convention).
    (2) `/share/datasets/robocurate` on baunas24 (group-writable, the wiki's place for >10 GB data; NFS, so slower
    I/O, and it is the "datasets" share, not scratch). (3) A directory on the local system disk, e.g.
    `/tmp/vivek-robocurate` (fast, but 52 G free on a 98%-full system disk; the wiki says not to write outside
    `/share` and `/disk`). (4) `$HOME` is excluded by CLAUDE.md.

- **B-005 (2026-11-19T15:30Z; CLOSED 2026-11-19 by D-028, option (2)) — the D-025 placebo cannot be trained with LeRobot 0.6.1 as is.**
  - *Closure.* D-028 permutes whole progress curves (normalized-time resampling, no rescale); `prepare` writes
    `perm{i}_progress.parquet` in the entrant's RA-BC schema (index, episode_index, frame_index, progress_sparse;
    rabc.py:101-126) and the local backend passes permutation `subset_index` as `--sample_weighting.progress_path`.
    Tests: golden (rabc vs placebo train cmds differ only in the progress path), LeRobot's own
    `make_sample_weighter` + `RABCWeights` accept every placebo file and give finite, batch-normalized weights.
  - *Fact.* lerobot-train applies per-sample weights only via `--sample_weighting.type` in {rabc, uniform}
    (utils/sample_weighting.py:125-132, no hook for precomputed weights). RA-BC computes weights from a progress
    parquet: delta = progress[t + chunk_size] − progress[t] (last frame near the end, rewards/sarm/rabc.py:237-260),
    then Eq. 8-9 with global stats (rabc.py:262-295). D-025 defines the placebo on WEIGHT curves (permute, resample,
    rescale); an arbitrary resampled weight curve is not in general the RA-BC image of any progress curve (weights
    near episode ends are tied to the last frame's progress), so the placebo cannot be encoded as a progress parquet.
    Batch weights are renormalized to sum to the batch size (rabc.py:232-233) and the loss divides by the weight sum
    (lerobot_train.py:162), so D-025's global rescale is a no-op for LeRobot training (harmless).
  - *Done.* `permute_weight_curves` (D-025) with tests; `prepare` writes the entrant's RA-BC frame weights
    (`weights.parquet`, our mirror equal to LeRobot's RABCWeights before batch normalization) and the 8 D-025
    placebo weight parquets; the local backend refuses `weight_placebo` runs (test). The D-020 progress permutation
    is no longer written. The fake backend is unaffected.
  - *Options (decision needed).* (1) A thin launcher around lerobot-train that registers a precomputed-weights
    weighter (reads our weights parquet, same batch normalization as RABCWeights) for BOTH arms (entrant weights =
    our RA-BC mirror, placebo = D-025), leaving the training loop untouched. (2) Keep LeRobot's RA-BC for the
    entrant and define the placebo on progress curves (D-020 interpretation, rejected by D-025). (3) Contribute a
    precomputed-weights sample-weighting type upstream and pin the release that has it.

- **B-004 (RESOLVED by D-026; 2026-11-19T13:55Z) — the D-019/D-024 test misses the 0.06 bound on result-eligible designs with n_c > n_p.**
  Stop condition (B-003 task, Step 1): "If any allowed cell fails the bound, STOP and report the table. Do not
  adjust the test."
  - *What was run.* `test_primary_test_null_calibration` with the eligible cells = the M0 power-table designs the task
    prompt names (n_c in {3, 5}, K in {8, 12}, n_p = 2), chosen from the prompt, not from results. 200 000 grids per
    eligible cell; the K = 4 cell keeps its calibration-only FWER <= 0.07 check; the n_p = 1 cell is reported as
    not result-eligible with no pass/fail (D-024).
  - *Result.* (8, 2, 3) and (12, 2, 3) pass every sigma cell (max upper 95% 0.0487 and 0.0529). (8, 2, 5) fails 3 of
    8 sigma cells and (12, 2, 5) fails 3 of 8 (max upper 95% 0.0773 at sigma_sub 0.04, sigma_seed 0.03, K 12).
  - *Cause (same mechanism as B-003).* With the pooled s_seed^2 and s_sub^2 = (MSB − s_seed^2)/n_p,
    SE^2 = MSB(1 + 1/K)/n_p + s_seed^2 (1/n_c − 1/n_p) (before truncation). When n_c = n_p the s_seed^2 term
    vanishes and SE^2 is MSB times a constant: exactly chi-square with K − 1 df, so df = K − 1 is exact (up to
    clipping and the binomial). n_c < n_p adds a positive term (conservative). n_c > n_p subtracts one, which makes
    the SE noisier than K − 1 df allows (liberal): weight −1/6 at (n_p 2, n_c 3) passes; −0.3 at (2, 5) fails;
    −2/3 at (1, 3) was B-003.
  - *Diagnostic probe (not part of the test; 200 000 grids per cell).* Every design with n_c <= n_p stays far
    below the bound: max upper 95% 0.0433 (K 12, n_p 2, n_c 2). Table below the main table.
  - *Note.* Today's planner gives every condition the same `train_seeds`, so grids can only produce n_c = n_p
    designs (the exact case). Designs with n_c != n_p (the power table's n_c 5 / n_p 2) need per-condition seed
    counts that grids cannot express yet.
  - *Options (protocol decision, not made here).* (1) Require n_p >= n_c for result runs (amend D-024): valid by
    construction, matches what the planner produces today, every probed cell passes; power table restricted to
    n_c <= n_p. (2) Keep n_p >= 2 and add the parametric bootstrap (the named fallback). (3) Cap n_c at 3 when n_p = 2
    (passes, but no principle for other n_p).
  - *Done regardless.* D-024 appended; `check_result_placebo_seeds` (planner) wired into the result-mode guard; unit
    tests `test_check_result_placebo_seeds_unit`, `test_result_mode_guard_refuses_np_below_2`,
    `test_simulate_eligibility_labels`; the table labels eligibility and reports MC SE for every cell.
  - Reproduce: `pytest -q -s -m slow -k null_calibration` (~30 s).

Main table (`report/simulate.py`, D-024 labels):

| sigma_sub | sigma_seed | K, n_p, n_c | eligibility | grids | FWER | MC SE | upper 95% | criterion | power 15pp (MC) | power 15pp (analytic) |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.00 | 0.03 | 4, 2, 3 | calibration only (K < 8) | 40000 | 0.0000 | 0.0000 | 0.0001 | FWER <= 0.07 ok | 0.060 | 0.343 |
| 0.00 | 0.03 | 8, 2, 3 | result-eligible | 200000 | 0.0024 | 0.0001 | 0.0026 | upper95 <= 0.06 ok | 0.767 | 0.860 |
| 0.00 | 0.03 | 8, 2, 5 | result-eligible | 200000 | 0.0016 | 0.0001 | 0.0018 | upper95 <= 0.06 ok | 0.896 | 0.970 |
| 0.00 | 0.03 | 12, 2, 3 | result-eligible | 200000 | 0.0070 | 0.0002 | 0.0074 | upper95 <= 0.06 ok | 0.917 | 0.954 |
| 0.00 | 0.03 | 12, 2, 5 | result-eligible | 200000 | 0.0057 | 0.0002 | 0.0061 | upper95 <= 0.06 ok | 0.976 | 0.997 |
| 0.00 | 0.03 | 8, 1, 3 | not result-eligible (n_p = 1) | 200000 | 0.0027 | 0.0001 | 0.0029 | — (no pass/fail) | 0.591 | 0.797 |
| 0.00 | 0.06 | 4, 2, 3 | calibration only (K < 8) | 40000 | 0.0000 | 0.0000 | 0.0000 | FWER <= 0.07 ok | 0.004 | 0.147 |
| 0.00 | 0.06 | 8, 2, 3 | result-eligible | 200000 | 0.0023 | 0.0001 | 0.0025 | upper95 <= 0.06 ok | 0.269 | 0.451 |
| 0.00 | 0.06 | 8, 2, 5 | result-eligible | 200000 | 0.0016 | 0.0001 | 0.0018 | upper95 <= 0.06 ok | 0.476 | 0.666 |
| 0.00 | 0.06 | 12, 2, 3 | result-eligible | 200000 | 0.0067 | 0.0002 | 0.0070 | upper95 <= 0.06 ok | 0.456 | 0.599 |
| 0.00 | 0.06 | 12, 2, 5 | result-eligible | 200000 | 0.0055 | 0.0002 | 0.0058 | upper95 <= 0.06 ok | 0.690 | 0.830 |
| 0.00 | 0.06 | 8, 1, 3 | not result-eligible (n_p = 1) | 200000 | 0.0026 | 0.0001 | 0.0028 | — (no pass/fail) | 0.183 | 0.383 |
| 0.02 | 0.03 | 4, 2, 3 | calibration only (K < 8) | 40000 | 0.0000 | 0.0000 | 0.0000 | FWER <= 0.07 ok | 0.060 | 0.226 |
| 0.02 | 0.03 | 8, 2, 3 | result-eligible | 200000 | 0.0100 | 0.0002 | 0.0104 | upper95 <= 0.06 ok | 0.610 | 0.654 |
| 0.02 | 0.03 | 8, 2, 5 | result-eligible | 200000 | 0.0157 | 0.0003 | 0.0163 | upper95 <= 0.06 ok | 0.734 | 0.783 |
| 0.02 | 0.03 | 12, 2, 3 | result-eligible | 200000 | 0.0221 | 0.0003 | 0.0228 | upper95 <= 0.06 ok | 0.781 | 0.804 |
| 0.02 | 0.03 | 12, 2, 5 | result-eligible | 200000 | 0.0367 | 0.0004 | 0.0375 | upper95 <= 0.06 ok | 0.866 | 0.910 |
| 0.02 | 0.03 | 8, 1, 3 | not result-eligible (n_p = 1) | 200000 | 0.0105 | 0.0002 | 0.0109 | — (no pass/fail) | 0.492 | 0.601 |
| 0.02 | 0.06 | 4, 2, 3 | calibration only (K < 8) | 40000 | 0.0000 | 0.0000 | 0.0000 | FWER <= 0.07 ok | 0.005 | 0.118 |
| 0.02 | 0.06 | 8, 2, 3 | result-eligible | 200000 | 0.0052 | 0.0002 | 0.0055 | upper95 <= 0.06 ok | 0.240 | 0.356 |
| 0.02 | 0.06 | 8, 2, 5 | result-eligible | 200000 | 0.0061 | 0.0002 | 0.0065 | upper95 <= 0.06 ok | 0.413 | 0.505 |
| 0.02 | 0.06 | 12, 2, 3 | result-eligible | 200000 | 0.0133 | 0.0003 | 0.0138 | upper95 <= 0.06 ok | 0.399 | 0.483 |
| 0.02 | 0.06 | 12, 2, 5 | result-eligible | 200000 | 0.0180 | 0.0003 | 0.0186 | upper95 <= 0.06 ok | 0.590 | 0.668 |
| 0.02 | 0.06 | 8, 1, 3 | not result-eligible (n_p = 1) | 200000 | 0.0054 | 0.0002 | 0.0058 | — (no pass/fail) | 0.174 | 0.308 |
| 0.04 | 0.03 | 4, 2, 3 | calibration only (K < 8) | 40000 | 0.0014 | 0.0002 | 0.0018 | FWER <= 0.07 ok | 0.053 | 0.107 |
| 0.04 | 0.03 | 8, 2, 3 | result-eligible | 200000 | 0.0362 | 0.0004 | 0.0370 | upper95 <= 0.06 ok | 0.324 | 0.311 |
| 0.04 | 0.03 | 8, 2, 5 | result-eligible | 200000 | 0.0612 | 0.0005 | 0.0622 | upper95 <= 0.06 **FAIL** | 0.390 | 0.357 |
| 0.04 | 0.03 | 12, 2, 3 | result-eligible | 200000 | 0.0507 | 0.0005 | 0.0517 | upper95 <= 0.06 ok | 0.436 | 0.423 |
| 0.04 | 0.03 | 12, 2, 5 | result-eligible | 200000 | 0.0761 | 0.0006 | 0.0773 | upper95 <= 0.06 **FAIL** | 0.502 | 0.483 |
| 0.04 | 0.03 | 8, 1, 3 | not result-eligible (n_p = 1) | 200000 | 0.0433 | 0.0005 | 0.0442 | — (no pass/fail) | 0.312 | 0.293 |
| 0.04 | 0.06 | 4, 2, 3 | calibration only (K < 8) | 40000 | 0.0002 | 0.0001 | 0.0003 | FWER <= 0.07 ok | 0.008 | 0.074 |
| 0.04 | 0.06 | 8, 2, 3 | result-eligible | 200000 | 0.0174 | 0.0003 | 0.0179 | upper95 <= 0.06 ok | 0.182 | 0.205 |
| 0.04 | 0.06 | 8, 2, 5 | result-eligible | 200000 | 0.0326 | 0.0004 | 0.0334 | upper95 <= 0.06 ok | 0.278 | 0.260 |
| 0.04 | 0.06 | 12, 2, 3 | result-eligible | 200000 | 0.0341 | 0.0004 | 0.0349 | upper95 <= 0.06 ok | 0.276 | 0.283 |
| 0.04 | 0.06 | 12, 2, 5 | result-eligible | 200000 | 0.0586 | 0.0005 | 0.0597 | upper95 <= 0.06 ok | 0.383 | 0.362 |
| 0.04 | 0.06 | 8, 1, 3 | not result-eligible (n_p = 1) | 200000 | 0.0178 | 0.0003 | 0.0184 | — (no pass/fail) | 0.159 | 0.186 |
| 0.06 | 0.03 | 4, 2, 3 | calibration only (K < 8) | 40000 | 0.0083 | 0.0005 | 0.0092 | FWER <= 0.07 ok | 0.038 | 0.057 |
| 0.06 | 0.03 | 8, 2, 3 | result-eligible | 200000 | 0.0478 | 0.0005 | 0.0487 | upper95 <= 0.06 ok | 0.157 | 0.146 |
| 0.06 | 0.03 | 8, 2, 5 | result-eligible | 200000 | 0.0646 | 0.0005 | 0.0657 | upper95 <= 0.06 **FAIL** | 0.182 | 0.157 |
| 0.06 | 0.03 | 12, 2, 3 | result-eligible | 200000 | 0.0520 | 0.0005 | 0.0529 | upper95 <= 0.06 ok | 0.209 | 0.198 |
| 0.06 | 0.03 | 12, 2, 5 | result-eligible | 200000 | 0.0643 | 0.0005 | 0.0654 | upper95 <= 0.06 **FAIL** | 0.235 | 0.215 |
| 0.06 | 0.03 | 8, 1, 3 | not result-eligible (n_p = 1) | 200000 | 0.0699 | 0.0006 | 0.0711 | — (no pass/fail) | 0.179 | 0.141 |
| 0.06 | 0.06 | 4, 2, 3 | calibration only (K < 8) | 40000 | 0.0010 | 0.0002 | 0.0013 | FWER <= 0.07 ok | 0.012 | 0.047 |
| 0.06 | 0.06 | 8, 2, 3 | result-eligible | 200000 | 0.0365 | 0.0004 | 0.0373 | upper95 <= 0.06 ok | 0.122 | 0.114 |
| 0.06 | 0.06 | 8, 2, 5 | result-eligible | 200000 | 0.0618 | 0.0005 | 0.0628 | upper95 <= 0.06 **FAIL** | 0.169 | 0.131 |
| 0.06 | 0.06 | 12, 2, 3 | result-eligible | 200000 | 0.0496 | 0.0005 | 0.0506 | upper95 <= 0.06 ok | 0.167 | 0.155 |
| 0.06 | 0.06 | 12, 2, 5 | result-eligible | 200000 | 0.0745 | 0.0006 | 0.0756 | upper95 <= 0.06 **FAIL** | 0.215 | 0.180 |
| 0.06 | 0.06 | 8, 1, 3 | not result-eligible (n_p = 1) | 200000 | 0.0428 | 0.0005 | 0.0437 | — (no pass/fail) | 0.126 | 0.107 |

Diagnostic: FWER vs n_c/n_p (weight on s_seed^2 = 1/n_c − 1/n_p):

| sigma_sub | sigma_seed | K, n_p, n_c | 1/n_c - 1/n_p | FWER | MC SE | upper95 |
|---|---|---|---|---|---|---|
| 0.00 | 0.03 | 8, 2, 2 | +0.000 | 0.0034 | 0.0001 | 0.0036 |
| 0.00 | 0.03 | 12, 2, 2 | +0.000 | 0.0085 | 0.0002 | 0.0089 |
| 0.00 | 0.03 | 8, 3, 3 | +0.000 | 0.0020 | 0.0001 | 0.0022 |
| 0.00 | 0.03 | 8, 5, 5 | +0.000 | 0.0014 | 0.0001 | 0.0016 |
| 0.00 | 0.03 | 8, 3, 2 | +0.167 | 0.0027 | 0.0001 | 0.0029 |
| 0.00 | 0.03 | 8, 5, 3 | +0.133 | 0.0021 | 0.0001 | 0.0023 |
| 0.00 | 0.03 | 12, 5, 3 | +0.133 | 0.0067 | 0.0002 | 0.0070 |
| 0.00 | 0.06 | 8, 2, 2 | +0.000 | 0.0033 | 0.0001 | 0.0035 |
| 0.00 | 0.06 | 12, 2, 2 | +0.000 | 0.0086 | 0.0002 | 0.0090 |
| 0.00 | 0.06 | 8, 3, 3 | +0.000 | 0.0022 | 0.0001 | 0.0024 |
| 0.00 | 0.06 | 8, 5, 5 | +0.000 | 0.0014 | 0.0001 | 0.0016 |
| 0.00 | 0.06 | 8, 3, 2 | +0.167 | 0.0025 | 0.0001 | 0.0027 |
| 0.00 | 0.06 | 8, 5, 3 | +0.133 | 0.0015 | 0.0001 | 0.0017 |
| 0.00 | 0.06 | 12, 5, 3 | +0.133 | 0.0067 | 0.0002 | 0.0071 |
| 0.02 | 0.03 | 8, 2, 2 | +0.000 | 0.0085 | 0.0002 | 0.0089 |
| 0.02 | 0.03 | 12, 2, 2 | +0.000 | 0.0176 | 0.0003 | 0.0182 |
| 0.02 | 0.03 | 8, 3, 3 | +0.000 | 0.0088 | 0.0002 | 0.0092 |
| 0.02 | 0.03 | 8, 5, 5 | +0.000 | 0.0141 | 0.0003 | 0.0146 |
| 0.02 | 0.03 | 8, 3, 2 | +0.167 | 0.0064 | 0.0002 | 0.0067 |
| 0.02 | 0.03 | 8, 5, 3 | +0.133 | 0.0080 | 0.0002 | 0.0084 |
| 0.02 | 0.03 | 12, 5, 3 | +0.133 | 0.0180 | 0.0003 | 0.0186 |
| 0.02 | 0.06 | 8, 2, 2 | +0.000 | 0.0052 | 0.0002 | 0.0056 |
| 0.02 | 0.06 | 12, 2, 2 | +0.000 | 0.0123 | 0.0002 | 0.0127 |
| 0.02 | 0.06 | 8, 3, 3 | +0.000 | 0.0047 | 0.0002 | 0.0050 |
| 0.02 | 0.06 | 8, 5, 5 | +0.000 | 0.0060 | 0.0002 | 0.0063 |
| 0.02 | 0.06 | 8, 3, 2 | +0.167 | 0.0042 | 0.0001 | 0.0044 |
| 0.02 | 0.06 | 8, 5, 3 | +0.133 | 0.0041 | 0.0001 | 0.0044 |
| 0.02 | 0.06 | 12, 5, 3 | +0.133 | 0.0118 | 0.0002 | 0.0123 |
| 0.04 | 0.03 | 8, 2, 2 | +0.000 | 0.0231 | 0.0003 | 0.0237 |
| 0.04 | 0.03 | 12, 2, 2 | +0.000 | 0.0352 | 0.0004 | 0.0360 |
| 0.04 | 0.03 | 8, 3, 3 | +0.000 | 0.0300 | 0.0004 | 0.0308 |
| 0.04 | 0.03 | 8, 5, 5 | +0.000 | 0.0362 | 0.0004 | 0.0370 |
| 0.04 | 0.03 | 8, 3, 2 | +0.167 | 0.0182 | 0.0003 | 0.0188 |
| 0.04 | 0.03 | 8, 5, 3 | +0.133 | 0.0219 | 0.0003 | 0.0226 |
| 0.04 | 0.03 | 12, 5, 3 | +0.133 | 0.0312 | 0.0004 | 0.0319 |
| 0.04 | 0.06 | 8, 2, 2 | +0.000 | 0.0124 | 0.0002 | 0.0129 |
| 0.04 | 0.06 | 12, 2, 2 | +0.000 | 0.0233 | 0.0003 | 0.0239 |
| 0.04 | 0.06 | 8, 3, 3 | +0.000 | 0.0155 | 0.0003 | 0.0161 |
| 0.04 | 0.06 | 8, 5, 5 | +0.000 | 0.0242 | 0.0003 | 0.0248 |
| 0.04 | 0.06 | 8, 3, 2 | +0.167 | 0.0096 | 0.0002 | 0.0100 |
| 0.04 | 0.06 | 8, 5, 3 | +0.133 | 0.0123 | 0.0002 | 0.0128 |
| 0.04 | 0.06 | 12, 5, 3 | +0.133 | 0.0243 | 0.0003 | 0.0250 |
| 0.06 | 0.03 | 8, 2, 2 | +0.000 | 0.0341 | 0.0004 | 0.0349 |
| 0.06 | 0.03 | 12, 2, 2 | +0.000 | 0.0424 | 0.0005 | 0.0433 |
| 0.06 | 0.03 | 8, 3, 3 | +0.000 | 0.0384 | 0.0004 | 0.0392 |
| 0.06 | 0.03 | 8, 5, 5 | +0.000 | 0.0386 | 0.0004 | 0.0395 |
| 0.06 | 0.03 | 8, 3, 2 | +0.167 | 0.0276 | 0.0004 | 0.0284 |
| 0.06 | 0.03 | 8, 5, 3 | +0.133 | 0.0302 | 0.0004 | 0.0309 |
| 0.06 | 0.03 | 12, 5, 3 | +0.133 | 0.0366 | 0.0004 | 0.0375 |
| 0.06 | 0.06 | 8, 2, 2 | +0.000 | 0.0222 | 0.0003 | 0.0229 |
| 0.06 | 0.06 | 12, 2, 2 | +0.000 | 0.0353 | 0.0004 | 0.0362 |
| 0.06 | 0.06 | 8, 3, 3 | +0.000 | 0.0296 | 0.0004 | 0.0303 |
| 0.06 | 0.06 | 8, 5, 5 | +0.000 | 0.0363 | 0.0004 | 0.0371 |
| 0.06 | 0.06 | 8, 3, 2 | +0.167 | 0.0181 | 0.0003 | 0.0187 |
| 0.06 | 0.06 | 8, 5, 3 | +0.133 | 0.0218 | 0.0003 | 0.0225 |
| 0.06 | 0.06 | 12, 5, 3 | +0.133 | 0.0314 | 0.0004 | 0.0322 |

- **B-003 (RESOLVED by D-024, which excludes n_p = 1 from result runs; superseded by B-004; 2026-11-19T06:18Z) — the D-019 test (df = K−1) misses the K >= 8 tier at n_p = 1.**
  Stop condition from the B-002 decision: "If any K >= 8 cell misses the 0.06 bound, STOP and report the table.
  Do not weaken the test. Next step in that case would be the parametric bootstrap."
  - *Symptom.* `test_primary_test_null_calibration` (slow, hard, two tiers) fails one cell:
    (sigma_sub 0.06, sigma_seed 0.03, K 8, n_p 1, n_c 3): FWER 0.0699, MC SE 0.0006, upper 95% 0.0711 > 0.06.
    Tier 1 (FWER <= 0.07 everywhere) passes; every other K >= 8 cell has upper 95% <= 0.049. Table below.
  - *Cause.* With n_p = 1 the placebo has no within-subset replicates. SE^2 = MSB(1 + 1/K) + s_seed^2(1/n_c − 1/n_p),
    so the s_seed^2 term enters with weight −2/3 (−1/6 at n_p = 2). The negative weight makes the SE estimate
    noisier than a chi-square with K−1 df: the Satterthwaite-equivalent df is ~4.1, not the assumed 7.
  - *Outside-grid probe (200k grids, sigma_seed 0.03).* n_p = 1: K=8 0.070/0.069/0.061 and K=12
    0.080/0.069/0.060 at sigma_sub 0.06/0.08/0.10, so raising K does not fix it. n_p = 2: K=8 0.048/0.047/0.045 and
    K=12 0.052/0.049/0.046, max upper 95% 0.053.
  - *Options (protocol decision, not made here).* (1) Parametric bootstrap reference distribution (the
    fallback D-019 names). (2) Require n_p >= 2 for result runs: passes every simulated cell; it costs K extra
    runs per budget vs n_p = 1. (3) df = min(K−1, Satterthwaite). Not simulated.
  - *Done regardless of the choice.* D-019 recorded; df = K−1 in the test and in power/MDE; result mode refuses
    K < 8 (`check_result_subsets`, tests `test_result_mode_refuses_k_below_8`, `test_check_result_subsets_unit`).
  - *Not done (waits on this decision).* Step 4 (report switch + K=8 fake e2e), Parts 2-4 (hokkaido, GPU).
    `robocurate report` still uses Welch as primary.
  - Reproduce: `python scripts/d016_null_grid.py` (~12 s) or `pytest -q -s -m slow -k null_calibration`.

| sigma_sub | sigma_seed | K, n_p, n_c | grids | FWER | MC SE | upper 95% | bound | power 15pp (MC) | power 15pp (analytic) |
|---|---|---|---|---|---|---|---|---|---|
| 0.00 | 0.03 | 4, 2, 3 | 40000 | 0.0000 | 0.0000 | 0.0001 | FWER <= 0.07 ok | 0.060 | 0.343 |
| 0.00 | 0.03 | 8, 2, 3 | 200000 | 0.0024 | 0.0001 | 0.0026 | upper95 <= 0.06 ok | 0.767 | 0.860 |
| 0.00 | 0.03 | 8, 1, 3 | 200000 | 0.0027 | 0.0001 | 0.0029 | upper95 <= 0.06 ok | 0.591 | 0.797 |
| 0.00 | 0.06 | 4, 2, 3 | 40000 | 0.0000 | 0.0000 | 0.0000 | FWER <= 0.07 ok | 0.004 | 0.147 |
| 0.00 | 0.06 | 8, 2, 3 | 200000 | 0.0023 | 0.0001 | 0.0025 | upper95 <= 0.06 ok | 0.269 | 0.451 |
| 0.00 | 0.06 | 8, 1, 3 | 200000 | 0.0026 | 0.0001 | 0.0028 | upper95 <= 0.06 ok | 0.183 | 0.383 |
| 0.02 | 0.03 | 4, 2, 3 | 40000 | 0.0000 | 0.0000 | 0.0000 | FWER <= 0.07 ok | 0.060 | 0.226 |
| 0.02 | 0.03 | 8, 2, 3 | 200000 | 0.0100 | 0.0002 | 0.0104 | upper95 <= 0.06 ok | 0.610 | 0.654 |
| 0.02 | 0.03 | 8, 1, 3 | 200000 | 0.0105 | 0.0002 | 0.0109 | upper95 <= 0.06 ok | 0.492 | 0.601 |
| 0.02 | 0.06 | 4, 2, 3 | 40000 | 0.0000 | 0.0000 | 0.0000 | FWER <= 0.07 ok | 0.005 | 0.118 |
| 0.02 | 0.06 | 8, 2, 3 | 200000 | 0.0052 | 0.0002 | 0.0055 | upper95 <= 0.06 ok | 0.240 | 0.356 |
| 0.02 | 0.06 | 8, 1, 3 | 200000 | 0.0054 | 0.0002 | 0.0058 | upper95 <= 0.06 ok | 0.174 | 0.308 |
| 0.04 | 0.03 | 4, 2, 3 | 40000 | 0.0014 | 0.0002 | 0.0018 | FWER <= 0.07 ok | 0.053 | 0.107 |
| 0.04 | 0.03 | 8, 2, 3 | 200000 | 0.0362 | 0.0004 | 0.0370 | upper95 <= 0.06 ok | 0.324 | 0.311 |
| 0.04 | 0.03 | 8, 1, 3 | 200000 | 0.0433 | 0.0005 | 0.0442 | upper95 <= 0.06 ok | 0.312 | 0.293 |
| 0.04 | 0.06 | 4, 2, 3 | 40000 | 0.0002 | 0.0001 | 0.0003 | FWER <= 0.07 ok | 0.008 | 0.074 |
| 0.04 | 0.06 | 8, 2, 3 | 200000 | 0.0174 | 0.0003 | 0.0179 | upper95 <= 0.06 ok | 0.182 | 0.205 |
| 0.04 | 0.06 | 8, 1, 3 | 200000 | 0.0178 | 0.0003 | 0.0184 | upper95 <= 0.06 ok | 0.159 | 0.186 |
| 0.06 | 0.03 | 4, 2, 3 | 40000 | 0.0083 | 0.0005 | 0.0092 | FWER <= 0.07 ok | 0.038 | 0.057 |
| 0.06 | 0.03 | 8, 2, 3 | 200000 | 0.0478 | 0.0005 | 0.0487 | upper95 <= 0.06 ok | 0.157 | 0.146 |
| 0.06 | 0.03 | 8, 1, 3 | 200000 | 0.0699 | 0.0006 | 0.0711 | upper95 <= 0.06 **FAIL** | 0.179 | 0.141 |
| 0.06 | 0.06 | 4, 2, 3 | 40000 | 0.0010 | 0.0002 | 0.0013 | FWER <= 0.07 ok | 0.012 | 0.047 |
| 0.06 | 0.06 | 8, 2, 3 | 200000 | 0.0365 | 0.0004 | 0.0373 | upper95 <= 0.06 ok | 0.122 | 0.114 |
| 0.06 | 0.06 | 8, 1, 3 | 200000 | 0.0428 | 0.0005 | 0.0437 | upper95 <= 0.06 ok | 0.126 | 0.107 |

- **B-002 (RESOLVED by D-019; 2026-11-19T05:55Z, OPEN) — the D-016 test as specified fails the Part 1 null calibration at K=4.**
  Branch `m0-calibration`. Stop condition hit ("Any Part 1 FPR cell exceeds 0.07 (do not weaken the test)").
  Parts 2-4 (hokkaido, GPU) were NOT started; GPU-hours used: 0.
  - *Symptom.* Holm family-wise FPR (7 null cleaners, 200 rollouts, base 0.5, 40 000 grids/cell, MC SE in
    parentheses) exceeds 0.07 in 3 of 24 cells, all K=4: (sigma_sub, sigma_seed) = (0.04, 0.03) 0.097,
    (0.06, 0.03) 0.087, (0.06, 0.06) 0.095. Every K=8 cell passes (max 0.062).
  - *Implementation checked.* Scalar (`compare_cleaners_d016`) and vectorized (`subset_test_arrays`) versions agree
    to 1e-15 (`test_subset_test_vectorized_matches_scalar`), and SE^2 matches the D-016 formula exactly
    (`test_subset_test_se_formula_balanced`).
  - *Cause.* With K=4 the between-subset mean square has 3 df, so s_sub^2 is truncated to 0 in ~24% of grids even
    at true sigma_sub = 0.04. In those grids, SE drops the subset term entirely and df jumps to the pooled
    within df (~18), so the per-test rejection rate at alpha/7 is 0.019 vs nominal 0.0071. Untruncated grids
    have df ~2.6 (Satterthwaite with a negative MSW coefficient). Replacing only the truncated-case df with K-1
    (candidate C) brings FWER at K=4 to <= 0.006.
  - *Hypotheses / options (protocol decision, not made here).* (1) Keep the D-016 test, require K >= 8 (passes
    every cell). (2) Candidate C: on truncation, use df = K-1. Passes every cell, but power at K=4 collapses
    (<= 0.05 for 15pp). (3) Candidate F: always df = K-1. Passes every cell (max 0.068 at (0.06, 0.03, 8,1,3));
    it has MORE power than the spec at K=8 (Satterthwaite with negative weights gives tiny df). (4) A
    resampling reference distribution (parametric bootstrap of the null). Not simulated.
  - *Power is low everywhere for 15pp once sigma_sub >= 0.04* (<= 0.32 under any rule, K=8, R=1). That points to
    mixture replicates R or larger K, which M0's measured components will size.
  - *What would resolve it.* Pick a rule (1-4). The FPR assertion then becomes a hard slow test, and
    `robocurate report` switches its primary test to D-016 (Welch becomes a labeled secondary diagnostic).
  - Reproduce: `python scripts/d016_null_grid.py --n 40000` (~10 s on the Mac).

| s_sub | s_seed | K,n_p,n_c | FWER spec (MC SE) | FWER C | FWER F | power15 spec | C | F |
|---|---|---|---|---|---|---|---|---|
| 0.00 | 0.03 | 4,2,3 | 0.0177 (0.0007) | 0.0000 | 0.0000 | 0.544 | 0.051 | 0.060 |
| 0.00 | 0.03 | 8,2,3 | 0.0158 (0.0006) | 0.0016 | 0.0021 | 0.658 | 0.600 | 0.767 |
| 0.00 | 0.03 | 8,1,3 | 0.0103 (0.0005) | 0.0021 | 0.0026 | 0.475 | 0.399 | 0.591 |
| 0.00 | 0.06 | 4,2,3 | 0.0176 (0.0007) | 0.0000 | 0.0000 | 0.311 | 0.004 | 0.004 |
| 0.00 | 0.06 | 8,2,3 | 0.0153 (0.0006) | 0.0018 | 0.0023 | 0.351 | 0.196 | 0.269 |
| 0.00 | 0.06 | 8,1,3 | 0.0097 (0.0005) | 0.0019 | 0.0022 | 0.243 | 0.137 | 0.183 |
| 0.02 | 0.03 | 4,2,3 | 0.0475 (0.0011) | 0.0000 | 0.0000 | 0.409 | 0.047 | 0.060 |
| 0.02 | 0.03 | 8,2,3 | 0.0362 (0.0009) | 0.0073 | 0.0103 | 0.476 | 0.432 | 0.610 |
| 0.02 | 0.03 | 8,1,3 | 0.0269 (0.0008) | 0.0085 | 0.0109 | 0.366 | 0.304 | 0.492 |
| 0.02 | 0.06 | 4,2,3 | 0.0302 (0.0009) | 0.0000 | 0.0000 | 0.267 | 0.005 | 0.005 |
| 0.02 | 0.06 | 8,2,3 | 0.0245 (0.0008) | 0.0038 | 0.0050 | 0.280 | 0.165 | 0.240 |
| 0.02 | 0.06 | 8,1,3 | 0.0169 (0.0006) | 0.0050 | 0.0060 | 0.210 | 0.126 | 0.174 |
| 0.04 | 0.03 | 4,2,3 | 0.0968 (0.0015) **>0.07** | 0.0010 | 0.0014 | 0.205 | 0.039 | 0.053 |
| 0.04 | 0.03 | 8,2,3 | 0.0473 (0.0011) | 0.0216 | 0.0374 | 0.224 | 0.210 | 0.324 |
| 0.04 | 0.03 | 8,1,3 | 0.0624 (0.0012) | 0.0293 | 0.0428 | 0.179 | 0.149 | 0.312 |
| 0.04 | 0.06 | 4,2,3 | 0.0671 (0.0013) | 0.0001 | 0.0002 | 0.193 | 0.007 | 0.008 |
| 0.04 | 0.06 | 8,2,3 | 0.0448 (0.0010) | 0.0114 | 0.0178 | 0.167 | 0.112 | 0.182 |
| 0.04 | 0.06 | 8,1,3 | 0.0394 (0.0010) | 0.0138 | 0.0181 | 0.164 | 0.106 | 0.159 |
| 0.06 | 0.03 | 4,2,3 | 0.0866 (0.0014) **>0.07** | 0.0060 | 0.0083 | 0.090 | 0.023 | 0.038 |
| 0.06 | 0.03 | 8,2,3 | 0.0314 (0.0009) | 0.0250 | 0.0483 | 0.109 | 0.106 | 0.157 |
| 0.06 | 0.03 | 8,1,3 | 0.0522 (0.0011) | 0.0338 | 0.0683 | 0.070 | 0.061 | 0.179 |
| 0.06 | 0.06 | 4,2,3 | 0.0949 (0.0015) **>0.07** | 0.0008 | 0.0010 | 0.123 | 0.009 | 0.012 |
| 0.06 | 0.06 | 8,2,3 | 0.0446 (0.0010) | 0.0198 | 0.0364 | 0.088 | 0.069 | 0.122 |
| 0.06 | 0.06 | 8,1,3 | 0.0620 (0.0012) | 0.0302 | 0.0450 | 0.103 | 0.070 | 0.126 |


- B-001 (2026-11-19) RESOLVED by D-015. Welch + Holm failed the null family-wise false-positive test at 3 seeds
  (FWER 0.090 > 0.07; Welch's tail is ~2x too liberal at alpha/7 with 3 runs). The user chose to keep Welch and
  raise the seed floor to 6: FWER 0.060 (20 000 grids), 0.058-0.065 across base rates 0.2/0.5/0.8.

## Open questions (protocol decisions, not made here)

1. **Subset-to-subset variance breaks the run-level null (most important).** A cleaner's runs all train on ONE
   subset; the placebo pools runs over 3 random subsets. If subsets differ in quality (they will), the cleaner's
   mean carries a subset effect that more seeds cannot average away. Simulated at 6 seeds, 7 cleaners:
   subset SD 0.00 -> FWER 0.060; **0.02 -> 0.151; 0.04 -> 0.419**. The task-spec null test does not model this,
   so it passes. M0 should measure between-subset variance (random subsets x seeds is a variance-components
   design). Candidate fixes: more random subsets, a mixed model / subset-level test, or testing against the
   placebo *subset* distribution. Needs a decision before any result run.
2. Values left TBD in configs: `task.batch_size` (LeRobot default 8, `configs/train.py:102`),
   `task.eval_batch_size`, `task.steps`, `task.per_run_gpu_h`, `protocol.n_train_seeds/train_seeds`,
   calibration `steps` and `intermediate_save_freq`.
3. M0 calibration config keeps the prompt's 3 seeds [1000, 1001, 1002]. That is enough for a rough sigma, but a
   power analysis on 3 seeds is noisy; consider 6 to match D-015.
4. Calibration evaluates intermediate checkpoints on the protocol eval seeds (50 rollouts). Choosing `steps` from
   those curves uses eval seeds before any entrant runs. Acceptable, or use curation-range seeds for that?
5. lerobot-eval 0.6.1 has no flag to disable video; it always renders up to 10 episodes
   (`scripts/lerobot_eval.py:785`). Accepted for now (videos land under scratch).
6. The mixture recipe `configs/mixtures/task_a_v0.yaml` is a DRAFT: source proportions and defect counts are
   placeholders. Quality tiers: pause/duplicate/wrong_task -> degraded; jitter/gripper_drop -> bad (future).
7. Cleaner selection rng is seeded by sha256(task|name|version|budget), so one subset per cleaner is shared
   across train seeds (seeds replicate training, not selection). This is what makes question 1 bite.

## Overnight m1-core log (branch m1-core, CPU only, GPU-h 0)

Started 2026-11-19T06:19:12Z. Hokkaido read-only check at start: no tmux session for this user (`error connecting to /tmp//tmux-1176/default`); M0 was never launched (B-003), so there is no m0 log path; GPU in use by another user (66% util, 27584 MiB).

| UTC | Item | Commit | Tests | Outcome |
|---|---|---|---|---|
| 2026-11-19T06:21Z | 1 decisions + protocol | (next) | default 152 passed; ruff clean | D-020..D-023 verbatim; protocol: tie_break_salt (secrets.token_hex(16)), weight_permutation_seeds 3000-3007, max_curation_rollouts 100 (validated); weighting condition kind + weight_placebo spec/planner; task_a_v0 weighting example (rabc, 8 permutations) |
| 2026-11-19T06:23Z | 2 ordering + ties | (next) | default 155 passed; ruff clean | Mixture builder already shuffles by recipe seed (mixture.py:117 rng.permutation) -> test only. ScoreCleaner tie-break now sha256(salt||content hash) (D-021); old index tie test replaced. Fake e2e rerun (task_a_v0, 90 runs): length_heuristic +0.014 p_holm 0.643 not sig; oracle +0.256 p 4.7e-06 sig; MDE 0.089 (numbers differ from Phase 8 because the protocol hash, hence run_id/fake rng, changed). Weighting group shown but not yet analysed (item 8). |
| 2026-11-19T06:36Z | 3 curation infra | (next) | default 172 passed; integration 3 passed; ruff clean | Cleaner resource declarations + validate_resources (D-022); WeightingCleaner (D-020); curation/{context,rollouts,progress,weights,prepare,policy}.py; `robocurate prepare` (fake backend; local refuses: needs mixture, Robometer weights, M0 checkpoint); runs consume selections only from the cache (fake + local); rollout service rejects eval/calibration/out-of-range/repeated seeds and enforces the cap; reference policy chmod read-only + tree-hash tamper check; LeRobot RA-BC weighting wired for weighting-track conditions only (golden test: non-weighting train cmds byte-identical); our RA-BC weight mirror equals lerobot RABCWeights on the same parquet. Bug found+fixed with regression test: cache key used the protocol salt instead of the view's. Import-graph fix: prepare no longer imports runs/backends/local (reached runs.oracle). |
| 2026-11-19T06:37Z | 4 toybed | (next) | default 175 passed; ruff clean | tests/toybed: PointReachEnv (2D reach, obs [x,y,gx,gy]), expert controller, executed defects clean/pause/jitter/wrong (wrong = drives to the goal mirrored through the start), shuffled dataset with hidden labels, goal-distance progress; MLPPolicy with loss(batch) in curation/policy.py. Sanity: BC on clean 1.00 vs all 0.53 success (100 toy seeds), < 1 s. |
| 2026-11-19T06:57Z | 5 entrants | (next) | default 195 passed + 1 xfailed (cupid sanity); entrant non-slow 19 passed; ruff clean | 10 entrants registered (lazy). Wrapped: lerobot_doctor, kinema, roboaudit, rda (adapters; tools NOT installed: install into shared env was denied by the permission system), robometer_filter, rabc (LeRobot reward/RA-BC). Reimplemented: demo_score, deminf, cupid (official code not pip-installable / no license). Original: rcb_score v1 (frozen, digest test). Toybed sanity with published defaults: robometer_filter/rcb_score/rabc (mock progress) pass; demo_score passes after replacing an unsourced epoch count (200) with the reference code's default 3000; deminf passes (slow: 222 s at the paper's 50k VAE steps) after fixing a KSG zero-radius NaN bug (regression test); cupid FAILS with defaults (xfail strict, reported). trajlens (pyarrow<25 vs 26.0.1) and retake (core dep upgrades + external LLM APIs) not adapted. |
| 2026-11-19T07:00Z | 6 policy-rollout source | (next) | default 197 passed + 1 xfailed; integration 3 passed; ruff clean | data/mixture.py: PolicySource / collect_policy_episodes / write_policy_dataset: rolls out policies (seeds from the TOP of curation_seed_range downward, disjoint from cleaner rollouts which take seeds bottom-up; eval seeds refused) with replay-mode Perturbations executed in the env; LeRobot dataset (no video) + sidecar labels (source policy, checkpoint_step, success, perturbations; order shuffled per D-021). EpisodeLabel gained optional checkpoint_step/success/perturbations (schema-compatible). Tested end to end on the toybed with fake policies; not run on real checkpoints. |
| 2026-11-19T07:03Z | 7 validate-defects | (next) | default 198 passed + 1 xfailed; ruff clean | robocurate validate-defects (data/validate.py; v2.1 + v3.0 parquet; actions/state/timestamps only; meta/** + data/** download, 0.5-45.6 MB each). Ran on 5 pinned SO-100/101 datasets (331 episodes): interior-pause episode rate 0.06-0.90 (median segment 0.6-1.2 s) vs our 11% at 0.5-1.5 s; 0 exact/near duplicates vs our 7%; jitter>0.10 in 0% of episodes except kmg0620 (15%); timestamp gaps in 22/150 episodes of one dataset; all single-task. docs/defect_validation.md + stats JSON. M0 mixture output not available (never built). Interior/boundary pause split added after the first run (both reported). |
| 2026-11-19T07:09Z | 8 reproduce, site, CI | (next) | default (CI selection) 197 passed + 1 xfailed; ruff clean; CI YAML valid, its commands run locally | report switched to the D-019 primary test (Welch = labeled secondary), weighting-track analysis (Holm across weighting entrants, full data as reference), variance components + MDE, curation cost, cell ids. robocurate report --site (single self-contained HTML + leaderboard.json, FAKE watermark). robocurate reproduce <cell> (resolves git hash, configs+sha256, selection keys; prints commands; fake re-execution MATCH 6/6). .github/workflows/ci.yml (ubuntu-24.04, Python 3.12.16, exact lock with CPU torch wheels, ruff + default suite minus integration). Bugs fixed with regression tests: second report on the same dir loaded leaderboard.json as a run; in-process CLI calls recorded the caller's sys.argv as the command line. Outputs pasted above (m1-core end-to-end section). |
| 2026-11-19T07:10Z | 9 submission path | (next) | template install test (slow) passed; ruff clean | examples/cleaner_template (installable package, robocurate.cleaners entry point, README); docs/submit.md (tracks, access rules, resource declarations, submit checks, how results are produced); tests/test_submission_template.py installs the template into a throwaway venv (--system-site-packages, --no-deps --no-index) and passes robocurate submit. |
| 2026-11-19T07:11Z | 10 README + Task B readiness | (next) | ruff clean; README quickstart submit command run | README draft (pitch, protocol D-002/D-016/D-019/D-020 in plain language, architecture, entrants, fake quickstart, Results: pending, limitations, credits with TODO / VERIFY CITATION markers: CuraEval not found, QoQ code not found). docs/task_b_readiness.md: pusht env registered (configs.py:191, extra gym-pusht not installed), metaworld registered (configs.py:454, metaworld==3.0.0 not installed; scripted experts via metaworld.policies, envs/metaworld.py:24,67-73,107), no robomimic env in lerobot; Hub datasets + formats + revisions; robomimic mh only as official hdf5. |
| 2026-11-19T07:24Z | 11 morning summary | (this commit) | default 197+1 xfailed; integration 3; slow 10 passed, 1 failed (B-003, inherited); ruff clean | Morning summary at the top of PROGRESS.md; LeRobot touchpoints + method sources sections; parking lot (QoQ, DataMIL, CUPID ACT adapter, trajlens). Hokkaido end check: no rcb-m0 session (never launched), GPU 100% / 27.6 GB used by another user. |
<!-- m1-log-end -->

## m1-core end-to-end (fake backend): prepare + run + report --site + reproduce, task_a_v0 incl. weighting track

Commands (fake params = configs/fake/e2e_test.yaml with sleep_s 0):
```
robocurate prepare configs/grids/task_a_v0.yaml --backend fake --selections-dir $ROBOCURATE_SCRATCH/selections/m1-e2e-fake
  rabc v1 [weighting] budget 1.0: progress + 8 permutation parquets; computed in 0.24s, GPU-h 0.000, rollouts 0, key a54930fab8b0
  length_heuristic v1 [selection] budget 0.5: 25 episodes; computed in 0.00s, GPU-h 0.000, rollouts 0, key ad56eba12505
robocurate run configs/grids/task_a_v0.yaml --backend fake --fake-params <fake> --results-dir $ROBOCURATE_SCRATCH/results/m1-e2e-fake --selections-dir ...
  done=90 skipped_existing=0 skipped_locked=0 reclaimed_stale_locks=0
robocurate report $ROBOCURATE_SCRATCH/results/m1-e2e-fake --n-boot 2000 --site $ROBOCURATE_SCRATCH/site-fake
site: /Users/vivek/robocurate-scratch/site-fake/index.html
*** FAKE RESULTS (synthetic backend) ***
task aloha_transfer_cube budget 0.5 (selection):
  full                         runs=6   mean=0.562  cell 5c055b8f910e
  random                       runs=18  mean=0.489  cell e5267b2f86c9
  oracle                       runs=6   mean=0.745  cell b8be368d553c
  cleaner:length_heuristic     runs=6   mean=0.503  cell 186cc0bd36cb
  cleaner:length_heuristic vs placebo [D-019]: diff=+0.014 SE=0.028 df=2 p_holm=0.662 not significant   (Welch secondary p_holm=0.643)
  [ref] oracle vs placebo: diff=+0.256 p=0.0117 SIGNIFICANT
  [ref] full vs placebo: diff=+0.073 p=0.12 not significant
  s_sub=0.000 (truncated) s_seed=0.059 K=3 n_p=6 n_c=6  MDE (80% power): 0.158
task aloha_transfer_cube full data (weighting):
  full                         runs=6   mean=0.562  cell 5c055b8f910e
  weighting:rabc               runs=6   mean=0.514  cell a03b0f077b04
  weight_placebo:rabc          runs=48  mean=0.512  cell 167857559e44
  weighting:rabc vs placebo [D-019]: diff=+0.002 SE=0.034 df=7 p_holm=0.958 not significant   (Welch secondary p_holm=0.938)
  [ref] full vs placebo: diff=+0.050 p=0.143 not significant
  s_sub=0.016 s_seed=0.069 K=8 n_p=6 n_c=6  MDE (80% power): 0.113
wrote /Users/vivek/robocurate-scratch/results/m1-e2e-fake/report.md, /Users/vivek/robocurate-scratch/results/m1-e2e-fake/leaderboard.json
robocurate reproduce a03b0f077b04 --results-dir ... --backend fake --selections-dir ...
cell a03b0f077b04: task aloha_transfer_cube budget 1.0 condition {'kind': 'weighting', 'name': 'rabc', 'version': '1'} (6 runs, kind fake)
git: 90fec7f70f (dirty)
config /Users/vivek/Developer/CODES/RoboCurate-Bench/configs/protocol.yaml: sha256 412a70e4c962 ok
config /Users/vivek/Developer/CODES/RoboCurate-Bench/configs/tasks/aloha_transfer_cube.yaml: sha256 37eef6888ecb ok
config configs/grids/task_a_v0.yaml: sha256 40d7e2343354 ok
config <scratchpad>/fake_nosleep.yaml: sha256 d620cc130ba5 ok
selection cache keys: a54930fab8b0
commands:
  robocurate prepare configs/grids/task_a_v0.yaml --backend fake --selections-dir <SELECTIONS>
  robocurate run configs/grids/task_a_v0.yaml --backend fake --fake-params <scratchpad>/fake_nosleep.yaml --results-dir /Users/vivek/robocurate-scratch/results/m1-e2e-fake --selections-dir /Users/vivek/robocurate-scratch/selections/m1-e2e-fake
re-executed: MATCH 6/6
```
Known injected effects: oracle +0.25 (recovered: +0.256, p = 0.012, reference), length_heuristic 0 (not significant),
rabc 0 (not significant vs its 8 permutation placebos). With D-019 the null full-vs-placebo difference (+0.073) is no
longer significant (Welch gave p = 0.02 on the same data). The site is one self-contained HTML file (no scripts, no
external requests) + leaderboard.json, FAKE-watermarked.

## M0 log (branch m0-calibration)

| UTC | Step | Commit | Outcome | GPU-h |
|---|---|---|---|---|
| 2026-11-19T05:55Z | Part 0: D-016/017/018, protocol `calibration_seed_start: 300000`, CLAUDE.md rule 10 | `63a9a5a` | committed | 0 |
| 2026-11-19T05:55Z | Part 1: D-016 variance components, Satterthwaite test, Design/power/MDE, grid script | `ba55b62` | blocked, B-002 | 0 |
| 2026-11-19T06:18Z | D-019: df = K−1, result-mode K >= 8 guard, hard two-tier calibration test, `report/simulate.py` | (this commit) | **blocked, B-003** | 0 |

D-019 step: default 145 passed; integration 3 passed; slow 7 passed + 1 FAILED (`test_primary_test_null_calibration`, B-003, intended); ruff clean.
Part 1 commands: `pytest -q -m "not gpu and not slow"` 143 passed; `-m slow` 8 passed; `-m integration` 3 passed;
`ruff check .` clean; `python scripts/d016_null_grid.py --n 40000`. `robocurate report` still uses Welch
(unchanged) until B-002 is resolved. `SEED_FLOOR` / `test: welch_holm` in the protocol are unchanged for the same reason.

## Phase log

All times UTC, 2026-11-19. GPU-hours used in every phase: **0**.

| Phase | Commit(s) | Outcome |
|---|---|---|
| 0 bootstrap | `ee06c92` (main), `79236d1` | docs committed; main and build-core pushed |
| 1 foundations | `5f8b10c` | env `rcb` (py3.12), lerobot 0.6.1, paths/config/results |
| 2 stats | `29e59b8` (blocked), `ce47c94` D-015, `7095a4d` | null FWER 0.060 at 6 seeds; power 0.98 |
| 3 runner | `de5559a` | spec/run_id, planner, locked idempotent executor, fake backend |
| 4 cleaners | `b970018` | API, registry + entry points, built-ins, oracle, `submit`, import guard |
| 5 data | `2dc7f00` | hub, DatasetView, mixtures, defects, D-013 subset path; integration tests pass |
| 6 wrappers | `17d0bdb` | train/eval builders, eval_info parser, flag guard, local backend, GPU etiquette |
| 7 configs + CLI | `d3a5bfd` | configs, CLI, report (FAKE-labeled), MDE zero-sigma bug fix + regression test |
| 8 e2e proof | (this commit) | outputs below |

### Phase 1 details
- `pip index versions lerobot`: latest 0.6.x is **0.6.1** (0.7.0 exists, unused per D-001). Requires-Python
  `>=3.12`. ALOHA extra: **`aloha`** (gym-aloha >=0.1.4,<0.2.0). Installed
  `lerobot[aloha,training,evaluation]==0.6.1` (training/evaluation needed for the `--help` flag checks).
- `PYTHONNOUSERSITE=1` is required on this Mac (`~/.local` site-packages leaked into the env).
  `requirements.lock` = `pip freeze --exclude-editable` with it set.

### Phase 2 details
- Null FWER (7 cleaners, sigma_seed 0.06, 200 rollouts): 3 seeds 0.090, 4: 0.083, 5: 0.069, **6: 0.060**.
- The test uses 20 000 grids instead of the prompt's 1000: at a true FWER of ~0.061, 1000 grids give MC noise of
  ±0.0075 and seed 0 lands at 0.074. More grids make the test stricter, not weaker. No seed was searched.
- `test_three_seeds_is_not_enough` guards D-015 (asserts FWER > 0.07 at 3 seeds).
- Power: 20pp effect, sigma_seed 0.05, one real effect among 7 cleaners: 5 seeds 0.943, 6 seeds 0.98.

### Phase 5 details
- `lerobot/aloha_sim_transfer_cube_human`: 50 episodes x 400 frames, fps 50, features
  observation.images.top (video 480x640x3), observation.state (14), action (14), next.done; codebase v3.0.
- Integration run built a 6-episode mixture (5 human episodes + pause + wrong_task + duplicate), reloaded it with
  LeRobot, and checked lengths, held frames, task strings, duplicate equality, video decode and the labels
  sidecar (stored beside the dataset dir, not inside it).
- D-013: materialized a 3-of-6 subset via `split_dataset`; its `meta.stats["action"]` mean/min equal the kept
  episodes' own frames and differ from the full dataset's stats.

## Phase 8 — end-to-end proof (CPU, fake backend)

Machine: Apple M5 Pro (`Viveks-Macbook-M5-Pro.local`), scratch `/Users/vivek/robocurate-scratch`.

### 1. `robocurate plan configs/grids/task_a_v0.yaml`
```
grid: task_a_v0   task: aloha_transfer_cube   budgets: [0.5]
train seeds: TBD  (n = TBD)
condition cells: 6
  - full                         budget 1.0
  - random                       budget 0.5  subset 0 (seed 2000)
  - random                       budget 0.5  subset 1 (seed 2001)
  - random                       budget 0.5  subset 2 (seed 2002)
  - cleaner:length_heuristic     budget 0.5
  - oracle                       budget 0.5
runs: 6 cells x TBD seeds = TBD
steps per run: TBD
per-run GPU-h: TBD   total GPU-h: TBD
TBD (blocks result runs, D-014): n_train_seeds, train_seeds, task.steps, task.per_run_gpu_h, task.batch_size, task.eval_batch_size
```

### 2. `robocurate run configs/grids/task_a_v0.yaml --backend fake --fake-params configs/fake/e2e_test.yaml --results-dir $ROBOCURATE_SCRATCH/results/phase8-fake`
Fake params: base 0.5, sigma_seed 0.06, **6 seeds** (D-015 floor; the prompt said 3, written before D-015),
effects oracle +0.25, length_heuristic +0.0, full/random 0; sleep 0.25 s per run so it can be killed.
```
=== run 1: SIGKILL after 4.0 s (returncode -9) ===
after kill: results=12 locks=1 tmpfiles=0
stale lock: {"host": "Viveks-Macbook-M5-Pro.local", "pid": 40937}
=== run 2: restart ===
[done]    709771e207a8ced3  oracle b=0.5 seed=4
[done]    2768d72f7f167862  oracle b=0.5 seed=5
done=24 skipped_existing=12 skipped_locked=0 reclaimed_stale_locks=1
=== run 3: no-op ===
36 runs -> /Users/vivek/robocurate-scratch/results/phase8-fake
done=0 skipped_existing=36 skipped_locked=0 reclaimed_stale_locks=0
check: result files=36 unique run_ids=36 unique specs=36 max dup=1 filename==run_id: True locks left=0
```

### 3. `robocurate report $ROBOCURATE_SCRATCH/results/phase8-fake`
```
*** FAKE RESULTS (synthetic backend) ***
task aloha_transfer_cube budget 0.5:
  full                         runs=6   mean=0.513
  random                       runs=18  mean=0.487
  oracle                       runs=6   mean=0.729
  cleaner:length_heuristic     runs=6   mean=0.494
  cleaner:length_heuristic vs placebo: diff=+0.007 p_holm=0.763 not significant
  [ref] oracle vs placebo: diff=+0.242 p=0.00121 SIGNIFICANT
  [ref] full vs placebo: diff=+0.026 p=0.331 not significant
  MDE (80% power): 0.078
```
Matches the expected outcome: oracle significant (injected +0.25, recovered +0.242), length not significant
(injected 0, recovered +0.007). report.md and the PNG carry FAKE banners and a watermark.

### 4. `robocurate submit tests/fixtures/cleaners/good_cleaner.py`
```
conformance: tests/fixtures/cleaners/good_cleaner.py
  [PASS] static
  [PASS] loads: smoothness_fixture v1
  [PASS] rollouts: requires_rollouts=0 (cap 100)
  [PASS] runtime: limit 60.0s
  [PASS] count: returned 20, budget 20
  [PASS] unique: 0 duplicates
  [PASS] valid: ids must be episode indices of the view
  [PASS] determinism: same rng seed must give the same ids
  [PASS] no-leak
RESULT: PASS
selection written: /Users/vivek/robocurate-scratch/selections/smoothness_fixture-v1.json
```
`submit tests/fixtures/broken_cleaners/label_import.py` -> `[FAIL] static: robocurate.data.labels`, RESULT: FAIL,
exit 1.

### Test counts (final)
| Suite | Result |
|---|---|
| `pytest -q -m "not gpu and not slow and not integration"` | 128 passed |
| `pytest -q -m integration` (CPU, network) | 3 passed |
| `pytest -q -m slow` (FWER robustness x6, `--help` flag check) | 7 passed |
| `ruff check .` | clean |
| flag-existence tests (dataclasses + `--help`) | pass; also reject 5 invented flags |
| import-graph tests (cleaners cannot reach labels/eval/oracle) | pass |

## How GPU use was prevented
No NVIDIA GPU on this Mac (`nvidia-smi` not found; `torch.cuda.is_available()` = False). Every command ran
with `CUDA_VISIBLE_DEVICES=""` (scripts/env.sh, tests/conftest.py). `robocurate run --backend local` refuses
when it is empty (tested). No lerobot-train or lerobot-eval job was run; only their `--help`. GPU-hours: 0.

## LeRobot touchpoints (lerobot 0.6.1, paths relative to site-packages/lerobot/)

Added in the D-026 task: `utils/sample_weighting.py:125-132` (types rabc/uniform only), `:154-155` (RA-BC
chunk_size from policy.config); `rewards/sarm/rabc.py:232-233` (batch weights normalized to sum to batch size),
`:237-260` (delta = progress[t + chunk_size] − progress[t], last frame near the end); `scripts/lerobot_train.py:162`
(loss = sum(w l) / sum(w)); `policies/act/configuration_act.py:85` (ACT chunk_size 100); `policies/factory.py:102`
(`make_policy_config`); `utils/constants.py:69` (HF_LEROBOT_HOME read at import). Other sources: lab wiki
github.com/thebaulab/onramp.wiki @ ec6b6665 (Filesystems-on-bau-clusters, NFS-Storage-Administration "Where Should
I Put My Files?", Network-Architecture "Local Storage"); CUPID github.com/agiachris/cupid@2941eba9
(`scripts/train/train_trak.sh:309-316`, `diffusion_policy/data_attribution/modelout_functions.py:111-136`); PyPI
JSON API for checker project metadata.
- **Subset training and D-013.** `DatasetConfig.episodes` exists (`configs/default.py:38`; passed to
  `LeRobotDataset` at `datasets/factory.py:101,114`), but metadata loads the FULL `meta/stats.json`
  (`datasets/dataset_metadata.py:219`) and lerobot-train feeds `dataset.meta.stats` to the processors
  (`scripts/lerobot_train.py:351,376-377`), so it violates D-013. We use
  `dataset_tools.split_dataset` (`datasets/dataset_tools.py:175`): it writes the subset as its own dataset with
  stats aggregated from the kept episodes only (`:852-948`, aggregation `:941-948`). It sorts episode ids
  (`:236`). ACT image stats are replaced by ImageNet stats (`use_imagenet_stats`, `configs/default.py:41`;
  `datasets/factory.py:137-142`) identically for every condition.
- **Dataset read:** `LeRobotDatasetMetadata` (`datasets/dataset_metadata.py:63`); `LeRobotDataset.__init__`
  (`datasets/lerobot_dataset.py:47`); `hf_dataset` (`:397`); `absolute_to_relative_idx` (`:405`; built at
  `datasets/dataset_reader.py:146-149`); episodes metadata columns `dataset_from_index`, `dataset_to_index`,
  `length`, `tasks`; codebase `v3.0` (`datasets/dataset_metadata.py:60`).
- **Dataset write:** `LeRobotDataset.create` (`datasets/lerobot_dataset.py:684`), `add_frame` (`:418`; frame
  needs `task`, must not carry DEFAULT_FEATURES, `datasets/feature_utils.py:221-245`; images may be HWC,
  `:330-351`), `save_episode` (`:434`), `finalize` (`:474`). DEFAULT_FEATURES: `utils/constants.py:81-87`.
- **Cache:** `HF_LEROBOT_HOME` read at import (`utils/constants.py:69`).
- **Train flags:** `seed` (`configs/train.py:96`), `steps` (`:111`), `batch_size` (`:102`), `env_eval_freq`
  (`:113`, in-training eval at `scripts/lerobot_train.py:629,715`), `save_checkpoint` (`:120`), `save_freq`
  (`:123`), `output_dir` (`:86`; must not exist unless resuming, `:259`), `job_name` (`:87`);
  `wandb.enable` (`configs/default.py:82`); `policy.push_to_hub` default True (`configs/policies.py:70`),
  `policy.device` (`:62`); ACT registered as `"act"` (`policies/act/configuration_act.py:22`).
- **Checkpoints:** final checkpoint always saved, `save_freq <= 0` disables periodic saves
  (`common/train_utils.py:55-63`); dir `<out>/checkpoints/<step:0Nd>/pretrained_model`, N=max(6,len(steps))
  (`common/train_utils.py:44-52`, `utils/constants.py:47-49`).
- **Eval flags:** `--policy.path` via `__get_path_fields__` (`configs/eval.py:77`); no path -> random weights
  with a warning only (`:55-58`); `--env.type=aloha`, `--env.task` (`envs/configs.py:147-152`, gym id
  `gym_aloha/AlohaTransferCube-v0`); `eval.n_episodes`/`eval.batch_size` (`configs/default.py:95,98`;
  batch_size 0 auto-sizes from CPUs, `:110-126`); `seed` (`configs/eval.py:39`).
- **Eval seed derivation:** `set_seed(cfg.seed)` (`scripts/lerobot_eval.py:748`); `make_env(n_envs=
  eval.batch_size)` (`:752-757`); batch `b` seeds `range(seed + b*num_envs, seed + (b+1)*num_envs)`
  (`:528-533`), applied once at reset (`:223`); truncated to n_episodes (`:662-667`). **Episode i uses env seed
  `--seed + i`, independent of batch size**; padding episodes touch seeds up to `seed + ceil(n/b)*b - 1`.
- **Eval output:** `eval_info.json` (`:819-820`) = `{per_task:[{task_group, task_id, metrics:{sum_rewards,
  max_rewards, successes, video_paths, predicted_video_paths}}], per_group, overall}` (`:1053-1107`;
  `ACC_KEYS` `:834`). Per-episode seeds are not written (`:877-884`). Single-task aloha -> one group, task_id 0
  (`envs/utils.py:487-493`).
- **Video:** no disable flag; `max_episodes_rendered = 0 if recording else 10` (`scripts/lerobot_eval.py:785`).

### New touchpoints (m1-core)
- **Sample weighting (weighting track):**
  - `TrainPipelineConfig.sample_weighting: SampleWeightingConfig | None` (`configs/train.py:139`; legacy
    `use_rabc` migration `:61-73`).
  - `SampleWeightingConfig` fields: type, progress_path, head_mode, kappa 0.01, epsilon 1e-6
    (`utils/sample_weighting.py:76-100`).
  - `make_sample_weighter` supports only `rabc` and `uniform` (`:103-132`; no plugin hook). Its RABC builder reads
    `policy.config.chunk_size` (`:155`).
  - Created in training at `scripts/lerobot_train.py:406-418`. Weighted loss is `sum(w*l)/(sum(w)+eps)` (`:162`).
- **RABCWeights** (`rewards/sarm/rabc.py:59`):
  - Parquet columns: index, episode_index, `progress_<head_mode>` (`:101-126`).
  - Global delta stats `:143-173`; delta over chunk_size, clamped at the episode end `:237-260`.
  - SARM Eq. 8-9 `:262-295`; per-batch normalization to sum = batch size `:230-233`.
- **Robometer:**
  - `compute_robometer_progress(dataset_repo_id, reward_model_path, output_path, device, ...)`
    (`rewards/robometer/compute_rabc_weights.py:103`).
  - It loads the dataset by repo_id only (`:133`) and writes the RA-BC schema with `progress_sparse` (`:193-201`).
  - `compute_reward` returns clamped progress, or a 0.5-thresholded success (`modeling_robometer.py:249-283`).
  - Config: `reward_output` "progress"/"success", `success_threshold` 0.5, default `pretrained_path`
    `lerobot/Robometer-4B` (`configuration_robometer.py:53,59-60`).
- **Env rollouts (curation/rollouts.py, GPU path only):**
  - `make_env_config` (`envs/factory.py:26`), `make_env_pre_post_processors` (`:37`), `make_env` (`:58`).
  - `lerobot_eval.rollout(..., seeds, return_observations)` (`scripts/lerobot_eval.py:167`; observations
    `(b, seq+1, *)` `:189-191, 402-406`). Success reduction mirrors `:534-560`; setup mirrors `:753-783`.
  - `OBS_STATE` (`utils/constants.py:23`), `PreTrainedConfig.from_pretrained` (`configs/policies.py:172`),
    `make_pre_post_processors` (`policies/factory.py:150`), `make_policy` (`:240`).
- **Task B facts:**
  - pusht env `envs/configs.py:191`; metaworld env `:454`, `envs/metaworld.py:286`.
  - MetaWorld scripted experts: `envs/metaworld.py:24, 67-73, 107`.
  - Extras: `lerobot-0.6.1.dist-info/METADATA:260-271`.

## Method sources (m1-core entrants)
- **CUPID** (reimplementation): Agia et al., arXiv 2506.19121v2.
  - Paper: Def. 1, Eq. 2-5, App. A.1-A.2 (TRAK, d = 4000, Gauss-Newton, no damping), Sec. 6 / App. B.4 (m = 100).
  - Reference code github.com/agiachris/cupid@2941eba9427a3398d3cbe26b10c01e3ece56bd18 (MIT):
    `scripts/train/train_trak.sh:309,311,315`; `diffusion_policy/common/error_util.py:17-19, 311-330`
    ("net", "sum_of_sum"); `notebooks/data_curation.ipynb` cell 5.
- **DemInf** (reimplementation): Hejna et al., arXiv 2502.08623v3.
  - Paper: Sec. V-A/B/C, App. D, Table I (RoboMimic state: z_s 12, z_a 6).
  - Reference code github.com/jhejna/demonstration-information@232151defb258b5ceb0a6b62644574b57d981b58 (MIT):
    `scripts/quality/quality_estimators.py:39-55, 89-90, 165, 171`; `estimate_quality.py:39`;
    `configs/quality/vae_robomimic_state.py:32-35, 91, 94, 104`.
- **Demo-SCORE** (reimplementation; repo has no license): Chen, Lessing et al., arXiv 2503.03707v2, Sec. IV-A/B,
  App. A-B. Reference code github.com/alessing/demo-score@b82a5ece97b8975643b14703734afa8f24ab7b0a:
  - `demo_score/demo_score/train_stepwise_classifier.py:73-74` (num_eps 3000, hidden [8,8], dropout 0.3, lr 1e-4,
    wd 0.1, batch 1024), `:172` (code-only class weighting, not used), `:187`.
  - `filters/classifier_filter_lerobot.py:65-72`.
- **RA-BC**: lerobot `rewards/sarm/rabc.py` (SARM arXiv 2509.25358, Eq. 8-9). **Robometer**: lerobot
  `rewards/robometer`.
- **KSG**: Kraskov et al. 2004.
- **Checkers** (inspected read-only from published artifacts; not installed):
  - lerobot-doctor 0.2.0 (PyPI, Apache-2.0).
  - kinema 0.1.0 (PyPI, Apache-2.0).
  - roboaudit 0.3.1 (PyPI, MIT).
  - robot-data-audit 0.12.5 = github.com/liesliy/rda@47c69459e201cdc1f509f84b027c2407ab949e30 (MIT).

## Deviations from the task prompt
- Installed `lerobot[aloha,training,evaluation]` rather than only `[aloha]` (needed for `--help`).
- Null FWER test: 20 000 grids at the D-015 floor of 6 seeds (prompt: 1000 grids, 3 seeds). The 3-seed version
  failed (B-001); the user chose D-015.
- Phase 8 fake run: 6 seeds instead of 3 (D-015 floor).
- `results.py` was committed with Phase 1 together with `stats.py` (it validates the Wilson CI).
- `backends/local.py` was written in Phase 6, after the wrappers it wires; it is never executed.
- Ruff line length 120 (was 110).
- `task.batch_size` and `task.eval_batch_size` set to TBD (hyperparameters = protocol decisions).

## Parking lot
- QoQ (Lee et al., arXiv 2603.09056, ICRA 2026; no official code found) and DataMIL (Dass et al., arXiv 2505.09603,
  github.com/UT-Austin-RobIn/datamil, MIT) entrants: not implemented (m1-core scope).
- A loss(batch) adapter so CUPID can run on LeRobot PreTrainedPolicy (ACT); a reserved seed block for the
  policy-rollout mixture source instead of the top of the curation range.
- trajlens adapter via an isolated venv CLI (its pyarrow<25 pin conflicts with the core lock).
- Replay-mode defect generation in sim (jitter/gripper drop) to build `bad`-tier episodes.
- A subset-variance-aware null simulation as a slow test, once open question 1 is decided.

## docs/d026-readme

2026-11-25T02:35:09Z README names the D-026 balanced prediction t-test as the primary statistic (`configs/protocol.yaml` `test: d026_balanced`; docs/preregistration.md section 3). The "Subset luck is part of the error bar" paragraph no longer describes the D-016/D-019 standard error; variance components (s_sub, s_seed) are diagnostics only. Architecture blurb: statistics (D-026 primary; D-016/D-019 diagnostics). `configs/calibration/pusht_diffusion_m0.yaml`: the `intermediate_save_freq` comment now says S/10, matching `choose_steps` and stage d (`S // 10` in src/robocurate/launch/m0.py). The value is still TBD. A current-status line was added at the top; the 2026-11-19 morning milestone line was not rewritten. Commands: `ruff check .` (All checks passed); `pytest -q -m "not gpu and not slow"` (2 failed, 263 passed, 1 skipped, 21 deselected, 107.27s). Outcome: docs-only diff. Both failures are pre-existing on this CPU torch wheel and are outside the diff: `test_cupid_influence_sign_on_linear_toy` (tensor(13.0770) > tensor(33.3154)), the same assertion as main CI run 44598037403 on 8502d86; `test_sanity_cupid` is a strict xfail that XPASS under default threads and xfail as expected with OMP_NUM_THREADS=1 (main CI, which drops integration tests, recorded the expected xfail). GPU-hours: 0.

## Label diagnostics (D-008) — 2026-11-25, branch feat/report-precision-recall

| UTC | what changed | commands | outcome | GPU-h |
|---|---|---|---|---|
| 2026-11-25T02:41Z | report: per-entrant precision and recall of the cached kept set (`extra.selected_episodes`) joined to one `*.labels.json` sidecar via `data/labels.py`. Positive class `quality_tier` clean; degraded and bad are negative. Written on the selection panel of report.md and leaderboard.json, labelled diagnostic. Confirmatory D-026 test, comparisons, and stats.py unchanged. | `ruff check .`; `pytest -q -m "not gpu and not slow"` (ROBOCURATE_SCRATCH=/tmp/robocurate-scratch) | ruff clean. 265 passed, 1 skipped, 2 failed. Failures are pre-existing and reproduced in isolation, files untouched: `test_sanity_cupid` (strict xpass) and `test_cupid_influence_sign_on_linear_toy` (influence sign, torch 2.11.0 CPU). New tests passed. | 0 |

## CUPID linear-toy fixture (2026-11-25T03:11Z)

`test_cupid_influence_sign_on_linear_toy` no longer uses `MLPPolicy(1, 1, hidden=4)`. That gram matrix `phi.T @ phi` had condition number ~3.2e11, and the influence comparison flipped across BLAS (one runner: `tensor(13.0770) > tensor(33.3154)`). The fixture is now a linear map on a centered full-rank design: good actions are the first state coordinate, bad actions are its negation, and the rollout target matches the good actions. Measured condition number 61.85; influence sums 6.20 > -5.98. CUPID the entrant, its lambda, its disabled status, and the sanity thresholds are unchanged.

Commands: `pytest -q -m "not gpu and not slow"`; `ruff check .`
Outcome: 265 passed, 1 xfailed; ruff clean. GPU-h 0.

## Coordinator merge pass (2026-11-25, CPU only, GPU-h 0)

| UTC | what merged | commands | outcome | GPU-h |
|---|---|---|---|---|
| 2026-11-25T23:31Z | PR #7 (`8923391`, CUPID linear-toy fixture). The fixture was cherry-picked onto chore/checker-slice (`8a4b918` -> `c316eb9`, clean). PR #2 (`439e7ed`) publishes the m1-core history that B-008 had kept off main. PR #1 (`dc037f8`, README names D-026 as primary). PR #4 (`9ec1705`, D-008 diagnostic precision/recall). For PRs #1 and #4, main was merged into the branch to clear PROGRESS.md / tests/test_cli_report.py conflicts, keeping both sides. Left open with a reason posted on each PR: #3 (extra direct pins in pyproject, CI install switched to `--no-deps`, conflicts with 43bc944's `[pusht]` extra), #5 (duplicates 50a7c11 recorder; seeds from curation_seed_range, not D-034's generation_seed_range), #6 (duplicates a36b267; no ACT MIT attribution; asserts the pre-D-037 jitter range). | `pytest -q -m "not gpu and not slow"` on chore/checker-slice `c316eb9` , on the merged PR #4 tree and on main `9ec1705`; `pytest -q -m slow` (CPU, `c316eb9`); `ruff check .`; `gh pr merge --merge` (merge commits, no squash) | default: 290 passed + 1 xfailed (c316eb9), 292 passed + 1 xfailed (PR #4 merged tree and main `9ec1705`). slow: 23 passed + 1 xfailed, 1439 s (B-008 not reproduced). ruff clean. PR CI (pull_request) green before each merge: #7 45538318643, #2 45717085146, #1 45720446244, #4 45721431277. No FROZEN, no edits to protocol.yaml or configs/frozen/, CUPID unchanged and disabled, M0 not started. | 0 |

## Last CPU-side gap: LeRobot reference policy for gradsim_return (2026-11-28, CPU only, GPU-h 0)

Branch `feat/lerobot-reference-adapter` from main `11e458d`. PRs #3, #5 and #6 were closed as superseded by
43bc944, 50a7c11 and a36b267 (the reasons from the coordinator pass, posted on each PR; branches kept).

| UTC | what changed | commands | outcome | GPU-h |
|---|---|---|---|---|
| 2026-11-28T20:55Z | `curation/lerobot_reference.py`: `LeRobotDiffusionReference` exposes a LeRobot DiffusionPolicy checkpoint to gradsim_return (D-036, Task B). Dataset samples: LeRobotDataset with the policy's delta_timestamps (the training windows). Rollout samples: the same windows, clamped as LeRobotDataset pads; tested equal. Normalization: the checkpoint's preprocessor. Output: CUPID square (64 timesteps) through DiffusionModel._prepare_global_conditioning, noise_scheduler.add_noise and unet. Parameters: all trainable ones, encoder included (cupid@2941eba train_trak_diffusion.py:48, 117-121, model_keys None). By linearity the score is (grad of the summed square output) . u, so no per-sample gradients: at full size (262,709,026 parameters, measured) that is two ~1 GB vectors. gradsim_return dispatches to it when the policy has `square_grad_sum`; the toybed path is unchanged. `LeRobotRolloutBackend`: unwraps `lerobot_policy`, records per-frame observations (camera frames uint8) when the policy sets `wants_rollout_observations`, optional `episode_length` (tests). `prepare --reference-policy` wraps diffusion checkpoints only; ACT stays the plain policy (demo_score). `write_fake_checkpoints` now also writes tiny diffusion checkpoints; for pusht at 96x96, which gym_pusht renders, not the 384 PushtEnv declares. Docs: runbook section 2 (pins are locked), section 3.4 (adapter built), pusht task notes. | `pytest -q tests/test_lerobot_reference.py` (incl. slow); `pytest -q -m "not gpu and not slow"`; `pytest -q -m slow` (tmux); `ruff check .` | new tests 7 passed (windows equal LeRobot's; chunked gradient equals per-sample sum in float64, < 1e-6 rel.; scores equal the toybed definition recomputed from the same draws, reproducible; real PushT rollouts on CPU through LeRobot's eval rollout; Task B rollout dry run). In float32 on CPU, chunks of >= 8 samples differ by ~7e-4 rel. because conv kernels switch with batch size (float64: 5e-14); the entrant's chunk size is fixed, so this is run-to-run deterministic. Default 296 passed + 1 xfailed; ruff clean. | 0 |

## README paper-style layout (2026-11-28T21:10Z)

| UTC | what changed | commands | outcome |
|---|---|---|---|
| 2026-11-28T21:10Z | README restructured in paper style (centered title, author, status line, pipeline figure, summary, Tasks, Protocol, Code, Entrants, Citation); new figure `docs/assets/pipeline.svg`. No protocol or code change. | `pytest -q -m "not gpu and not slow"`; `ruff check .` | pytest 296 passed, 1 xfailed; ruff clean; GPU-h 0 |

## GPU checks scoped to the visible GPU (2026-11-28, CPU only, GPU-h 0)

| UTC | what changed | commands | outcome | GPU-h |
|---|---|---|---|---|
| 2026-11-28T21:05Z | Branch cleanup (Vivek's one-time override of the CLAUDE.md no-delete rule, in chat): deleted 12 remote branches (9 merged into main; chore/pin-task-b, feat/camera-rollouts, feat/scripted-transfer from the PRs closed as superseded, still recoverable from the closed PRs) and 13 merged local branches. Kept main and two branches checked out in Conductor worktrees. | `git push origin --delete ...`; `git branch -d ...` | remote: main only | 0 |
| 2026-11-28T21:20Z | On kyoto, GPU0 reports "Unable to determine the device handle for GPU0: 0000:2D:00.0: Unknown Error"; GPU1 (RTX A6000, 2E:00.0) is healthy. runs/gpu.py and the M0 UtilSampler queried every GPU without `-i`: the busy check judged other cards and broke on the error line, and the sampler read the host's first GPU whatever the run used. Now every nvidia-smi query is scoped to CUDA_VISIBLE_DEVICES (`-i`); integer ids need CUDA_DEVICE_ORDER=PCI_BUS_ID (UUIDs preferred); parsers drop non-data lines; a non-zero exit with no row raises GPUUnavailable, never "free". Runbook section 0 and env.example.sh say to set the GPU UUID. Host choice (kyoto vs hokkaido) is not decided here. | `pytest -q tests/test_gpu_visible.py`; `pytest -q -m "not gpu and not slow"`; `ruff check .` | 6 new tests (fake nvidia-smi with the kyoto error); default 302 passed + 1 xfailed; ruff clean | 0 |
| 2026-11-28T22:35Z | Follow-up on kyoto: with PR #11, M0 stage a stopped with "nvidia-smi returned no utilization row for the visible GPU(s)": `nvidia-smi -i <GPU1 uuid>` gave no row there, while the unscoped query (the earlier run's stage a) gave GPU1's row with GPU0's error on stderr and exit 0. runs/gpu.py no longer uses `-i`: it queries all cards with index,uuid,pci.bus_id and selects the CUDA_VISIBLE_DEVICES ones (UUID, PCI-ordered index or bus id); compute processes are matched by gpu_uuid; an id missing from the rows raises GPUUnavailable listing what nvidia-smi saw. | `pytest -q tests/test_gpu_visible.py`; `pytest -q -m "not gpu and not slow"`; `ruff check .` | 7 tests in test_gpu_visible.py (fake nvidia-smi reproducing kyoto: unscoped works, `-i` empty; other cards' jobs ignored); default suite green; ruff clean | 0 |
| 2026-11-28T23:25Z | M0 restart bug (kyoto): stages b-d rerun on every invocation, but LocalProbe reused fixed directories, and materialize_subset / lerobot-train refuse non-empty output directories. A first attempt stopped in stage b left `smoke_subset` (half written) and `smoke_w4`, and the restart died with `FileExistsError: .../m0/a/smoke_subset is not empty`. The same would happen on any default restart, e.g. a resume after a reboot during stage e. `fresh_dir` now clears a probe's own directory (smoke_subset, smoke_w<n>, evaltiming_b<n>, direct children of the state dir only) before recreating it. These hold throwaway measurements; results, checkpoints and the log are untouched. On kyoto the two leftovers were removed by hand for this restart. | `pytest -q tests/test_m0_resume.py`; `pytest -q -m "not gpu and not slow"`; `ruff check .` | 3 regression tests; default 306 passed + 1 xfailed; ruff clean | 0 |

## EGL preflight before training (2026-11-29, CPU only, GPU-h 0)

| UTC | what changed | commands | outcome | GPU-h |
|---|---|---|---|---|
| 2026-11-29T03:20Z | kyoto: M0 Task A trained the 500-step smoke run on GPU 1 and only then failed in lerobot-eval, because dm_control could not open the EGL device (Vivek's matrix: MUJOCO_EGL_DEVICE_ID=0 hangs on the failed GPU 0, 1 and 2 raise "Cannot initialize a headless EGL display", 3 renders; whether 3 is GPU 1 or a software fallback was not yet known). New `sim/egl_check.py`: probes the device lerobot-eval will use, in a child process with a timeout (a dead GPU hangs eglInitialize), through dm_control's own device selection (`dm_control/_render/pyopengl/egl_renderer.py:43-70`), reading GL_VENDOR / GL_RENDERER and frames/s at 640x480. Passes only an NVIDIA hardware renderer, on the visible GPU when the EGL device's DRM/PCI address is known (EGL_EXT_device_drm + sysfs, matched to runs/gpu.py's bus id). On failure it scans every device, prints a table and the `MUJOCO_EGL_DEVICE_ID` to set. Software renderers (llvmpipe) are refused: they would distort stage d's eval timings and the per-run cost. Called by M0 after stage a (Task A only; PushT renders with pygame, `gym_pusht/envs/pusht.py:12`), and by `robocurate run` / `prepare --backend local` (with `--reference-policy`) / `gpu_phase_rollouts.sh` for ALOHA, only while the GPU is free (otherwise skipped with a message). `python -m robocurate.sim.egl_check [--scan]` for a manual check. Runbook sections 0, 1, 2, 6 and env.example.sh updated. Not verified on a Linux EGL host (no access from here): the render child was run on macOS through the repo's CPU renderer, the EGL paths through a fake runner replaying kyoto's matrix. Proposal (not a decision): record the renderer string in every results JSON's provenance. | `pytest -q tests/test_egl_check.py`; `pytest -q -m "not gpu and not slow"`; `ruff check .` | 11 new tests; default 317 passed + 1 xfailed; ruff clean | 0 |
