# GPU-phase runbook

This is what happens when GPU time is approved. Nothing here has been run on a GPU yet. The launch kit was built
and dry-run on CPU with the fake backend (PROGRESS.md, "Launch kit dry run"). Every step runs on hokkaido, inside
tmux, on the branch Vivek names, with a clean git tree.

## 0. Rules for every step

- **Scratch (D-027):** `ROBOCURATE_SCRATCH=/share/datasets/robocurate`. The kit refuses any other path on a real
  run. This is network storage, so stage b measures whether data loading bottlenecks training. The only allowed
  mitigation is DataLoader `num_workers` (speed, not results), and it is recorded per run.
- **Environment:** `source scripts/env.sh` **before** Python starts. LeRobot reads `HF_LEROBOT_HOME` once, at
  import (`lerobot/utils/constants.py:69`), and the kit checks this. Before the first real run, edit
  `scripts/env.sh` so that `ROBOCURATE_SCRATCH` is the D-027 path and `CUDA_VISIBLE_DEVICES` names the GPU by its UUID (`nvidia-smi -L`; every nvidia-smi check is scoped to it, runs/gpu.py, and an integer index needs `CUDA_DEVICE_ORDER=PCI_BUS_ID`); its CPU-only
  line must go only when the task prompt allows GPU use.
- **Rendering (Task A only):** ALOHA renders through dm_control EGL; PushT (Task B) renders with pygame and needs no
  EGL. Before any training, M0 (after stage a), `robocurate run` / `prepare --backend local` and
  `gpu_phase_rollouts.sh` probe the EGL device lerobot-eval will use (`src/robocurate/sim/egl_check.py`, child
  process with a timeout) and stop unless it is an NVIDIA hardware renderer on the visible GPU. A software renderer
  (llvmpipe) is refused: it would distort the stage d eval timings and the per-run cost. On a host with more than
  one EGL device, find the right one once with `python -m robocurate.sim.egl_check --scan` and set
  `MUJOCO_EGL_DEVICE_ID` in `scripts/env.sh`. kyoto (2026-11-28): GPU 0 has failed (nvidia-smi "Unknown Error");
  EGL device 0 hangs and 1, 2 cannot initialize, so the default device does not work there.
- **Disk:** at most 200 GB under the scratch directory. df and quota are checked at startup, and the disk guard is
  checked again before every run.
  - D-018 cleanup: each run's materialized subset is deleted after the run.
  - Eval videos are deleted after `eval_info.json` is parsed.
  - Non-final checkpoints are deleted after their eval.
  - **D-033:** each task's M0 full-data seed-1000 run keeps its checkpoints at 10/30/60/100% of S (the D-031
    rollout sources; stage e keeps them). Every other run keeps only its final checkpoint.
- **GPU etiquette (CLAUDE.md):**
  - Never start while another user's process uses more than 2 GB or 10% of the GPU. Stage a polls every 10 min
    and gives up after 72 h, and every run re-checks.
  - Never touch other users' processes.
  - Log GPU-h in PROGRESS.md.
- **Caps per M0 task:** 36 GPU-h and 72 h of run time. A run that fails twice is skipped; after 3 skipped runs the
  stage stops.

## 1. M0, Task A (ALOHA transfer-cube + ACT)

```bash
tmux new -s rcb-m0
source scripts/env.sh
scripts/m0_pipeline.sh --task a
```

| stage | does | output |
|---|---|---|
| a | waits for a free GPU | log line with hours waited |
| egl | Task A: EGL preflight on the configured device; on failure it scans every device, prints a table and the `MUJOCO_EGL_DEVICE_ID` to set, and stops before any training | `egl` in `m0_summary.json` |
| b, b2 | 500-step smoke train + 10 eval episodes on calibration seeds (300000+); if GPU util < 50% and data wait > 30%, retries with `num_workers` doubled (at most twice) | `smoke` in `m0_summary.json` |
| c | `pytest -m gpu tests/test_gpu.py`: training seed determinism (loss trajectory, 1e-3 rel.); ACT: eval batch invariance (per-episode success equal at batch 5 and 25); diffusion (D-035): eval determinism at the protocol-fixed batch, run after stage d | on failure, the pipeline stops with the pytest output (diagnose, do not work around) |
| d | eval batch = fastest of {5, 10, 25, 50} under 12 GB; S = LeRobot's default steps (100,000, `configs/train.py:111`) capped so one run (train + 200 final + 9 x 50 intermediate eval episodes) takes at most 2.5 h; stops if S < 25% of the default | writes `steps`, `intermediate_save_freq` (S/10), `eval_batch_size`, `batch_size` (LeRobot default 8, D-017), `num_workers` into the calibration config; diffusion tasks also write `eval_batch_size.<task>` into protocol.yaml (D-035, the only protocol write before the freeze); commits both |
| e | 11 runs: full data x seeds 1000/1001/1002 + K = 4 random subsets (seeds 2000-2003) x seeds 1000/1001, budget 0.5; packing (2 runs at once) only after a solo full-data run used < 50% GPU and < 15 GB | one results JSON per run in `results/m0/<cal>/`, a PROGRESS.md line and a commit per run |
| f | s_seed and s_sub with 95% CIs, step curve, cost, disk, D-026 power table (n in {3, 5}, K in {8, 12}, R in {1, 2, 3}), projected launch GPU-h, proposed design | `m0_summary.md` (also appended to PROGRESS.md) |

The run is resumable: rerunning skips finished runs (executor idempotence). `--stages e,f` restarts after stage d.

**GPU-h estimate:**

GPU-h(M0) ≈ 11 × per_run_h + smoke + autoconf

- per_run_h ≤ 2.5.
- smoke + autoconf ≈ 500 × step_s + 4 × t_eval(50) + 10-episode eval, usually < 1 h.
- Upper bound: **≈ 28.5 GPU-h**, under the 36 GPU-h cap. Packing lowers it when the GPU is under-used.

## 2. M0, Task B (PushT + Diffusion Policy, D-030)

**Prerequisite:** the rcb env on hokkaido includes the `pusht` extra (`pip install -e '.[pusht]'`). The extra pins
gym-pusht 0.1.8, pymunk 6.11.1 and diffusers 0.39.0, and all three are locked in `requirements.lock` (43bc944).

```bash
scripts/m0_pipeline.sh --task b
```

Same stages, with the same estimate formula (no EGL preflight: PushT renders with pygame). D-035: Diffusion Policy samples noise at eval, so its eval batch is
fixed per task in protocol.yaml by stage d, and stage c (run after d) checks determinism at that batch only. If it
fails, the
pipeline stops by design, and Vivek decides (for example, fix the eval batch size per task in the protocol).

## 3. Mixture sources and curation scores

1. **Replay-mode scripted episodes (Task A): done on CPU** (overnight 3). `scripts/generate_scripted_replay.sh`:
   - Stage 1: ACT's scripted policy (port of tonyzhaozh/act@742c753, MIT) under ACT's simulator, mujoco 2.3.3 /
     dm_control 1.0.9, in a separate env `ACT_SIM_PYTHON`. ACT's own code fails under mujoco 3.8.1.
   - Stage 2: replay and recording in gym-aloha 0.1.5 / mujoco 3.8.1 on the CPU software renderer.
   - Generation seeds 700000-700009 (D-034); jitter sigma per D-037.
   - Output: `$ROBOCURATE_SCRATCH/generation/task_a_v1/scripted_replay`, a `labels: sidecar` source of
     task_a_v1.yaml. Regenerate it on hokkaido only if the scratch moves.
2. **Policy rollouts** (`scripts/gpu_phase_rollouts.sh --recipe <recipe> --task <task> --out <dir> --m0-run-dir
   <seed-1000 full run> --steps <S> --device cuda`).
   - The D-033 checkpoints (10/30/60/100% of S) are rolled out with LeRobot's own eval `rollout()`, recording full
     observations including camera frames (`robocurate.sim.rollout_recorder`).
   - Seeds are generation seeds (D-034): Task A 700010-700109 (after the scripted replay), Task B 700000-700099.
   - Tested on CPU with tiny random checkpoints (`--fake-checkpoints`).
   - GPU-h ≈ (100 / 200) × eval_h_per_200 per task.
3. **Build the mixtures.** Add the rollout dataset as a `labels: sidecar` source (move it out of
   `deferred_sources`), then run `build_mixture(...)` and `robocurate validate-defects`.
4. **Entrant selections** (`robocurate prepare <grid> --backend local --device cuda ...`; implemented and
   CPU-tested):
   - CPU entrants (length, the four checkers, DemInf) need only `--dataset-root`.
   - Robometer entrants (robometer_filter, rcb_score, rabc) also need `--robometer-model`
     (`scripts/prepare_gpu_scores.sh` selects them).
   - Reference-policy entrants (demo_score; gradsim_return on Task B) need `--reference-policy <M0 seed-1000 final
     checkpoint>`.
   - demo_score rolls out the plain LeRobot policy through `LeRobotRolloutBackend` and reads the rollout states;
     nothing else is needed.
   - gradsim_return (Task B only, D-036) gets the checkpoint wrapped in `LeRobotDiffusionReference`
     (`curation/lerobot_reference.py`). Rollouts are recorded with camera frames. Dataset samples are LeRobot's own
     training windows. The score is the gradient of the summed CUPID square output dotted with u, over all
     parameters, so no per-sample gradients are materialized: two ~1 GB vectors at ~2.6e8 parameters.
   - CPU-tested with a tiny random diffusion checkpoint (`tests/test_lerobot_reference.py`), including real PushT
     rollouts through LeRobot's eval `rollout()`. Not yet run at full size.
   - GPU-h = the Robometer pass plus rollouts, reported as curation cost.

## 4. Freeze (eval-v1)

1. Fix n, K and R from the M0 analysis by the rule in docs/preregistration.md section 9. This is Vivek's decision;
   the kit only proposes. Fill `n_train_seeds`, `train_seeds` and the task fields (`steps`, `per_run_gpu_h`,
   batch sizes).
2. Log the values as a deviation-log entry in the pre-registration.
3. Vivek creates `src/robocurate/eval/FROZEN` and tags `prereg-v1`. From then on, `src/robocurate/eval/`,
   `configs/protocol.yaml` and `configs/frozen/` are never edited.

## 5. Full grids

```bash
robocurate run configs/grids/task_a_v1.yaml --backend local
robocurate run configs/grids/pusht_diffusion_v0.yaml --backend local
```

Then run `robocurate report <results> --site space/`.

**GPU-h estimate per task:** GPU-h = R × n × units × per_run_h.

- units = 1 (full) + K (random) + 1 (oracle) + m (selection entrants), plus 1 + K for the weighting track (Task A
  only).
- Task A, n = 3, K = 8, R = 1, m = 9: 3 × 28 = 84 runs.
- Task B: 3 × 19 = 57 runs.
- At the 2.5 h cap that is at most 210 and 143 GPU-h. The M0 analysis prints the exact projection for every
  design.

## 6. The first GPU step

On hokkaido, as the user:

1. Check that `/share/datasets/robocurate` exists and is writable: `mkdir -p` it once, then check with `df -h`.
2. Edit `scripts/env.sh` per section 0.
3. For Task A on a multi-GPU host: `source scripts/env.sh && python -m robocurate.sim.egl_check --scan` while the GPU
   is free, then set the `MUJOCO_EGL_DEVICE_ID` it recommends.
4. Start `tmux new -s rcb-m0`.
5. Run `source scripts/env.sh && scripts/m0_pipeline.sh --task a`.
