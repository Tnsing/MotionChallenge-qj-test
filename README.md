# MotionChallenge-qj-test (`QJ test`)

Official [MotionChallenge](https://motionchallenge-project.github.io/motionchallenge/) LAFAN1-40 evaluation repository for **`QJ test`** — a unified Pure SuperMimic (Differentiable WorldModel + Analytic BPTT + Differentiable Capsule Self-Collision Clearance + Native MJWarp Fine-Tuning, **Zero PPO**) controller for Unitree G1 29-DoF.

## Official LAFAN1-40 MJWarp Results (`v2.0.0`)

Verified on official `MotionChallenge-Core` (`g1-29dof-mjwarp-v1.xml`, `mujoco-warp==3.11.0`, `torch==2.14.1`, `float32`, CUDA Graph enabled) with two independent clean runs, 10-worker independent CPU MuJoCo trace recomputation (`motionchallenge-verify`), and pipeline reproduction (`motionchallenge-reproduce`):

| Run | Success | Completion | Prefix MPKPE (XY+Yaw) | Full MPKPE (XY+Yaw) | Joint MAE | Anchor Height Err | Gravity Z Err | CPU Trace Verify Max Err |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **v2.0.0 Run 1** | **40 / 40 (100.0%)** | **100.00%** | **35.80 mm** | **35.80 mm** | `0.1274 rad` | `12.44 mm` | `0.01185` | `4.60e-9` (PASS) |
| **v2.0.0 Run 2** | **40 / 40 (100.0%)** | **100.00%** | **35.80 mm** | **35.80 mm** | `0.1274 rad` | `12.45 mm` | `0.01186` | `4.33e-9` (PASS) |
| *v1.0.0 (Zero-Shot Sim2Sim)* | *28 / 40 (70.0%)* | *81.80%* | *41.32 mm* | *89.25 mm* | *0.1252 rad* | *57.25 mm* | *0.07996* | *1.59e-8 (PASS)* |

- `motionchallenge-reproduce`: **`pipeline_reproduction_passed`**, **`changed_success_motions = []`**, Run 2 − Run 1 `completion` delta = `0.0`, `mpkpe_xy_yaw_aligned` delta = `0.0021 mm`.

## Model Summary

- **Display Name**: `QJ test`
- **Track**: `lafan-g1-mjwarp-no-linear-velocity-v1` (Unitree G1 29-DoF, LAFAN1-40)
- **Observation Contract**: `proprioceptive-no-position-no-linear-velocity-v1` (`obs_mode=relative_ori99`, 10-frame proprioceptive history + 10-frame yaw-aligned future reference motion; **zero actual position, zero actual linear velocity**)
- **Architecture & Training (`2.599 GPU-hours` total on 1× NVIDIA RTX 4090, Zero PPO)**:
  - Pure SuperMimic differentiable forward world model + 32-step analytic BPTT policy optimization (**Zero PPO**).
  - **Stage 1 + Stage 2 (`1.904 GPU-h`, `46.34M` steps)**: Unified LAFAN1-40 training in Isaac Sim 5.1 with differentiable capsule self-collision clearance barrier (`SelfCollisionAwareMDP`).
  - **Stage 3 (`0.695 GPU-h`, `5,650 iters`, `29.06M` steps)**: Warm-started native Pure SuperMimic training directly inside official `mujoco-warp==3.11.0` (`g1-29dof-mjwarp-v1.xml`, real self-collision, frictionless `condim=1` non-foot contacts, `7.818 kg` torso, `0.000 mm` FK alignment, `wm_only_iters=300` WorldModel calibration before BPTT).
- **Training Data Overlap Disclosure**: Training data overlaps with LAFAN1-40 (the single unified checkpoint was trained on all 40 LAFAN1 G1 motions across Isaac Sim 5.1 and official `mujoco-warp 3.11.0`; BONES-SEED was not trained or evaluated).

## Quick Reproduction

Requires Linux x86-64, Python 3.12, [uv](https://docs.astral.sh/uv/), and an NVIDIA GPU.

```bash
git clone --recurse-submodules https://github.com/Tnsing/MotionChallenge-qj-test.git
cd MotionChallenge-qj-test
uv sync --locked

# Download LAFAN1-40 G1 CSVs to /path/to/lafan (containing g1/*.csv), then run:
uv run --locked python evaluate.py \
  --dataset lafan \
  --data /path/to/lafan \
  --output results/lafan

# Independent reproduction comparison:
uv run --locked python evaluate.py \
  --dataset lafan \
  --data /path/to/lafan \
  --output results/lafan-repeat
uv run --locked motionchallenge-reproduce results/lafan results/lafan-repeat --output reproduction.json
```

`evaluate.py` automatically downloads the pinned `policy.onnx` checkpoint from the GitHub Release, verifies its SHA256 digest, converts and validates dynamic-batch CPU/GPU parity via `MotionChallenge-Core`, runs all 40 LAFAN1 motions in MuJoCo Warp with pose trace recording, and executes independent CPU MuJoCo trace recomputation (`motionchallenge-verify`).

## Repository Layout

- `MotionChallenge-Core/` — Pinned official benchmark core submodule (unmodified).
- `tensor_adapter.py` — Batched GPU/CPU `TensorQJTest` controller (`reset(slots)`, `act(state, reference)`).
- `adapter.py` — Independent single-environment NumPy reference adapter for observation/reset parity validation.
- `convert_weights.py` — Converts pinned `policy.onnx` via `motion_challenge.networks.torch_graph` and verifies CPU/GPU parity.
- `validate_tensor.py` — Verifies single-slot vs batched observation parity, partial-slot resets, and 4096-environment batching.
- `policy.json`, `runtime.mjwarp.json`, `admission.mjwarp.json`, `provenance.json` — Pinned configurations, hashes, and provenance records.
- `validation/` — Immutable parity & verification receipts.
