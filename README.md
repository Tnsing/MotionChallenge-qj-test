# MotionChallenge-qj-test (`QJ test`)

Official [MotionChallenge](https://motionchallenge-project.github.io/motionchallenge/) LAFAN1-40 evaluation repository for **`QJ test`** — a unified Pure SuperMimic (Differentiable WorldModel + Analytic BPTT + Differentiable Capsule Self-Collision Clearance, Zero PPO) controller for Unitree G1 29-DoF.

## Model Summary

- **Display Name**: `QJ test`
- **Track**: `lafan-g1-mjwarp-no-linear-velocity-v1` (Unitree G1 29-DoF, LAFAN1-40)
- **Observation Contract**: `proprioceptive-no-position-no-linear-velocity-v1` (`obs_mode=relative_ori99`, 10-frame proprioceptive history + 10-frame yaw-aligned future reference motion; **zero actual position, zero actual linear velocity**)
- **Architecture & Training**:
  - Pure SuperMimic differentiable forward world model + 32-step analytic BPTT policy optimization (**Zero PPO**).
  - Differentiable capsule self-collision clearance barrier (`SelfCollisionAwareMDP`) aligned with `g1-29dof-mjwarp-v1.xml` collision geometry.
  - Trained on **1× NVIDIA RTX 4090** in **1.904 GPU-hours** (`46.34M` simulation steps) in Isaac Sim 5.1, then evaluated **zero-shot Sim2Sim** in MuJoCo Warp under the exact MotionChallenge LAFAN1-40 protocol.
- **Training Data Overlap Disclosure**: Training data overlaps with LAFAN1-40 (the single unified checkpoint was trained on the 40 LAFAN1 G1 motions in Isaac Sim 5.1 and transferred zero-shot to MuJoCo Warp; BONES-SEED was not trained or evaluated).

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
