"""Validate QJ test observation assembly, partial-slot reset, ONNX/TensorGraph parity, and 4096-env batching."""
from __future__ import annotations

import argparse
import json
import pathlib
import time
import numpy as np
import torch
from onnx.reference import ReferenceEvaluator

from motion_challenge.data.prepare import prepare
from motion_challenge.resources import resource_root
from motion_challenge.sdk import DeployableStateBatch, DeployableStatePacket, ReferenceFrame
from motion_challenge.simulation.physics import World
from motion_challenge.simulation.tensor_reference import TensorMotionBank, TensorReference

from adapter import QJTestReferenceAdapter
from tensor_adapter import TensorQJTest


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    p = argparse.ArgumentParser()
    p.add_argument("--data", type=pathlib.Path, required=True)
    p.add_argument("--weights", type=pathlib.Path, required=True)
    p.add_argument("--converted", type=pathlib.Path, required=True)
    p.add_argument("--device", default="cuda:0")
    cli = p.parse_args()

    root = pathlib.Path(__file__).resolve().parent
    device = cli.device
    (root / "validation").mkdir(exist_ok=True)

    prepared = prepare("lafan", cli.data, cli.converted.parent / "prepared")
    meta = json.loads((prepared / "dataset.json").read_text())
    poses = np.load(prepared / "poses.npy", mmap_mode="r")
    world = World(resource_root() / "robots/g1-29dof-mjwarp-v1.json")
    runtime = json.loads((root / "runtime.mjwarp.json").read_text())

    # 1. Single-slot vs batched observation + ONNX ReferenceEvaluator parity (24 steps, partial reset)
    slots = 7
    bank = TensorMotionBank(np.array(poses), meta["starts"], meta["lengths"], np.full(len(meta["names"]), float(meta["fps"])), meta["names"], device)
    offsets = torch.tensor(runtime["reference_offsets_s"], device=device, dtype=torch.float64)
    refs = TensorReference(world, bank, slots * len(offsets), device)
    adapter = TensorQJTest(root, runtime, world.joint_names, slots, device, cli.converted)
    adapter.reset(torch.arange(slots, device=device))

    originals = [QJTestReferenceAdapter(root) for _ in range(slots)]
    oracle = ReferenceEvaluator(str(cli.weights))
    rng = np.random.default_rng(20261208)
    obs_max_err = 0.0
    net_max_err = 0.0

    for step in range(24):
        times = torch.tensor(np.arange(slots) * 0.031 + step * 0.02, device=device, dtype=torch.float64)[:, None] + offsets[None]
        r = refs.motion(torch.arange(slots, device=device), times)
        q = rng.normal(0.0, 0.1, (slots, 29))
        qd = rng.normal(0.0, 0.1, (slots, 29))
        quat = rng.normal(size=(slots, 4))
        quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
        omega = rng.normal(0.0, 0.1, (slots, 3))
        if step == 11:
            adapter.reset(torch.tensor([1, 4], device=device))
        state = DeployableStateBatch(
            world.joint_names,
            torch.full((slots,), step * 0.02, device=device),
            *[torch.tensor(x, device=device) for x in (q, qd, quat, omega)],
        )
        inputs = adapter.observations(state, r)
        cpu = {
            n: getattr(r, n).cpu().numpy()
            for n in (
                "requested_time_s",
                "source_time_s",
                "joint_position_rad",
                "root_position_world_m",
                "root_orientation_xyzw",
                "joint_velocity_rad_s",
                "root_linear_velocity_world_m_s",
                "root_angular_velocity_world_rad_s",
            )
        }
        expected_actions = []
        for row, ref_adapter in enumerate(originals):
            pkt = DeployableStatePacket(
                step * 0.02,
                world.joint_names,
                tuple(q[row]),
                tuple(qd[row]),
                tuple(quat[row]),
                tuple(omega[row]),
            )
            ref_frames = [
                ReferenceFrame(
                    float(cpu["requested_time_s"][row, k]),
                    float(cpu["source_time_s"][row, k]),
                    tuple(cpu["joint_position_rad"][row, k]),
                    tuple(cpu["root_position_world_m"][row, k]),
                    tuple(cpu["root_orientation_xyzw"][row, k]),
                    tuple(cpu["joint_velocity_rad_s"][row, k]),
                    tuple(cpu["root_linear_velocity_world_m_s"][row, k]),
                    tuple(cpu["root_angular_velocity_world_rad_s"][row, k]),
                )
                for k in range(len(offsets))
            ]
            if step == 0 or (step == 11 and row in (1, 4)):
                ref_adapter.reset()
            expected = ref_adapter.observations(pkt, ref_frames)
            for name, val in inputs.items():
                actual = val[row].cpu().numpy()
                obs_max_err = max(obs_max_err, float(np.max(np.abs(actual - expected[name]))))
                np.testing.assert_allclose(actual, expected[name], atol=2e-6, rtol=2e-6, err_msg=name)
            act_ref = oracle.run(["action"], {k: v[None, :] for k, v in expected.items()})[0][0]
            act_ref = np.clip(act_ref, -ref_adapter.clip, ref_adapter.clip)
            expected_actions.append(act_ref)
            ref_adapter.a_prev[:] = act_ref
        with torch.inference_mode():
            act_gpu = adapter.model(**inputs)["action"].clamp(-adapter.clip, adapter.clip).cpu().numpy()
        exp_stack = np.stack(expected_actions)
        adapter.a_prev.copy_(torch.tensor(exp_stack, device=device, dtype=torch.float64))
        net_max_err = max(net_max_err, float(np.max(np.abs(act_gpu - exp_stack))))
        np.testing.assert_allclose(act_gpu, exp_stack, atol=2e-5, rtol=2e-5)

    obs_report = {
        "status": "passed",
        "steps": 24,
        "batch": slots,
        "partial_reset_slots": [1, 4],
        "partial_reset_step": 11,
        "observation_max_abs_error": obs_max_err,
        "network_max_abs_error": net_max_err,
    }
    (root / "validation/tensor-observation-parity.json").write_text(json.dumps(obs_report, indent=2) + "\n")
    print("OBSERVATION PARITY:", json.dumps(obs_report))

    # 2. Full 4096-environment batch parity + partial reset check
    B = 4096
    check_slots = [0, 1, 2, 3, 4, 5, 4095]
    refs_big = TensorReference(world, bank, B * len(offsets), device)
    big = TensorQJTest(root, runtime, world.joint_names, B, device, cli.converted)
    big.reset(torch.arange(B, device=device))
    small = TensorQJTest(root, runtime, world.joint_names, len(check_slots), device, cli.converted)
    small.reset(torch.arange(len(check_slots), device=device))

    max_pd_err = 0.0
    act_ms = []
    cids = torch.arange(B, device=device) % len(meta["names"])
    cids_s = cids[check_slots]
    for step in range(4):
        if step == 2:
            big.reset(torch.tensor([1, 4095], device=device))
            small.reset(torch.tensor([1, len(check_slots) - 1], device=device))
        t_big = torch.full((B, 1), step * 0.02, device=device, dtype=torch.float64) + offsets[None]
        r_big = refs_big.motion(cids, t_big)
        r_small = refs.motion(cids_s, t_big[check_slots])
        q = torch.randn((B, 29), device=device) * 0.1
        qd = torch.randn((B, 29), device=device) * 0.1
        quat = torch.randn((B, 4), device=device)
        quat = quat / quat.norm(dim=-1, keepdim=True)
        omega = torch.randn((B, 3), device=device) * 0.1
        st_big = DeployableStateBatch(world.joint_names, torch.full((B,), step * 0.02, device=device), q, qd, quat, omega)
        st_small = DeployableStateBatch(
            world.joint_names,
            torch.full((len(check_slots),), step * 0.02, device=device),
            q[check_slots],
            qd[check_slots],
            quat[check_slots],
            omega[check_slots],
        )
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        cmd_big = big.act(st_big, r_big)
        torch.cuda.synchronize(device)
        act_ms.append((time.perf_counter() - t0) * 1000.0)
        cmd_small = small.act(st_small, r_small)
        err = float(torch.max(torch.abs(cmd_big[check_slots] - cmd_small)).item())
        max_pd_err = max(max_pd_err, err)
        assert err < 2e-5, f"4096-batch parity error {err}"

    batch_report = {
        "status": "passed",
        "batch": B,
        "forward_batches": [B] * 4,
        "steps": 4,
        "partial_reset_slots": [1, 4095],
        "partial_reset_step": 2,
        "independent_slots": check_slots,
        "max_pd_abs_error": max_pd_err,
        "act_ms": act_ms,
    }
    (root / "validation/full-batch-parity.json").write_text(json.dumps(batch_report, indent=2) + "\n")
    print("FULL 4096-BATCH PARITY:", json.dumps(batch_report))


if __name__ == "__main__":
    main()
