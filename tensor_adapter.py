"""QJ test (Pure SuperMimic Unified WorldModel + Analytic BPTT) batched GPU/CPU adapter.

Strictly obeys MotionChallenge `proprioceptive-no-position-no-linear-velocity-v1`:
consumes ONLY joint positions/velocities, root orientation, body-frame angular
velocity, projected gravity, previous action, reference-relative root orientation,
and future reference motion features. Zero actual position or linear velocity.
"""
from __future__ import annotations

import json
from pathlib import Path
import torch
from motion_challenge.networks.torch_graph import TensorGraph
from motion_challenge.simulation.tensor_math import conjugate, matrix, normalize, rotate


def yaw_matrix(R: torch.Tensor) -> torch.Tensor:
    """Extract pure Z-yaw rotation matrix from R (..., 3, 3)."""
    yaw = torch.atan2(R[..., 1, 0], R[..., 0, 0])
    c = torch.cos(yaw)
    s = torch.sin(yaw)
    z = torch.zeros_like(c)
    o = torch.ones_like(c)
    row0 = torch.stack((c, -s, z), dim=-1)
    row1 = torch.stack((s, c, z), dim=-1)
    row2 = torch.stack((z, z, o), dim=-1)
    return torch.stack((row0, row1, row2), dim=-2)


def mat_to_6d(R: torch.Tensor) -> torch.Tensor:
    """First two columns flattened row-major: [R00, R01, R10, R11, R20, R21]."""
    return R[..., :, :2].reshape(*R.shape[:-2], 6)


class TensorQJTest:
    def __init__(self, root, runtime, joint_names, slots, device, converted_weights):
        self.device = torch.device(device)
        cfg = json.loads((Path(root) / "policy.json").read_text(encoding="utf-8"))
        if cfg["anchor_body_name"] != "pelvis":
            raise ValueError("QJ test requires pelvis anchor")
        names = cfg["policy_joint_names"]
        self.order = [joint_names.index(n) for n in names]
        self.inverse = [names.index(n) for n in joint_names]
        self.num_joints = len(names)
        self.obs_dim = int(cfg["obs_dim"])
        self.hist_len = int(cfg["hist_len"])
        self.goal_frames = int(cfg["goal_frames"])
        self.clip = float(cfg["action_clip"])

        self.default = torch.as_tensor(cfg["default_joint_pos"], device=self.device, dtype=torch.float64)
        self.scale = torch.as_tensor(cfg["action_scale"], device=self.device, dtype=torch.float64)
        self.kp = torch.as_tensor(cfg["joint_kp"], device=self.device, dtype=torch.float64)[self.inverse]
        self.kd = torch.as_tensor(cfg["joint_kd"], device=self.device, dtype=torch.float64)[self.inverse]

        self.current = runtime["reference_offsets_s"].index(0.0)
        if self.current != 0 or len(runtime["reference_offsets_s"]) != self.goal_frames + 1:
            raise ValueError("Expected reference_offsets_s = [0.0, 0.02, ..., 0.20]")

        self.model = TensorGraph(converted_weights, device, runtime["weights_sha256"]).eval()
        self.obs_hist = torch.zeros((slots, self.hist_len, self.obs_dim), device=self.device, dtype=torch.float64)
        self.a_prev = torch.zeros((slots, self.num_joints), device=self.device, dtype=torch.float64)
        self.fresh = torch.ones(slots, device=self.device, dtype=torch.bool)

    def reset(self, slots):
        self.a_prev[slots] = 0.0
        self.obs_hist[slots] = 0.0
        self.fresh[slots] = True

    def observations(self, state, reference):
        # Strict proprioceptive state (no actual position, no actual linear velocity)
        q = state.joint_position_rad[:, self.order].double()
        qd = state.joint_velocity_rad_s[:, self.order].double()
        act_quat = normalize(state.root_orientation_xyzw.double())
        act_inv = conjugate(act_quat)
        act_R = matrix(act_quat)
        w_body = rotate(act_inv, state.root_angular_velocity_world_rad_s.double())
        g_b = -act_R[:, 2, :]

        # Reference frames: index 0 = current frame k, indices 1..10 = future frames k+1..k+10
        ref_p = reference.root_position_world_m.double()
        ref_quat = normalize(reference.root_orientation_xyzw.double())
        ref_R = matrix(ref_quat)

        rel_ori = mat_to_6d(torch.matmul(act_R.transpose(-1, -2), ref_R[:, 0]))
        o = torch.cat((q - self.default, qd, w_body, g_b, self.a_prev, rel_ori), dim=-1)

        shifted = torch.cat((self.obs_hist[:, 1:], o[:, None, :]), dim=1)
        self.obs_hist.copy_(torch.where(self.fresh[:, None, None], o[:, None, :].expand_as(self.obs_hist), shifted))
        self.fresh.zero_()

        # Goal features over future K=10 frames in current reference yaw frame
        H = yaw_matrix(ref_R[:, 0])
        Ht = H.transpose(-1, -2)
        dp = torch.einsum("nij,nkj->nki", Ht, ref_p[:, 1:] - ref_p[:, 0:1])
        rot = mat_to_6d(torch.matmul(Ht[:, None], ref_R[:, 1:]))

        req_t = reference.requested_time_s[:, 1:].double()
        src_t = reference.source_time_s[:, 1:].double()
        recorded = (req_t <= src_t + 1e-9).unsqueeze(-1)

        ref_fut_inv = conjugate(ref_quat[:, 1:])
        v_local = rotate(ref_fut_inv, reference.root_linear_velocity_world_m_s[:, 1:].double())
        w_local = rotate(ref_fut_inv, reference.root_angular_velocity_world_rad_s[:, 1:].double())
        v_local = torch.where(recorded, v_local, 0.0)
        w_local = torch.where(recorded, w_local, 0.0)
        q_fut = reference.joint_position_rad[:, 1:, self.order].double()
        qd_fut = torch.where(recorded, reference.joint_velocity_rad_s[:, 1:, self.order].double(), 0.0) * 0.1

        goal = torch.cat((dp, rot, v_local, w_local, q_fut, qd_fut), dim=-1).reshape(q.shape[0], -1)
        obs_hist_flat = self.obs_hist.reshape(q.shape[0], -1)
        return {"obs_hist": obs_hist_flat.float(), "goal": goal.float()}

    @torch.inference_mode()
    def act(self, state, reference):
        raw = self.model(**self.observations(state, reference))["action"]
        action = raw.double().clamp(-self.clip, self.clip)
        self.a_prev.copy_(action)
        target = (self.default + self.scale * action)[:, self.inverse]
        zero = torch.zeros_like(target)
        return torch.stack((target, zero, self.kp.expand_as(target), self.kd.expand_as(target), zero), dim=1).float()
