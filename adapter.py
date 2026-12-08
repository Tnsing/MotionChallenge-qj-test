"""Independent single-environment NumPy reference adapter for QJ test parity validation."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np


def _norm_q(q: np.ndarray) -> np.ndarray:
    return q / max(float(np.linalg.norm(q)), 1e-15)


def _quat_xyzw_to_mat(q: np.ndarray) -> np.ndarray:
    x, y, z, w = _norm_q(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _yaw_mat(R: np.ndarray) -> np.ndarray:
    yaw = float(np.arctan2(R[1, 0], R[0, 0]))
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _mat_to_6d(R: np.ndarray) -> np.ndarray:
    return R[..., :, :2].reshape(R.shape[:-2] + (6,))


class QJTestReferenceAdapter:
    """Single-slot NumPy observation builder used to independently verify TensorQJTest."""

    def __init__(self, root: Path):
        cfg = json.loads((Path(root) / "policy.json").read_text(encoding="utf-8"))
        self.names = cfg["policy_joint_names"]
        self.default = np.asarray(cfg["default_joint_pos"], dtype=np.float64)
        self.scale = np.asarray(cfg["action_scale"], dtype=np.float64)
        self.kp = np.asarray(cfg["joint_kp"], dtype=np.float64)
        self.kd = np.asarray(cfg["joint_kd"], dtype=np.float64)
        self.clip = float(cfg["action_clip"])
        self.hist_len = int(cfg["hist_len"])
        self.obs_dim = int(cfg["obs_dim"])
        self.goal_frames = int(cfg["goal_frames"])
        self.obs_hist = np.zeros((self.hist_len, self.obs_dim), dtype=np.float64)
        self.a_prev = np.zeros(len(self.names), dtype=np.float64)
        self.fresh = True

    def reset(self) -> None:
        self.obs_hist[:] = 0.0
        self.a_prev[:] = 0.0
        self.fresh = True

    def observations(self, state, reference) -> dict[str, np.ndarray]:
        order = [state.joint_names.index(n) for n in self.names]
        q = np.asarray(state.joint_position_rad, dtype=np.float64)[order]
        qd = np.asarray(state.joint_velocity_rad_s, dtype=np.float64)[order]
        act_R = _quat_xyzw_to_mat(np.asarray(state.root_orientation_xyzw, dtype=np.float64))
        w_world = np.asarray(state.root_angular_velocity_world_rad_s, dtype=np.float64)
        w_body = act_R.T @ w_world
        g_b = -act_R[2, :]

        ref_R0 = _quat_xyzw_to_mat(np.asarray(reference[0].root_orientation_xyzw, dtype=np.float64))
        rel_ori = _mat_to_6d(act_R.T @ ref_R0)
        o = np.concatenate([q - self.default, qd, w_body, g_b, self.a_prev, rel_ori])

        if self.fresh:
            self.obs_hist[:] = o[None, :]
            self.fresh = False
        else:
            self.obs_hist[:-1] = self.obs_hist[1:]
            self.obs_hist[-1] = o

        H = _yaw_mat(ref_R0)
        Ht = H.T
        p0 = np.asarray(reference[0].root_position_world_m, dtype=np.float64)
        goal_parts = []
        for k in range(1, self.goal_frames + 1):
            rf = reference[k]
            pk = np.asarray(rf.root_position_world_m, dtype=np.float64)
            Rk = _quat_xyzw_to_mat(np.asarray(rf.root_orientation_xyzw, dtype=np.float64))
            dp = Ht @ (pk - p0)
            rot = _mat_to_6d(Ht @ Rk)
            recorded = rf.requested_time_s <= rf.source_time_s + 1e-9
            v_loc = (Rk.T @ np.asarray(rf.root_linear_velocity_world_m_s, dtype=np.float64)) if recorded else np.zeros(3)
            w_loc = (Rk.T @ np.asarray(rf.root_angular_velocity_world_rad_s, dtype=np.float64)) if recorded else np.zeros(3)
            qk = np.asarray(rf.joint_position_rad, dtype=np.float64)[order]
            qdk = (np.asarray(rf.joint_velocity_rad_s, dtype=np.float64)[order] * 0.1) if recorded else np.zeros(len(order))
            goal_parts.append(np.concatenate([dp, rot, v_loc, w_loc, qk, qdk]))
        goal = np.concatenate(goal_parts)
        return {
            "obs_hist": self.obs_hist.reshape(-1).astype(np.float32),
            "goal": goal.astype(np.float32),
        }
