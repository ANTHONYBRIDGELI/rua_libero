"""Model-exact UR5e kinematics. Metres/radians; transforms are in the arm base.

MuJoCo compiles MJCF defaults, includes, joint references and fixed transforms;
no DH approximation is used. Each instance owns mutable scratch data (not thread safe).
"""
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


ARM_JOINT_NAMES = (
    "shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
    "wrist_1_joint", "wrist_2_joint", "wrist_3_joint",
)
MODEL_PATH = Path(__file__).with_name("robot.xml")


def as_numpy(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=float)


def vector(value, length, name):
    result = as_numpy(value)
    if result.shape != (length,) or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a finite ({length},) vector")
    return result


class Kinematics:
    """``fk(q) -> T_base_tcp``; ``ik(T_base_tcp, seed) -> q[6]``.

    IK respects MJCF limits, starts at seed, then uses deterministic restarts.
    Unreachable targets raise ValueError; no approximate solution is returned.
    TCP must be fixed to the wrist, with z forward and y along finger travel.
    """

    def __init__(self, model_path=None, tcp_name=None, base_name=None):
        self.model_path = Path(model_path) if model_path is not None else MODEL_PATH
        self.model = mujoco.MjModel.from_xml_path(str(self.model_path.resolve()))
        self.data = mujoco.MjData(self.model)
        self.joint_names = ARM_JOINT_NAMES
        self.joint_ids = np.array([self.model.joint(n).id for n in self.joint_names])
        if np.any(self.model.jnt_type[self.joint_ids] != mujoco.mjtJoint.mjJNT_HINGE):
            raise ValueError("The six arm joints must be MJCF hinge joints")
        self.q_indices = self.model.jnt_qposadr[self.joint_ids].copy()
        self.dof_indices = self.model.jnt_dofadr[self.joint_ids].copy()
        first_body = self.model.jnt_bodyid[self.joint_ids[0]]
        self.base_id = (self.model.body(base_name).id if base_name is not None
                        else int(self.model.body_parentid[first_body]))
        self.base_name = self.model.body(self.base_id).name
        self.tcp_kind, self.tcp_id = self._find_tcp(tcp_name)
        self.tcp_name = mujoco.mj_id2name(self.model, self.tcp_kind, self.tcp_id)
        tcp_body = (int(self.model.site_bodyid[self.tcp_id])
                    if self.tcp_kind == mujoco.mjtObj.mjOBJ_SITE else self.tcp_id)
        chain = []
        body = tcp_body
        while body != self.base_id and body:
            start, count = self.model.body_jntadr[body], self.model.body_jntnum[body]
            chain.extend(range(start, start + count))
            body = int(self.model.body_parentid[body])
        if body != self.base_id or set(chain) != set(self.joint_ids):
            raise ValueError("TCP must lie on the six-joint arm chain with no finger joint")
        limited = self.model.jnt_limited[self.joint_ids].astype(bool)
        self.lower = np.where(limited, self.model.jnt_range[self.joint_ids, 0], -np.inf)
        self.upper = np.where(limited, self.model.jnt_range[self.joint_ids, 1], np.inf)

    def _find_tcp(self, name):
        names = (name,) if name is not None else ("tcp", "gripper")
        for candidate in names:
            for kind in (mujoco.mjtObj.mjOBJ_SITE, mujoco.mjtObj.mjOBJ_BODY):
                idx = mujoco.mj_name2id(self.model, kind, candidate)
                if idx >= 0:
                    return kind, idx
        raise ValueError(f"No fixed TCP site/body found: {names}")

    def _world_tcp(self):
        if self.tcp_kind == mujoco.mjtObj.mjOBJ_SITE:
            return self.data.site_xpos[self.tcp_id], self.data.site_xmat[self.tcp_id].reshape(3, 3)
        return self.data.xpos[self.tcp_id], self.data.xmat[self.tcp_id].reshape(3, 3)

    def fk(self, q):
        q = vector(q, 6, "q")
        self.data.qpos[:] = self.model.qpos0
        self.data.qpos[self.q_indices] = q
        mujoco.mj_kinematics(self.model, self.data)
        pos, rot = self._world_tcp()
        base_rot = self.data.xmat[self.base_id].reshape(3, 3)
        result = np.eye(4)
        result[:3, :3] = base_rot.T @ rot
        result[:3, 3] = base_rot.T @ (pos - self.data.xpos[self.base_id])
        return result

    def ik_near(self, target, seed):
        """Resolve small rigid TCP moves locally, with bounded IK as a fallback."""
        q = np.array(seed, dtype=float, copy=True)
        model, data = self.model, self.data
        jac_pos = np.empty((3, model.nv))
        jac_rot = np.empty_like(jac_pos)
        for _ in range(5):
            current = self.fk(q)
            offset = target[:3, 3] - current[:3, 3]
            tilt = Rotation.from_matrix(target[:3, :3] @ current[:3, :3].T).as_rotvec()
            error = np.r_[offset, tilt]
            if np.max(np.abs(error)) <= 1e-10:
                return q
            mujoco.mj_comPos(model, data)
            if self.tcp_kind == mujoco.mjtObj.mjOBJ_SITE:
                mujoco.mj_jacSite(model, data, jac_pos, jac_rot, self.tcp_id)
            else:
                mujoco.mj_jacBody(model, data, jac_pos, jac_rot, self.tcp_id)
            base_rot = data.xmat[self.base_id].reshape(3, 3)
            jac = np.vstack((base_rot.T @ jac_pos[:, self.dof_indices],
                             base_rot.T @ jac_rot[:, self.dof_indices]))
            try:
                delta = np.linalg.solve(jac, error)
            except np.linalg.LinAlgError:
                break
            next_q = q + delta
            if (not np.isfinite(delta).all() or np.max(np.abs(delta)) > .05
                    or np.any(next_q < self.lower) or np.any(next_q > self.upper)):
                break
            q = next_q
        return self.ik(target, seed)

    def ik(self, T, seed):
        target = as_numpy(T)
        if (target.shape != (4, 4) or not np.isfinite(target).all()
                or not np.allclose(target[3], [0, 0, 0, 1], atol=1e-8)
                or not np.allclose(target[:3, :3].T @ target[:3, :3], np.eye(3), atol=1e-7)
                or not np.isclose(np.linalg.det(target[:3, :3]), 1, atol=1e-7)):
            raise ValueError("T must be a finite rigid 4x4 transform in arm-base coordinates")
        seed = vector(seed, 6, "seed")
        # Bound unlimited hinges to one turn either side of seed for numerical stability.
        lower = np.maximum(self.lower, seed - 2 * np.pi)
        upper = np.minimum(self.upper, seed + 2 * np.pi)
        if np.any(lower >= upper):
            raise ValueError("seed is too far outside the model joint limits")

        def residual(q):
            current = self.fk(q)
            return np.r_[current[:3, 3] - target[:3, 3],
                         Rotation.from_matrix(target[:3, :3].T @ current[:3, :3]).as_rotvec()]

        rng = np.random.default_rng(0)
        best = np.inf
        for attempt in range(65):
            start = np.clip(seed, lower, upper) if attempt == 0 else rng.uniform(lower, upper)
            result = least_squares(residual, start, bounds=(lower, upper),
                                   ftol=1e-11, xtol=1e-11, gtol=1e-11, max_nfev=250)
            q = result.x
            # Select equivalent revolutions close to the supplied seed.
            shift = np.round((seed - q) / (2 * np.pi))
            shift = np.clip(shift, np.ceil((self.lower - q) / (2 * np.pi)),
                            np.floor((self.upper - q) / (2 * np.pi)))
            q = q + 2 * np.pi * shift
            err = residual(q)
            best = min(best, np.linalg.norm(err))
            if np.linalg.norm(err[:3]) < 1e-6 and np.linalg.norm(err[3:]) < 1e-6:
                return q.copy()
        raise ValueError(f"IK did not converge to target (best pose residual {best:.3g})")
