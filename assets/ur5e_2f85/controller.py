"""Per-step torque PD control for the MJCF arm and direct finger forces."""
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .kinematics import Kinematics, as_numpy, vector


class ArmController:
    """Call command before every scene.step(); the controller never steps/reset poses.

    q_target: six radians in MJCF arm-joint order.
    finger_force: N per finger, scalar or [left, right]; positive closes.
    Returns the applied generalized forces (six Nm, then the selected finger N).
    Requires a built Genesis RigidEntity with a single environment.
    Pass finger_joint_names=() to control only the arm of the full 4-bar model;
    its gripper can then use a separate force-limited position controller.
    Forces are clipped to configured limits; default gravity follows the scene.
    Joint limits are enforced by Genesis's compliant constraint solver.
    """

    def __init__(self, robot, *, model_path=None, kp=(600, 600, 450, 100, 80, 60),
                 kd=(60, 60, 45, 12, 10, 8), gravity_compensation=True,
                 gravity=None, torque_limits=(100, 100, 100, 28, 28, 28),
                 finger_force_limit=20.0, finger_joint_names=None):
        self.robot = robot
        self.kinematics = Kinematics(model_path)
        self.kp = self._gains(kp, "kp")
        self.kd = self._gains(kd, "kd")
        self.torque_limits = self._gains(torque_limits, "torque_limits")
        self.finger_force_limit = float(finger_force_limit)
        if not np.isfinite(self.finger_force_limit) or self.finger_force_limit <= 0:
            raise ValueError("finger_force_limit must be positive and finite")
        self.gravity_enabled = bool(gravity_compensation)
        self.gravity = None if gravity is None else vector(gravity, 3, "gravity")
        self.arm_dofs = [robot.get_joint(n).dofs_idx_local[0] for n in self.kinematics.joint_names]
        self.finger_names = []
        model = self.kinematics.model
        if finger_joint_names is None:
            finger_joint_names = []
            for side in ("left", "right"):
                for name in (f"{side}_finger", f"{side}_finger_joint"):
                    if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) >= 0:
                        finger_joint_names.append(name)
                        break
                else:
                    raise ValueError(f"Missing {side}_finger slide joint")
        for name in finger_joint_names:
            idx = model.joint(name).id
            if model.jnt_type[idx] != mujoco.mjtJoint.mjJNT_SLIDE:
                raise ValueError(f"{name} must be a slide joint with q>0 opening")
            self.finger_names.append(name)
        self.finger_dofs = [robot.get_joint(n).dofs_idx_local[0] for n in self.finger_names]
        self.dofs = self.arm_dofs + self.finger_dofs
        self.base_link = robot.get_link(self.kinematics.base_name)
        self._gravity_model = mujoco.MjModel.from_xml_path(str(self.kinematics.model_path.resolve()))
        self._gravity_data = mujoco.MjData(self._gravity_model)
        # Use the actual full gripper pose for gravity, including the passive
        # 4-bar links. MJCF and Genesis DOF orders need not match.
        scalar_joints = [j for j in range(model.njnt) if model.jnt_type[j] in
                         (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE)]
        scalar_names = [model.joint(j).name for j in scalar_joints]
        self._pose_dofs = [robot.get_joint(n).dofs_idx_local[0] for n in scalar_names]
        self._pose_q_indices = model.jnt_qposadr[scalar_joints].copy()
        self._control_pose_indices = [scalar_names.index(n) for n in
                                      (*self.kinematics.joint_names, *self.finger_names)]
        mujoco.mj_kinematics(model, self.kinematics.data)
        self._xml_base_rotation = self.kinematics.data.xmat[self.kinematics.base_id].reshape(3, 3).copy()
        # Explicit force control ignores imported MJCF position/velocity gains.
        force_limits = np.r_[self.torque_limits, [self.finger_force_limit] * len(self.finger_names)]
        robot.set_dofs_force_range(-force_limits, force_limits, self.dofs)

    @staticmethod
    def _gains(value, name):
        result = as_numpy(value)
        if result.ndim == 0:
            result = np.full(6, float(result))
        result = vector(result, 6, name)
        if np.any(result < 0):
            raise ValueError(f"{name} must be nonnegative")
        return result

    def command(self, q_target, finger_force=0.0):
        target = vector(q_target, 6, "q_target")
        kin = self.kinematics
        if np.any(target < kin.lower) or np.any(target > kin.upper):
            raise ValueError("q_target exceeds MJCF joint limits")
        force = as_numpy(finger_force)
        n_fingers = len(self.finger_names)
        if force.ndim == 0:
            force = np.full(n_fingers, float(force))
        force = vector(force, n_fingers, "finger_force")
        pose = vector(as_numpy(self.robot.get_dofs_position(self._pose_dofs)).reshape(-1),
                      len(self._pose_dofs), "robot joint pose")
        q = pose[self._control_pose_indices]
        dq = vector(as_numpy(self.robot.get_dofs_velocity(self.dofs)).reshape(-1),
                    len(self.dofs), "robot joint velocity")
        tau = self.kp * (target - q[:6]) - self.kd * dq[:6]
        if self.gravity_enabled:
            model, data = self._gravity_model, self._gravity_data
            data.qpos[:] = model.qpos0
            data.qpos[self._pose_q_indices] = pose
            quat = vector(as_numpy(self.base_link.get_quat()).reshape(-1), 4, "base quaternion")
            world_base_rot = Rotation.from_quat(quat[[1, 2, 3, 0]]).as_matrix()
            gravity = (vector(as_numpy(self.robot.solver.get_gravity()).reshape(-1), 3, "scene gravity")
                       if self.gravity is None else self.gravity)
            model.opt.gravity[:] = self._xml_base_rotation @ world_base_rot.T @ gravity
            data.qvel[:] = 0
            mujoco.mj_forward(model, data)
            fraction = 1.0 - float(getattr(self.robot, "gravity_compensation", 0.0))
            tau += fraction * data.qfrc_bias[kin.dof_indices]
        applied = np.r_[np.clip(tau, -self.torque_limits, self.torque_limits),
                        -np.clip(force, -self.finger_force_limit, self.finger_force_limit)]
        self.robot.control_dofs_force(applied, self.dofs)
        return applied
