"""Headless integration checks: python -m assets.ur5e_2f85.verify_controller."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "genesis-world"), str(ROOT)]

import genesis as gs
import numpy as np
from scipy.spatial.transform import Rotation

from assets.ur5e_2f85.kinematics import Kinematics, as_numpy
from assets.ur5e_2f85.controller import ArmController


def check():
    gs.init(backend=gs.cpu, logging_level="warning", precision="64")
    scene = gs.Scene(
        show_viewer=False,
        sim_options=gs.options.SimOptions(dt=1 / 240, substeps=4),
        rigid_options=gs.options.RigidOptions(enable_self_collision=False, constraint_timeconst=.001),
    )
    # A translated, tilted base catches accidental world-frame kinematics/gravity.
    robot = scene.add_entity(gs.morphs.MJCF(
        file=str(Path(__file__).with_name("robot.xml")),
        pos=(.2, -.3, .4), euler=(25, 0, 35),
    ))
    scene.build()
    kin = Kinematics()
    ctrl = ArmController(robot)

    def pose(link):
        result = np.eye(4)
        quat = as_numpy(link.get_quat())
        result[:3, :3] = Rotation.from_quat(quat[[1, 2, 3, 0]]).as_matrix()
        result[:3, 3] = as_numpy(link.get_pos())
        return result

    base, tcp = robot.get_link(kin.base_name), robot.get_link("tcp")
    rng = np.random.default_rng(42)
    fk_error = ik_error = 0.0
    for _ in range(40):
        q = rng.uniform(-2, 2, 6)
        robot.set_dofs_position(q, ctrl.arm_dofs)
        expected = np.linalg.inv(pose(base)) @ pose(tcp)
        fk_error = max(fk_error, float(abs(kin.fk(q) - expected).max()))
        solved = kin.ik(expected, rng.uniform(-2, 2, 6))
        ik_error = max(ik_error, float(abs(kin.fk(solved) - expected).max()))
    assert fk_error < 1e-9
    assert ik_error < 2e-6
    rng = np.random.default_rng(8)
    for _ in range(100):
        expected = kin.fk(rng.uniform(kin.lower, kin.upper))
        solved = kin.ik(expected, rng.uniform(-2, 2, 6))
        np.testing.assert_allclose(kin.fk(solved), expected, atol=2e-6, rtol=0)
    target = np.array([0, -1.2, 1.5, -1.8, -1.57, 0.])
    robot.set_dofs_position(target, ctrl.arm_dofs)
    robot.set_dofs_position([.025, .025], ctrl.finger_dofs)
    robot.set_dofs_velocity(np.zeros(8))
    for _ in range(480):
        force = ctrl.command(target, 5.)
        assert np.all(force[6:] == -5.)
        scene.step()
    hold_error = float(abs(as_numpy(robot.get_dofs_position(ctrl.arm_dofs)) - target).max())
    closed = as_numpy(robot.get_dofs_position(ctrl.finger_dofs))
    assert hold_error < 1e-5
    assert abs(closed).max() < .0003  # Genesis uses compliant joint limits.
    for _ in range(240):
        force = ctrl.command(target, [-5., -3.])
        np.testing.assert_array_equal(force[6:], [5., 3.])
        scene.step()
    opened = as_numpy(robot.get_dofs_position(ctrl.finger_dofs))
    assert np.min(opened) > .042
    assert np.max(opened) < .0428
    target += [.15, -.1, -.1, .1, .05, .1]
    # Also verify that scene gravity changes are picked up automatically.
    robot.solver.set_gravity([0., 0., 0.])
    for _ in range(480):
        ctrl.command(target, -2.)
        scene.step()
    step_error = float(abs(as_numpy(robot.get_dofs_position(ctrl.arm_dofs)) - target).max())
    assert step_error < 1e-5
    bad = np.eye(4)
    bad[:3, 3] = 5
    try:
        kin.ik(bad, target)
    except ValueError:
        pass
    else:
        raise AssertionError("Unreachable IK must raise ValueError")
    result = dict(genesis_fk_matrix_max_error=fk_error, ik_matrix_max_error=ik_error,
                  hold_max_error_rad=hold_error, step_max_error_rad=step_error,
                  closed_fingers_m=closed.tolist(), opened_fingers_m=opened.tolist(),
                  genesis_randomized_poses=40, full_range_ik_poses=100,
                  simulation_steps=1200, tilted_base=True,
                  unreachable_ik_rejected=True)
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    check()
