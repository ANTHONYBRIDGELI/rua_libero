"""Check source fidelity and Genesis FK/stepping.

Run with a Python environment containing Genesis and MuJoCo. Set
``UR5E_SOURCE_XML`` to the reference MJCF path for source fidelity checks.
"""
import os
from pathlib import Path
import json
import sys

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'genesis-world'))
MODEL = Path(__file__).with_name('robot.xml')
SOURCE_XML = Path(os.environ.get('UR5E_SOURCE_XML', 'ur5e_robotiq_2f85.xml'))
ARM = ('shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
       'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint')


def check():
    model = mujoco.MjModel.from_xml_path(str(MODEL))
    source = mujoco.MjModel.from_xml_path(str(SOURCE_XML))
    assert model.nq == model.nv == 8
    assert model.neq == model.ntendon == 0
    for name in ARM:
        j, s = model.joint(name).id, source.joint(name).id
        for field in ('jnt_type', 'jnt_axis', 'jnt_pos', 'jnt_range'):
            np.testing.assert_allclose(getattr(model, field)[j], getattr(source, field)[s], atol=1e-12)
        b, sb = model.jnt_bodyid[j], source.jnt_bodyid[s]
        for field in ('body_pos', 'body_quat', 'body_mass', 'body_ipos', 'body_iquat', 'body_inertia'):
            np.testing.assert_allclose(getattr(model, field)[b], getattr(source, field)[sb], atol=1e-12)
    for side in ('left', 'right'):
        for n in (1, 2):
            g, s = model.geom(f'{side}_pad{n}').id, source.geom(f'{side}_pad{n}').id
            for field in ('geom_type', 'geom_pos', 'geom_quat', 'geom_size', 'geom_group', 'geom_friction',
                          'geom_solimp', 'geom_solref', 'geom_priority', 'geom_contype', 'geom_conaffinity'):
                np.testing.assert_allclose(getattr(model, field)[g], getattr(source, field)[s], atol=1e-12)
    import genesis as gs
    gs.init(backend=gs.cpu, logging_level='warning')
    scene = gs.Scene(show_viewer=False,
                     sim_options=gs.options.SimOptions(dt=0.002, gravity=(0, 0, 0)))
    robot = scene.add_entity(gs.morphs.MJCF(file=str(MODEL)))
    scene.build()
    assert robot.n_dofs == 8
    for name in (*ARM, 'left_finger', 'right_finger'):
        assert len(robot.get_joint(name).dofs_idx_local) == 1
    for name in ('tcp', 'left_pad', 'right_pad'):
        robot.get_link(name)
    lower, upper = robot.get_dofs_limit()
    np.testing.assert_allclose(lower.cpu().numpy(), model.jnt_range[:, 0], atol=1e-6)
    np.testing.assert_allclose(upper.cpu().numpy(), model.jnt_range[:, 1], atol=1e-6)
    for side in ('left', 'right'):
        geoms = robot.get_link(side+'_pad').geoms
        assert len(geoms) == 2, 'Only the two original pad boxes may collide'
        for geom in geoms:
            assert geom.type == gs.GEOM_TYPE.BOX
            np.testing.assert_allclose(geom.data[:3], [.022, .008, .01875], atol=1e-8)
            np.testing.assert_allclose(geom.get_friction().cpu().numpy(), 1.5, atol=1e-7)
    data, original = mujoco.MjData(model), mujoco.MjData(source)
    max_error = 0.0
    rng = np.random.default_rng(4)
    for i in range(6):
        q = np.zeros(8)
        q[:6] = rng.uniform(-1.5, 1.5, 6) if i else 0
        q[6:] = (0, 0.01, 0.0425)[i % 3]
        data.qpos[:] = q
        original.qpos[:6] = q[:6]
        mujoco.mj_forward(model, data)
        mujoco.mj_forward(source, original)
        # Base translation is the only arm FK difference from the source.
        np.testing.assert_allclose(data.xpos[model.body('wrist_3_link').id],
                                   original.xpos[source.body('wrist_3_link').id] + [.6, 0, 0], atol=1e-12)
        robot.set_dofs_position(q, zero_velocity=True)
        for name in ('ur5e_base', 'wrist_3_link', 'base_robotiq_2f85', 'tcp', 'left_pad', 'right_pad'):
            link = robot.get_link(name)
            pos = link.get_pos().cpu().numpy()
            quat = link.get_quat().cpu().numpy()
            bid = model.body(name).id
            max_error = max(max_error, float(np.max(np.abs(pos - data.xpos[bid]))))
            np.testing.assert_allclose(pos, data.xpos[bid], atol=2e-6)
            np.testing.assert_allclose(Rotation.from_quat(quat[[1, 2, 3, 0]]).as_matrix(),
                                       data.xmat[bid].reshape(3, 3), atol=2e-6)
        # Use distal INNER contact edges of the actual box, not pad origins.
        edges = []
        for side in ('left', 'right'):
            gid = model.geom(side+'_pad1').id
            local = np.array([0, -model.geom_size[gid, 1], model.geom_size[gid, 2]])
            edges.append(data.geom_xpos[gid] + data.geom_xmat[gid].reshape(3, 3) @ local)
        np.testing.assert_allclose(np.mean(edges, axis=0), data.site_xpos[model.site('tcp').id], atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(edges[0] - edges[1]), q[6] + q[7], atol=1e-12)
    robot.set_dofs_kp([1000]*6 + [100]*2)
    robot.set_dofs_kv([100]*6 + [5]*2)
    robot.control_dofs_position(q)
    for _ in range(5):
        scene.step()
    assert np.isfinite(robot.get_dofs_position().cpu().numpy()).all()
    result = dict(n_dofs=robot.n_dofs, genesis_fk_max_error_m=max_error,
                  source_arm_and_pad_match=True, tcp_gripper_local=[0, 0, .14942],
                  checked_apertures_m=[0, .02, .085], simulation_steps=5)
    print(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    check()
