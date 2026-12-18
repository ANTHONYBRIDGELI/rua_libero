# UR5e + simplified Robotiq 2F85

`robot.xml` 是独立可加载的 MJCF，网格均位于相邻 `meshes/`，从原始
UR5e + Robotiq 2F85 场景及其网格迁移。单位为米、弧度、千克。

- 模型基座 `ur5e_base` 位于原点。六个臂关节依次为 `shoulder_pan_joint`、
  `shoulder_lift_joint`、`elbow_joint`、`wrist_1_joint`、`wrist_2_joint`、
  `wrist_3_joint`；保留原关节轴、安装变换、范围、armature、臂惯量和碰撞。
- 夹爪去除闭链、tendon、equality、摄像机和坐标轴装饰；保留本体、pad、
  silicone_pad 和 follower 网格。两指为独立滑动关节 `left_finger` /
  `right_finger`，各自范围 `[0, 0.0425]`。`q=0` 闭合，正值打开。
  对称开合时同时给两关节相同值；净开口为 `q_left + q_right`，最大 85 mm。
- 双指刚体为 `left_pad` / `right_pad`。两者关节的 **body local** 轴均为
  `(0,1,0)`，但左指 body 绕 z 旋转 180°，因此在 gripper local 中分别向
  `-y` / `+y` 打开。滑指惯量合并原 follower 与 pad，使用平行轴定理。
- 每指精确保留原来两个 box 碰撞：半尺寸 `(0.011, 0.004, 0.009375)`，
  pad body 内中心分别为 `(0,-0.0026,0.028125)` 与
  `(0,-0.0026,0.009375)`，摩擦、solimp、solref、priority 均保持原值。
  碰撞使用 group 3，避免 Genesis 同时绘制碰撞 box 与 pad 网格产生斑驳。
- 横向导轨和滑指连接件均为纯视觉 geom，禁用碰撞。原 pad 接触面没有修改。

## TCP

固定 body 与 site 均命名为 `tcp`；Genesis 使用 `robot.get_link("tcp")`。
父体为 `base_robotiq_2f85`，局部位置 **`(0,0,0.14942)`**，旋转为单位旋转。
因此 TCP 轴与 gripper local 一致：z 向前，y 沿闭合方向。该 gripper body
相对 `base_mount` 保留原 `pos=(0,0,0.0038)`、`quat=(1,0,0,-1)`；
`base_mount` 保留 wrist_3 下原有安装变换。

推导：原 pad 起点 z 为 `0.0609+0.0375+0.01352=0.11192`，
接触面最远端为 `0.11192+0.0375=0.14942`。闭合时左右 pad body
的 y 分别为 `-0.0066` / `+0.0066`，原内接触面距 body 原点 6.6 mm，
故两指内面在 y=0 接触。对称开合时，两个最前端内接触边的中点始终为 TCP。
独立非对称开合时 TCP 仍固定，实际中点 y 为 `(q_right-q_left)/2`。

## Genesis 验证

```bash
python assets/ur5e_2f85/verify.py
```

验证 MuJoCo 编译、原臂参数与四个 pad 碰撞的一致性、Genesis CPU 加载与
8 DOF 范围、实际 box 类型/尺寸/摩擦、六组姿态 FK、0/20/85 mm 开口的
指尖中点，以及五步仿真状态的有限性。加载时使用 MJCF（无 freejoint），
基座自动固定；通过外部 morph 的位置/姿态放置到场景。

```python
robot = scene.add_entity(gs.morphs.MJCF(file=absolute_robot_xml))
scene.build()
tcp = robot.get_link('tcp')
```

保留所有命名 body；本仓库 Genesis 的 MJCF loader 不合并固定 body。
已有运动学、控制器分别见相邻 `kinematics.py` 和 `controller.py`。

### 力控制与软限位

控制器 `command(..., grip_force)` 以正力闭合、负力打开；原生 slide 的正广义力
仍为打开方向，控制器负责转换符号。左右力可独立指定。
`verify_controller.py` 覆盖倾斜基座下的重力保持、目标阶跃与双指力控制。

Genesis 的关节限位为软约束，持续施力时允许小幅越界。控制器验证中，
5 N 持续闭合时默认约束设置的越界约为 1.48 mm；设置
`RigidOptions(constraint_timeconst=0.001)`、`dt=1/240`、`substeps=4`
后约为 0.14 mm。这些数值是该验证配置下的实测，随步长、约束参数及负载变化；
MJCF 中的指关节范围始终为 `[0, 0.0425]`。
