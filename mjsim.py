import mujoco

xml_path = "kuka_mujoco/mjcf/kuka_scene.xml"

model = mujoco.MjModel.from_xml_path(xml_path)

print("\nMUJOCO MODEL INFORMATION")
print("=" * 60)

print("Number of joints:", model.njnt)
print("Number of qpos:", model.nq)
print("Number of qvel:", model.nv)
print("Number of actuators:", model.nu)

print("\nJOINTS")
for i in range(model.njnt):
    name = mujoco.mj_id2name(
        model, mujoco.mjtObj.mjOBJ_JOINT, i
    )
    print(
        i, name,
        "qpos address:", model.jnt_qposadr[i],
        "qvel address:", model.jnt_dofadr[i]
    )

print("\nACTUATORS")
for i in range(model.nu):
    name = mujoco.mj_id2name(
        model, mujoco.mjtObj.mjOBJ_ACTUATOR, i
    )
    joint_id = model.actuator_trnid[i, 0]
    joint_name = mujoco.mj_id2name(
        model, mujoco.mjtObj.mjOBJ_JOINT, joint_id
    )
    print(i, name, "->", joint_name)

print("\nTIMESTEP:", model.opt.timestep)