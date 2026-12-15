import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

XML_PATH = ROOT / "kuka_mujoco/mjcf/kuka_scene.xml"

SIMULATION_DURATION = 10.0

JOINT_NAMES = [
    "lbr_A1",
    "lbr_A2",
    "lbr_A3",
    "lbr_A4",
    "lbr_A5",
    "lbr_A6",
    "lbr_A7"
]

PENDULUM_NAME = "pendulum_joint"


# ============================================================
# TARGET CONFIGURATION
# ============================================================

q_eq = np.array([
    0.0,
    -np.pi / 4,
    0.0,
    np.pi / 4,
    0.0,
    0.0,
    0.0,
    0.0
])

print("\nTARGET CONFIGURATION")
print("=" * 60)

for i, name in enumerate(JOINT_NAMES):
    print(f"{name}: {np.rad2deg(q_eq[i]):+.2f} degrees")

print(f"Pendulum: {np.rad2deg(q_eq[7]):+.2f} degrees")


# ============================================================
# LOAD MUJOCO MODEL
# ============================================================

model = mujoco.MjModel.from_xml_path(str(XML_PATH))
data = mujoco.MjData(model)

dt = model.opt.timestep

assert model.nq == 8
assert model.nv == 8
assert model.nu == 7


# ============================================================
# FIND JOINT AND ACTUATOR INDICES
# ============================================================

qpos_indices = []
qvel_indices = []
actuator_indices = []
actuator_gears = []

for joint_name in JOINT_NAMES:

    joint_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        joint_name
    )

    assert joint_id >= 0, f"Joint not found: {joint_name}"

    qpos_indices.append(model.jnt_qposadr[joint_id])
    qvel_indices.append(model.jnt_dofadr[joint_id])

    matches = [
        aid for aid in range(model.nu)
        if model.actuator_trnid[aid, 0] == joint_id
    ]

    assert len(matches) == 1, (
        f"Expected one actuator for {joint_name}"
    )

    aid = matches[0]

    actuator_indices.append(aid)

    # For these hinge motors, the first gear component
    # maps control input to joint torque.
    gear = model.actuator_gear[aid, 0]

    assert abs(gear) > 1e-12

    actuator_gears.append(gear)


pendulum_id = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_JOINT,
    PENDULUM_NAME
)

assert pendulum_id >= 0

pendulum_qpos_index = model.jnt_qposadr[pendulum_id]
pendulum_qvel_index = model.jnt_dofadr[pendulum_id]


# ============================================================
# SET INITIAL CONFIGURATION
# ============================================================

mujoco.mj_resetData(model, data)

data.qpos[:] = q_eq
data.qvel[:] = 0.0

mujoco.mj_forward(model, data)


# ============================================================
# CALCULATE GRAVITY COMPENSATION TORQUES
# ============================================================

# At zero velocity, qfrc_bias contains the generalized
# forces required to compensate for gravity and other
# velocity-independent bias effects.

tau_eq = np.zeros(7)

for i in range(7):

    dof = qvel_indices[i]
    gear = actuator_gears[i]

    tau_eq[i] = data.qfrc_bias[dof] / gear


print("\nGRAVITY COMPENSATION TORQUES")
print("=" * 60)

for i, name in enumerate(JOINT_NAMES):
    print(f"{name}: {tau_eq[i]:+.4f} Nm")


# ============================================================
# EQUILIBRIUM VALIDATION
# ============================================================

data.ctrl[actuator_indices] = tau_eq

mujoco.mj_forward(model, data)

print("\nEQUILIBRIUM VALIDATION")
print("=" * 60)

print("Joint accelerations:")
print(data.qacc)

print(
    "Maximum acceleration:",
    np.max(np.abs(data.qacc))
)

if np.max(np.abs(data.qacc)) > 0.1:
    raise RuntimeError(
        "Equilibrium validation failed. "
        "Check actuator mapping, gear ratios and model."
    )

print("Equilibrium validation passed.")


# ============================================================
# PD CONTROLLER PARAMETERS
# ============================================================

# Gravity compensation + PD feedback
#
# tau = tau_eq + Kp(q_des - q) - Kd*qdot

Kp = np.array([
    150.0,
    150.0,
    100.0,
    100.0,
    50.0,
    50.0,
    30.0
])

Kd = np.array([
    25.0,
    25.0,
    20.0,
    20.0,
    10.0,
    10.0,
    5.0
])


# ============================================================
# ACTUATOR LIMITS
# ============================================================

ctrl_min = np.full(7, -np.inf)
ctrl_max = np.full(7, np.inf)

for i, aid in enumerate(actuator_indices):

    if model.actuator_ctrllimited[aid]:

        ctrl_min[i] = model.actuator_ctrlrange[aid, 0]
        ctrl_max[i] = model.actuator_ctrlrange[aid, 1]


# ============================================================
# SIMULATION
# ============================================================

print("\nSTARTING MUJOCO SIMULATION")
print("=" * 60)

with mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as viewer:

    while (
        data.time < SIMULATION_DURATION
        and viewer.is_running()
    ):

        step_start = time.perf_counter()

        # Read arm state
        q = data.qpos[qpos_indices].copy()
        qvel = data.qvel[qvel_indices].copy()

        # Position error
        error = q_eq[:7] - q

        # Wrap revolute joint errors
        error = np.arctan2(
            np.sin(error),
            np.cos(error)
        )

        # Gravity compensation + PD control
        tau = tau_eq + Kp * error - Kd * qvel

        # Apply actuator limits
        tau = np.clip(tau, ctrl_min, ctrl_max)

        # Apply control to seven KUKA joints
        data.ctrl[actuator_indices] = tau

        # Step simulation
        mujoco.mj_step(model, data)

        # Update viewer
        viewer.sync()

        # Approximately real-time simulation
        elapsed = time.perf_counter() - step_start

        if dt > elapsed:
            time.sleep(dt - elapsed)

        # Print status every second
        if int(data.time / dt) % 1000 == 0:

            current_q = data.qpos[qpos_indices]

            errors_deg = np.rad2deg(
                q_eq[:7] - current_q
            )

            print(
                f"Time: {data.time:.2f}s | "
                f"Maximum joint error: "
                f"{np.max(np.abs(errors_deg)):.4f} degrees | "
                f"Pendulum: "
                f"{np.rad2deg(data.qpos[pendulum_qpos_index]):+.4f} degrees"
            )


# ============================================================
# FINAL RESULTS
# ============================================================

final_q = data.qpos[qpos_indices]

final_error = np.rad2deg(q_eq[:7] - final_q)

print("\nSIMULATION FINISHED")
print("=" * 60)

print("Final joint positions:")

for i, name in enumerate(JOINT_NAMES):

    print(
        f"{name}: "
        f"{np.rad2deg(final_q[i]):+.4f} degrees | "
        f"Error: {final_error[i]:+.4f} degrees"
    )

print(
    "\nFinal pendulum angle:",
    np.rad2deg(data.qpos[pendulum_qpos_index]),
    "degrees"
)

print(
    "Final pendulum velocity:",
    data.qvel[pendulum_qvel_index],
    "rad/s"
)