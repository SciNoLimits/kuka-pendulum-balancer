import mujoco
import numpy as np
import csv
from pathlib import Path
import mujoco.viewer
import time


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

XML_PATH = ROOT / "kuka_mujoco/mjcf/kuka_scene.xml"
LQR_PATH = ROOT / "lqr_controller_data.npz"

RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

CSV_PATH = RESULTS_DIR / "lqr_simulation.csv"

SIMULATION_DURATION = 10.0
PENDULUM_PERTURBATION = np.deg2rad(20.0)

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
# LOAD LQR DATA
# ============================================================

controller = np.load(LQR_PATH)

Kd = controller["Kd"]
tau_eq = controller["tau_eq"]
q_eq = controller["q_eq"]

print("\nLQR CONTROLLER")
print("=" * 60)

print("Kd shape:", Kd.shape)
print("Equilibrium torque shape:", tau_eq.shape)
print("Equilibrium configuration:", q_eq)


# ============================================================
# LOAD MUJOCO MODEL
# ============================================================

model = mujoco.MjModel.from_xml_path(str(XML_PATH))
data = mujoco.MjData(model)

dt = model.opt.timestep

print("\nMUJOCO MODEL")
print("=" * 60)

print("Number of joints:", model.njnt)
print("Number of qpos:", model.nq)
print("Number of qvel:", model.nv)
print("Number of actuators:", model.nu)
print("Timestep:", dt)
print("Gravity:", model.opt.gravity)


# ============================================================
# VALIDATE MODEL DIMENSIONS
# ============================================================

assert model.nq == 8
assert model.nv == 8
assert model.nu == 7

assert Kd.shape == (7, 16)
assert tau_eq.shape == (7,)
assert q_eq.shape == (8,)


# ============================================================
# FIND JOINT AND ACTUATOR INDICES
# ============================================================

joint_qpos_indices = []
joint_qvel_indices = []
actuator_indices = []

for joint_name in JOINT_NAMES:

    joint_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        joint_name
    )

    assert joint_id >= 0, f"Joint not found: {joint_name}"

    joint_qpos_indices.append(
        model.jnt_qposadr[joint_id]
    )

    joint_qvel_indices.append(
        model.jnt_dofadr[joint_id]
    )

    matching_actuators = []

    for actuator_id in range(model.nu):

        target_joint_id = model.actuator_trnid[
            actuator_id, 0
        ]

        if target_joint_id == joint_id:
            matching_actuators.append(actuator_id)

    assert len(matching_actuators) == 1, (
        f"Expected exactly one actuator for {joint_name}"
    )

    actuator_indices.append(matching_actuators[0])


pendulum_id = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_JOINT,
    PENDULUM_NAME
)

assert pendulum_id >= 0

pendulum_qpos_index = model.jnt_qposadr[pendulum_id]
pendulum_qvel_index = model.jnt_dofadr[pendulum_id]


print("\nACTUATOR MAPPING")
print("=" * 60)

for i, name in enumerate(JOINT_NAMES):
    print(
        f"{name}: actuator={actuator_indices[i]}, "
        f"qpos={joint_qpos_indices[i]}, "
        f"qvel={joint_qvel_indices[i]}"
    )


# ============================================================
# CHECK ACTUATOR LIMITS
# ============================================================

ctrl_min = np.full(7, -np.inf)
ctrl_max = np.full(7, np.inf)

for i, actuator_id in enumerate(actuator_indices):

    if model.actuator_ctrllimited[actuator_id]:

        ctrl_min[i] = model.actuator_ctrlrange[
            actuator_id, 0
        ]

        ctrl_max[i] = model.actuator_ctrlrange[
            actuator_id, 1
        ]


print("\nACTUATOR CONTROL LIMITS")
print("=" * 60)

for i, name in enumerate(JOINT_NAMES):
    print(
        f"{name}: [{ctrl_min[i]}, {ctrl_max[i]}]"
    )


# ============================================================
# EQUILIBRIUM VALIDATION
# ============================================================

print("\nEQUILIBRIUM VALIDATION")
print("=" * 60)

test_data = mujoco.MjData(model)

test_data.qpos[:] = q_eq
test_data.qvel[:] = 0.0

test_data.ctrl[actuator_indices] = tau_eq

mujoco.mj_forward(model, test_data)

print("Generalized acceleration at equilibrium:")
print(test_data.qacc)

equilibrium_acceleration_error = np.max(
    np.abs(test_data.qacc)
)

print(
    "Maximum equilibrium acceleration:",
    equilibrium_acceleration_error
)

if equilibrium_acceleration_error > 0.1:

    raise RuntimeError(
        "Equilibrium validation failed. "
        "Check Pinocchio/MuJoCo model consistency, "
        "gravity and torque conventions before proceeding."
    )

print("Equilibrium validation passed.")


# ============================================================
# RESET SIMULATION AND INTRODUCE PERTURBATION
# ============================================================

mujoco.mj_resetData(model, data)

data.qpos[:] = q_eq
data.qvel[:] = 0.0

data.qpos[pendulum_qpos_index] += PENDULUM_PERTURBATION

mujoco.mj_forward(model, data)

print("\nINITIAL CONDITIONS")
print("=" * 60)

print("Pendulum initial angle:",
      np.rad2deg(data.qpos[pendulum_qpos_index]), "degrees")


# ============================================================
# LOGGING
# ============================================================

headers = (
    ["time"]
    + [f"q_{name}" for name in JOINT_NAMES]
    + ["q_pendulum"]
    + [f"v_{name}" for name in JOINT_NAMES]
    + ["v_pendulum"]
    + [f"tau_{name}" for name in JOINT_NAMES]
)

saturation_count = np.zeros(7, dtype=int)

torque_min = np.full(7, np.inf)
torque_max = np.full(7, -np.inf)


# ============================================================
# LQR CONTROL LOOP WITH MUJOCO VIEWER
# ============================================================

print("\nSTARTING SIMULATION")
print("=" * 60)

with open(CSV_PATH, "w", newline="") as file:

    writer = csv.writer(file)
    writer.writerow(headers)

    with mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as viewer:

        while (
            data.time < SIMULATION_DURATION
            and viewer.is_running()
        ):

            step_start = time.perf_counter()

            # ------------------------------------------------
            # READ STATE
            # ------------------------------------------------

            q = data.qpos.copy()
            qvel = data.qvel.copy()

            # ------------------------------------------------
            # CALCULATE STATE ERROR
            # ------------------------------------------------

            dq = q - q_eq

            dq = np.arctan2(
                np.sin(dq),
                np.cos(dq)
            )

            dqdot = qvel.copy()

            x = np.concatenate((dq, dqdot))

            # ------------------------------------------------
            # DISCRETE-TIME LQR
            # ------------------------------------------------

            tau_raw = tau_eq - Kd @ x

            # ------------------------------------------------
            # ACTUATOR SATURATION
            # ------------------------------------------------

            tau = np.clip(
                tau_raw,
                ctrl_min,
                ctrl_max
            )

            saturation_count += (
                np.abs(tau_raw - tau) > 1e-9
            )

            torque_min = np.minimum(torque_min, tau)
            torque_max = np.maximum(torque_max, tau)

            # ------------------------------------------------
            # APPLY TORQUES
            # ------------------------------------------------

            data.ctrl[actuator_indices] = tau

            # ------------------------------------------------
            # LOG DATA
            # ------------------------------------------------

            writer.writerow(
                [data.time]
                + list(q[:7])
                + [q[7]]
                + list(qvel[:7])
                + [qvel[7]]
                + list(tau)
            )

            # ------------------------------------------------
            # STEP SIMULATION
            # ------------------------------------------------

            mujoco.mj_step(model, data)

            # Update graphical viewer
            viewer.sync()

            # Maintain approximately real-time simulation
            elapsed = time.perf_counter() - step_start
            remaining = dt - elapsed

            if remaining > 0:
                time.sleep(remaining)

            # ------------------------------------------------
            # PRINT STATUS
            # ------------------------------------------------

            if int(data.time / dt) % 1000 == 0:

                pendulum_angle = np.rad2deg(
                    data.qpos[pendulum_qpos_index]
                )

                print(
                    f"Time: {data.time:.2f}s | "
                    f"Pendulum: {pendulum_angle:+.4f} deg"
                )


# ============================================================
# RESULTS
# ============================================================

print("\nSIMULATION FINISHED")
print("=" * 60)

print(
    "Final pendulum angle:",
    np.rad2deg(data.qpos[pendulum_qpos_index]),
    "degrees"
)

print(
    "Final pendulum angular velocity:",
    data.qvel[pendulum_qvel_index],
    "rad/s"
)

print("\nTORQUE STATISTICS")

for i, name in enumerate(JOINT_NAMES):

    print(
        f"{name}: "
        f"min={torque_min[i]:.4f} Nm, "
        f"max={torque_max[i]:.4f} Nm, "
        f"saturation steps={saturation_count[i]}"
    )

print("\nCSV saved to:", CSV_PATH)