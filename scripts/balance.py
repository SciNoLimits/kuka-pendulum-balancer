import time
import numpy as np
import mujoco
import mujoco.viewer
from scipy.linalg import solve_discrete_are
from pathlib import Path
import matplotlib.pyplot as plt

# 1. Load model and initialize data
ROOT = Path("/home/scinolimits/robotics/robot_modeling_and_simulation/pb_ws/src/kuka-pendulum-balancer")
XML_PATH = ROOT / "kuka_mujoco/mjcf/kuka_scene.xml"

model = mujoco.MjModel.from_xml_path(str(XML_PATH))
data = mujoco.MjData(model)
dt = model.opt.timestep

q_eq = np.array([0.0, -np.pi / 4, 0.0, np.pi / 4, 0.0, 0.0, 0.0, 0.0])
Kp = np.array([250.0, 200.0, 200.0, 150.0, 100.0, 50.0, 20.0])
Kd = np.array([25.0, 20.0, 20.0, 15.0, 10.0, 5.0, 2.0])

# 2. Compute Exact Riccati LQR Gains via MuJoCo Finite-Difference Linearization
def compute_mujoco_lqr(model, q_upright):
    d_lin = mujoco.MjData(model)
    d_lin.qpos[:] = q_upright
    d_lin.qvel[:] = 0.0
    mujoco.mj_forward(model, d_lin)

    # Set equilibrium gravity compensation torques at upright
    d_lin.ctrl[:7] = d_lin.qfrc_bias[:7]

    nx = 2 * model.nv  # 16 states: [qpos(8), qvel(8)]
    nu = model.nu      # 7 actuators
    A_full = np.zeros((nx, nx))
    B_full = np.zeros((nx, nu))

    # Linearize discrete dynamics x_{k+1} = A_d x_k + B_d u_k around upright
    mujoco.mjd_transitionFD(model, d_lin, 1e-6, True, A_full, B_full, None, None)

    # Extract 4-state subsystem: x = [phi (0), theta (7), phi_dot (8), theta_dot (15)]
    s_idx = [0, 7, 8, 15]
    A_d = A_full[np.ix_(s_idx, s_idx)]
    B_d = B_full[np.ix_(s_idx, [0])]  # Input u = tau_A1 (actuator 0)

    # Solve Discrete Algebraic Riccati Equation (DARE)
    Q = np.diag([25.0, 120.0, 4.0, 12.0])
    R = np.array([[0.05]])
    P = solve_discrete_are(A_d, B_d, Q, R)
    K_lqr = (np.linalg.inv(R + B_d.T @ P @ B_d) @ (B_d.T @ P @ A_d)).flatten()

    print("MuJoCo Analytical Riccati LQR Gains K [phi, theta, dphi, dtheta]:", np.round(K_lqr, 3))
    return K_lqr

q_upright = q_eq.copy()
q_upright[7] = np.pi
K_lqr = compute_mujoco_lqr(model, q_upright)

# Start hanging down with perturbation
data.qpos[:7] = q_eq[:7]
data.qpos[7] = 0.05
data.qvel[7] = 1.0
mujoco.mj_forward(model, data)

flange_body_id = 8
R_arm = np.hypot(data.xpos[flange_body_id][0], data.xpos[flange_body_id][1])

m_p, l_p, I_pivot, g = 0.220000, 0.230556, 0.011714, 9.81
E_scale = m_p * g * l_p
theta_eq = np.pi
phi_des, phi_dot_des = 0.0, 0.0

# 3. Hybrid Swing-Up + Riccati LQR Controller
def kuka_riccati_lqr_controller(model, data):
    global phi_des, phi_dot_des
    dt = model.opt.timestep

    phi = data.qpos[0]
    phi_dot = data.qvel[0]
    theta = np.arctan2(np.sin(data.qpos[7] - theta_eq), np.cos(data.qpos[7] - theta_eq))
    theta_dot = data.qvel[7]

    E = 0.5 * I_pivot * (theta_dot ** 2) + E_scale * (np.cos(theta) - 1.0)
    E_norm = E / E_scale

    # Mode 1: Discrete Riccati LQR Balance
    if abs(theta) < np.deg2rad(35) and abs(theta_dot) < 6.0:
        x_state = np.array([phi, theta, phi_dot, theta_dot])
        delta_tau_a1 = -float(K_lqr @ x_state)

        q_target = q_eq[:7].copy()
        error = np.arctan2(np.sin(q_target - data.qpos[:7]), np.cos(q_target - data.qpos[:7]))
        tau = data.qfrc_bias[:7] + Kp * error - Kd * data.qvel[:7]

        tau[0] = data.qfrc_bias[0] + np.clip(delta_tau_a1, -120.0, 120.0)
        return tau
    else:
        # Mode 2: Energy-Shaping Swing-Up
        if E_norm < -0.05:
            pump_term = (-3.0 / R_arm) * E_norm * np.sign(theta_dot * np.cos(theta))
        else:
            pump_term = (5.0 / R_arm) * np.tanh(E_norm) * np.sign(theta_dot * np.cos(theta))

        phi_ddot = pump_term - 12.0 * phi_des - 3.0 * phi_dot_des
        phi_dot_des = np.clip(phi_dot_des + phi_ddot * dt, -2.5, 2.5)
        phi_des = np.clip(phi_des + phi_dot_des * dt, -np.deg2rad(45), np.deg2rad(45))

        q_target = q_eq[:7].copy()
        q_target[0] = phi_des
        qvel_target = np.zeros(7)
        qvel_target[0] = phi_dot_des

        error = np.arctan2(np.sin(q_target - data.qpos[:7]), np.cos(q_target - data.qpos[:7]))
        vel_error = qvel_target - data.qvel[:7]
        return data.qfrc_bias[:7] + Kp * error + Kd * vel_error

# 4. Run Simulation with Viewer
SIMULATION_DURATION = 10.0
simulation_steps = int(SIMULATION_DURATION / dt)
simulation_time, joint_positions, joint_velocities, pendulum_angle, control_torques = [], [], [], [], []

try:
    with mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as viewer:
        for step in range(simulation_steps):
            if not viewer.is_running():
                break

            tau = kuka_riccati_lqr_controller(model, data)
            data.ctrl[:7] = tau
            mujoco.mj_step(model, data)

            simulation_time.append(data.time)
            joint_positions.append(data.qpos[:7].copy())
            joint_velocities.append(data.qvel[:7].copy())
            pendulum_angle.append(data.qpos[7])
            control_torques.append(tau.copy())

            if step % 10 == 0:
                viewer.sync()
            time.sleep(dt)
finally:
    print("Simulated time:", data.time)
    t = np.array(simulation_time)
    a1_deg = np.rad2deg(np.array(joint_positions)[:, 0])
    pend_deg = np.rad2deg(np.unwrap(np.array(pendulum_angle)))
    tau_a1 = np.array(control_torques)[:, 0]

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    axes[0].plot(t, pend_deg, label="Pendulum Angle (deg)")
    axes[0].axhline(180, color="r", linestyle="--", label="Upright (180°)")
    axes[0].set_ylabel("Pendulum (deg)")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(t, a1_deg, color="g", label="Joint A1 Angle (deg)")
    axes[1].axhline(0, color="k", linestyle="--", alpha=0.5)
    axes[1].set_ylabel("A1 Angle (deg)")
    axes[1].legend()
    axes[1].grid(True)

    axes[2].plot(t, tau_a1, color="purple", label="A1 Control Torque (Nm)")
    axes[2].set_ylabel("Torque (Nm)")
    axes[2].set_xlabel("Time (s)")
    axes[2].legend()
    axes[2].grid(True)

    plt.tight_layout()
    plt.savefig("pendulum_riccati_lqr.png", dpi=150)
    print("Saved pendulum_riccati_lqr.png")
