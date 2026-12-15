import numpy as np
import pinocchio as pin

np.set_printoptions(precision=6, suppress=True)

# --------------------------------------------------
# 1. Load model
# --------------------------------------------------

mjcf_path = (
    "/home/scinolimits/robotics/robot_modeling_and_simulation/"
    "pb_ws/src/kuka-pendulum-balancer/kuka_mujoco/mjcf/kuka_mjcf.xml"
)

models = pin.buildModelsFromMJCF(mjcf_path)
model = models[0]
data = model.createData()

nq = model.nq
nv = model.nv
nu = 7

# --------------------------------------------------
# 2. Equilibrium configuration
# --------------------------------------------------

q0 = pin.neutral(model)

keyframe_qpos = np.array([
    0.0, 1.5707963, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0
])

for joint_id in range(1, model.njoints):
    q0[model.idx_qs[joint_id]] = keyframe_qpos[joint_id - 1]

v0 = np.zeros(nv)

# --------------------------------------------------
# 3. Actuation selection matrix
# --------------------------------------------------

S = np.zeros((nv, nu))
S[:nu, :] = np.eye(nu)

# --------------------------------------------------
# 4. Equilibrium dynamics
# --------------------------------------------------

M = pin.crba(model, data, q0)
M = np.triu(M) + np.triu(M, 1).T

h0 = pin.nonLinearEffects(model, data, q0, v0)

# Nominal actuator torques
tau_eq = np.linalg.solve(S.T @ S, S.T @ h0)

equilibrium_residual = S @ tau_eq - h0

print("Equilibrium torques:")
print(tau_eq)

print("\nEquilibrium residual:")
print(equilibrium_residual)

print("Residual norm:", np.linalg.norm(equilibrium_residual))

# --------------------------------------------------
# 5. Calculate dh/dq
# --------------------------------------------------

epsilon = 1e-6

Kq = np.zeros((nv, nv))
Kv = np.zeros((nv, nv))

for i in range(nv):

    # Position perturbation in tangent space
    dq = np.zeros(nv)
    dq[i] = epsilon

    q_plus = pin.integrate(model, q0, dq)
    q_minus = pin.integrate(model, q0, -dq)

    h_plus = pin.nonLinearEffects(
        model, model.createData(), q_plus, v0
    )

    h_minus = pin.nonLinearEffects(
        model, model.createData(), q_minus, v0
    )

    Kq[:, i] = (h_plus - h_minus) / (2.0 * epsilon)

    # Velocity perturbation
    v_plus = v0.copy()
    v_minus = v0.copy()

    v_plus[i] += epsilon
    v_minus[i] -= epsilon

    h_plus = pin.nonLinearEffects(
        model, model.createData(), q0, v_plus
    )

    h_minus = pin.nonLinearEffects(
        model, model.createData(), q0, v_minus
    )

    Kv[:, i] = (h_plus - h_minus) / (2.0 * epsilon)

# --------------------------------------------------
# 6. Construct A and B
# --------------------------------------------------

A = np.zeros((2 * nv, 2 * nv))
B = np.zeros((2 * nv, nu))

A[:nv, nv:] = np.eye(nv)

A[nv:, :nv] = -np.linalg.solve(M, Kq)
A[nv:, nv:] = -np.linalg.solve(M, Kv)

B[nv:, :] = np.linalg.solve(M, S)

# --------------------------------------------------
# 7. Results
# --------------------------------------------------

print("\nKq = dh/dq:")
print(Kq)

print("\nKv = dh/dv:")
print(Kv)

print("\nA matrix shape:", A.shape)
print("B matrix shape:", B.shape)

print("\nA matrix:")
print(A)

print("\nB matrix:")
print(B)

print("\nOpen-loop eigenvalues:")
print(np.linalg.eigvals(A))

from scipy.linalg import svdvals

# --------------------------------------------------
# 8. Controllability analysis
# --------------------------------------------------

print("\nCONTROLLABILITY ANALYSIS")
print("=" * 50)

# Build controllability matrix
C = B.copy()

A_power = np.eye(A.shape[0])

for i in range(1, A.shape[0]):
    A_power = A_power @ A
    C = np.hstack((C, A_power @ B))

singular_values = svdvals(C)

print("Controllability matrix shape:", C.shape)

print("\nSingular values:")
print(singular_values)

print("\nNumerical rank:")
print(np.linalg.matrix_rank(C))

# --------------------------------------------------
# 9. PBH stabilizability test
# --------------------------------------------------

print("\nPBH STABILIZABILITY TEST")
print("=" * 50)

eigenvalues = np.linalg.eigvals(A)

for eigenvalue in eigenvalues:

    if eigenvalue.real >= -1e-7:

        pbh_matrix = np.hstack((
            eigenvalue * np.eye(A.shape[0]) - A,
            B
        ))

        s = svdvals(pbh_matrix)

        print(
            f"Eigenvalue: {eigenvalue: .6f} | "
            f"Smallest singular value: {s[-1]:.6e}"
        )

import numpy as np
from scipy.linalg import solve_continuous_are, eigvals

# State ordering:
# [A1, A2, A3, A4, A5, A6, A7, pendulum,
#  A1_dot, A2_dot, A3_dot, A4_dot, A5_dot, A6_dot, A7_dot, pendulum_dot]

Q = np.diag([
    10, 10, 10, 10, 10, 10, 10, 500,  # Position errors
     1,  1,  1,  1,  1,  1,  1,  50   # Velocities
])

R = np.eye(7) * 1.0

# Solve the continuous-time algebraic Riccati equation
P = solve_continuous_are(A, B, Q, R)

# Calculate LQR gain
K = np.linalg.solve(R, B.T @ P)

# Closed-loop system
A_cl = A - B @ K

print("LQR gain shape:", K.shape)
print("Closed-loop eigenvalues:")
print(eigvals(A_cl))

print("\nMaximum real part:")
print(np.max(np.real(eigvals(A_cl))))


print("\nLQR GAIN MATRIX")
print("=" * 60)

joint_names = [
    "lbr_A1",
    "lbr_A2",
    "lbr_A3",
    "lbr_A4",
    "lbr_A5",
    "lbr_A6",
    "lbr_A7"
]

for i, name in enumerate(joint_names):
    print(f"\n{name}:")
    print(K[i, :])

print("\nMaximum absolute gain:", np.max(np.abs(K)))
print("Minimum gain:", np.min(K))
print("Maximum gain:", np.max(K))


print("\nEQUILIBRIUM TORQUE CHECK")
print("=" * 60)

for i, name in enumerate(joint_names):
    print(
        f"{name}: "
        f"{tau_eq[i]:.4f} Nm"
    )

import numpy as np

# Equilibrium state
x = np.zeros(16)

# Introduce 2-degree pendulum position perturbation
x[7] = np.deg2rad(2.0)

# Calculate feedback torque
delta_tau = -K @ x

# Total commanded torque
tau_command = tau_eq + delta_tau

print("\n2-DEGREE PENDULUM PERTURBATION")
print("=" * 60)

for i, name in enumerate(joint_names):
    print(
        f"{name}: "
        f"Feedback = {delta_tau[i]:8.4f} Nm | "
        f"Total = {tau_command[i]:8.4f} Nm"
    )

print("\nMaximum commanded torque:",
      np.max(np.abs(tau_command)))

x = np.zeros(16)

# Pendulum angular velocity perturbation
x[15] = np.deg2rad(2.0)

delta_tau = -K @ x
tau_command = tau_eq + delta_tau

print("\n2-DEGREE/S PENDULUM VELOCITY PERTURBATION")
print("=" * 60)

for i, name in enumerate(joint_names):
    print(
        f"{name}: "
        f"Feedback = {delta_tau[i]:8.4f} Nm | "
        f"Total = {tau_command[i]:8.4f} Nm"
    )

from scipy.linalg import expm
import numpy as np

dt = 0.001

# Exact discretization for the linearized continuous-time system
# Assumes zero-order hold on the torque input.

n = A.shape[0]
m = B.shape[1]

M = np.zeros((n + m, n + m))

M[:n, :n] = A
M[:n, n:] = B

Md = expm(M * dt)

Ad = Md[:n, :n]
Bd = Md[:n, n:]

# Discrete-time closed-loop system
Acl = Ad - Bd @ K

discrete_eigenvalues = np.linalg.eigvals(Acl)

print("\nDISCRETE-TIME CLOSED-LOOP EIGENVALUES")
print("=" * 60)

for eig in discrete_eigenvalues:
    print(f"{eig.real:+.8f} {eig.imag:+.8f}j")

print("\nMaximum eigenvalue magnitude:",
      np.max(np.abs(discrete_eigenvalues)))

print("Discrete-time stable:",
      np.max(np.abs(discrete_eigenvalues)) < 1.0)
print("==============================================================="*10)

import numpy as np
from scipy.linalg import solve_discrete_are

# Discrete-time LQR
# Approximation of the continuous-time cost over one sample.
Qd = Q * dt
Rd = R * dt

# Solve discrete algebraic Riccati equation
P = solve_discrete_are(Ad, Bd, Qd, Rd)

# Calculate discrete-time feedback gain
Kd = np.linalg.solve(
    Rd + Bd.T @ P @ Bd,
    Bd.T @ P @ Ad
)

print("\nDISCRETE-TIME LQR GAIN")
print("=" * 60)
print("Kd shape:", Kd.shape)

# Closed-loop discrete system
Acl_d = Ad - Bd @ Kd

eig_d = np.linalg.eigvals(Acl_d)

print("\nDISCRETE-TIME CLOSED-LOOP EIGENVALUES")
for eig in eig_d:
    print(f"{eig.real:+.8f} {eig.imag:+.8f}j")

max_eig = np.max(np.abs(eig_d))

print("\nMaximum eigenvalue magnitude:", max_eig)
print("Discrete-time stable:", max_eig < 1.0)

import numpy as np

q_eq = np.array([
    0.0,
    np.pi / 2,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0
])

np.savez(
    "lqr_controller_data.npz",
    Kd=Kd,
    tau_eq=tau_eq,
    q_eq=q_eq
)

print("LQR controller data saved.")