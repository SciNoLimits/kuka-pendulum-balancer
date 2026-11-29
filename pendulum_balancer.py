import numpy as np
import pinocchio as pin
from scipy.linalg import solve_continuous_are

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray, String


class PendulumBalancerNode(Node):
    def __init__(self):
        super().__init__("pendulum_balancer")

        # --- 1. Physical & Control Parameters (Adjust to match your URDF) ---
        self.L = 0.5            # Pendulum length to Center of Mass (meters)
        self.g = 9.81           # Gravity (m/s^2)
        self.swing_axis = 0     # Cartesian axis along which pendulum swings: 0=X, 1=Y
        self.ee_frame_name = "lbr_link_ee"
        self.pendulum_joint_name = "pendulum_joint"
        self.arm_joint_names = [f"lbr_joint_{i}" for i in range(1, 8)]

        # Compute LQR Gain K = [k_x, k_xdot, k_theta, k_thetadot]
        self.K = self.compute_lqr_gains()
        self.get_logger().info(f"Computed LQR Gains: {np.round(self.K, 3)}")

        # --- 2. Pinocchio Model Setup ---
        self.model = None
        self.data = None
        self.ee_frame_id = None
        self.x_target = None
        self.R_target = None
        self.q_nominal = np.array([0.0, 0.4, 0.0, -1.2, 0.0, 1.0, 0.0])  # Elbow-up posture

        # Latest state buffers
        self.q = np.zeros(7)
        self.dq = np.zeros(7)
        self.theta = 0.0
        self.dtheta = 0.0
        self.state_received = False

        # --- 3. ROS 2 Interfaces ---
        # Grab URDF directly from robot_state_publisher topic
        qos_urdf = rclpy.qos.QoSProfile(
            depth=1, durability=rclpy.qos.DurabilityPolicy.TRANSIENT_LOCAL
        )
        self.create_subscription(String, "/robot_description", self.urdf_cb, qos_urdf)
        self.create_subscription(JointState, "/joint_states", self.joint_state_cb, 10)

        self.torque_pub = self.create_publisher(
            Float64MultiArray, "/iiwa_torque_controller/commands", 10
        )

        # Control loop at 500 Hz
        self.create_timer(0.002, self.control_loop)

    def compute_lqr_gains(self):
        """Solves Continuous Algebraic Riccati Equation for linearized cart-pole."""
        # State: [x, x_dot, theta, theta_dot], Input: u = x_ddot
        A = np.array([
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, self.g / self.L, 0.0],
        ])
        B = np.array([[0.0], [1.0], [0.0], [-1.0 / self.L]])

        # Tune Q (state penalty) and R (acceleration effort penalty)
        Q = np.diag([15.0, 5.0, 100.0, 15.0])
        R = np.array([[0.1]])

        P = solve_continuous_are(A, B, Q, R)
        K = np.linalg.inv(R) @ B.T @ P
        return K.flatten()

    def urdf_cb(self, msg: String):
        if self.model is not None:
            return
        full_model = pin.buildModelFromXML(msg.data)

        # Lock the passive pendulum joint so Pinocchio computes 7-DOF arm dynamics cleanly
        joints_to_lock = [
            full_model.getJointId(name)
            for name in full_model.names
            if name not in ["universe"] + self.arm_joint_names
        ]
        self.model = pin.buildReducedModel(full_model, joints_to_lock, np.zeros(full_model.nq))
        self.data = self.model.createData()
        self.ee_frame_id = self.model.getFrameId(self.ee_frame_name)
        self.get_logger().info("Pinocchio 7-DOF arm model initialized successfully.")

    def joint_state_cb(self, msg: JointState):
        name_to_idx = {name: i for i, name in enumerate(msg.name)}
        try:
            for i, jname in enumerate(self.arm_joint_names):
                idx = name_to_idx[jname]
                self.q[i] = msg.position[idx]
                self.dq[i] = msg.velocity[idx] if len(msg.velocity) > idx else 0.0

            p_idx = name_to_idx[self.pendulum_joint_name]
            self.theta = msg.position[p_idx]
            self.dtheta = msg.velocity[p_idx] if len(msg.velocity) > p_idx else 0.0
            self.state_received = True
        except KeyError:
            pass

    def control_loop(self):
        if self.model is None or not self.state_received:
            return

        # 1. Forward Kinematics & Jacobians
        pin.forwardKinematics(self.model, self.data, self.q, self.dq, np.zeros(7))
        pin.computeJointJacobians(self.model, self.data, self.q)
        pin.updateFramePlacements(self.model, self.data)

        ee_pose = self.data.oMf[self.ee_frame_id]
        x_ee = ee_pose.translation.copy()
        R_ee = ee_pose.rotation.copy()

        # Lock initial EE position & orientation as the workspace center
        if self.x_target is None:
            self.x_target = x_ee.copy()
            self.R_target = R_ee.copy()

        J = pin.getFrameJacobian(
            self.model, self.data, self.ee_frame_id, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
        )
        v_ee = J @ self.dq  # [vx, vy, vz, wx, wy, wz]

        # 2. Task-Space Desired Acceleration (6D)
        # Stiff Cartesian PD hold for all 6 DOFs
        kp_pos, kd_pos = 150.0, 25.0
        kp_rot, kd_rot = 150.0, 25.0

        rot_err = pin.log3(self.R_target @ R_ee.T)
        acc_pos = kp_pos * (self.x_target - x_ee) - kd_pos * v_ee[:3]
        acc_rot = kp_rot * rot_err - kd_rot * v_ee[3:]

        # Override the pendulum swing axis with LQR balancing acceleration
        s = np.array([
            x_ee[self.swing_axis] - self.x_target[self.swing_axis],
            v_ee[self.swing_axis],
            self.theta,
            self.dtheta,
        ])
        acc_pos[self.swing_axis] = -np.dot(self.K, s)
        x_ddot_des = np.concatenate([acc_pos, acc_rot])

        # 3. Damped Least-Squares Pseudoinverse + Nullspace Posture Control
        damping = 1e-4
        J_pinv = J.T @ np.linalg.inv(J @ J.T + damping * np.eye(6))
        N_null = np.eye(7) - J_pinv @ J

        q_ddot_null = 20.0 * (self.q_nominal - self.q) - 5.0 * self.dq
        q_ddot_des = J_pinv @ x_ddot_des + N_null @ q_ddot_null

        # 4. Inverse Dynamics (RNEA: M(q)*q_ddot + C(q,dq)*dq + g(q))
        tau = pin.rnea(self.model, self.data, self.q, self.dq, q_ddot_des)

        # Safety torque clamp (iiwa limits)
        tau = np.clip(tau, -150.0, 150.0)

        msg = Float64MultiArray()
        msg.data = tau.tolist()
        self.torque_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = PendulumBalancerNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
