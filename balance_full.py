import numpy as np
import pinocchio as pin
from scipy.linalg import solve_continuous_are

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray, String


class PendulumFullController(Node):
    def __init__(self):
        super().__init__("pendulum_full_controller")

        # --- 1. Physical & Robot Parameters ---
        self.L = 0.4  # Pendulum length to CoM (m)
        self.g = 9.81
        self.swing_axis = 0  # 0 = World X, 1 = World Y
        self.arm_joint_names = [f"lbr_A{i}" for i in range(1, 8)]
        self.pendulum_joint_name = "pendulum_joint"

        # Elbow UP (+90 deg on A4), flange pointing STRAIGHT UP!
        self.q_ready = np.array(
            [0.0, np.deg2rad(-35), 0.0, np.deg2rad(85), 0.0, np.deg2rad(-50), 0.0]
        )

        self.K = self.compute_lqr_gains()
        self.get_logger().info(f"LQR Gains: {np.round(self.K, 3)}")

        # --- 2. Pinocchio Models (Full for Pendulum Kinematics, Reduced for Arm Dynamics) ---
        self.full_model = None
        self.full_data = None
        self.model = None
        self.data = None
        self.ee_frame_id = None
        self.pend_frame_id = None
        self.x_target = None
        self.R_target = None

        self.q = np.zeros(7)
        self.dq = np.zeros(7)
        self.theta_raw = 0.0
        self.dtheta = 0.0
        self.state_received = False
        self.tick = 0

        qos_urdf = rclpy.qos.QoSProfile(
            depth=1, durability=rclpy.qos.DurabilityPolicy.TRANSIENT_LOCAL
        )
        self.create_subscription(String, "/robot_description", self.urdf_cb, qos_urdf)
        self.create_subscription(JointState, "/joint_states", self.joint_state_cb, 10)
        self.torque_pub = self.create_publisher(
            Float64MultiArray, "/iiwa_torque_controller/commands", 10
        )
        self.create_timer(0.002, self.control_loop)

    def compute_lqr_gains(self):
        A = np.array(
            [
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, self.g / self.L, 0.0],
            ]
        )
        B = np.array([[0.0], [1.0], [0.0], [-1.0 / self.L]])
        Q = np.diag([20.0, 8.0, 120.0, 20.0])
        R = np.array([[0.1]])
        P = solve_continuous_are(A, B, Q, R)
        return (np.linalg.inv(R) @ B.T @ P).flatten()

    def urdf_cb(self, msg: String):
        if self.model is not None:
            return
        self.full_model = pin.buildModelFromXML(msg.data)
        self.full_data = self.full_model.createData()

        # Last frame in full model is the pendulum link/tip
        self.pend_frame_id = len(self.full_model.frames) - 1
        self.get_logger().info(
            f"Pendulum tip frame: {self.full_model.frames[self.pend_frame_id].name}"
        )

        joints_to_lock = [
            self.full_model.getJointId(name)
            for name in self.full_model.names
            if name not in ["universe"] + self.arm_joint_names
        ]
        self.model = pin.buildReducedModel(
            self.full_model, joints_to_lock, np.zeros(self.full_model.nq)
        )
        self.data = self.model.createData()

        for frame_name in ["lbr_link_ee", "lbr_link_7", "link_7"]:
            if self.model.existFrame(frame_name):
                self.ee_frame_id = self.model.getFrameId(frame_name)
                break

        # Set target directly in front of robot base at comfortable height (x=0.45, y=0.0, z=0.65)
        self.x_target = np.array([0.45, 0.0, 0.65])
        # Identity rotation = flange Z pointing straight UP (+Z)
        self.R_target = np.eye(3)
        self.get_logger().info(f"Target EE Position: {self.x_target}")

    def joint_state_cb(self, msg: JointState):
        name_to_idx = {name: i for i, name in enumerate(msg.name)}
        try:
            for i, jname in enumerate(self.arm_joint_names):
                idx = name_to_idx[jname]
                self.q[i] = msg.position[idx]
                self.dq[i] = msg.velocity[idx] if len(msg.velocity) > idx else 0.0

            p_idx = name_to_idx[self.pendulum_joint_name]
            self.theta_raw = msg.position[p_idx]
            self.dtheta = msg.velocity[p_idx] if len(msg.velocity) > p_idx else 0.0
            self.state_received = True
        except KeyError:
            pass

    def control_loop(self):
        if self.model is None or not self.state_received:
            return

        # 1. Arm Kinematics & Jacobian
        pin.forwardKinematics(self.model, self.data, self.q, self.dq, np.zeros(7))
        pin.computeJointJacobians(self.model, self.data, self.q)
        pin.updateFramePlacements(self.model, self.data)

        ee_pose = self.data.oMf[self.ee_frame_id]
        x_ee = ee_pose.translation.copy()
        R_ee = ee_pose.rotation.copy()

        J = pin.getFrameJacobian(
            self.model,
            self.data,
            self.ee_frame_id,
            pin.ReferenceFrame.LOCAL_WORLD_ALIGNED,
        )
        v_ee = J @ self.dq

        # 2. Exact World Pendulum Vector using Full Pinocchio Model
        q_full = np.zeros(self.full_model.nq)
        for i, jname in enumerate(self.arm_joint_names):
            jid = self.full_model.getJointId(jname)
            q_full[self.full_model.joints[jid].idx_q] = self.q[i]
        p_jid = self.full_model.getJointId(self.pendulum_joint_name)
        q_full[self.full_model.joints[p_jid].idx_q] = self.theta_raw

        pin.forwardKinematics(self.full_model, self.full_data, q_full)
        pin.updateFramePlacements(self.full_model, self.full_data)

        # Vector from pivot (EE) to pendulum CoM/tip in world coordinates
        p_pivot = self.full_data.oMi[p_jid].translation
        p_bob = self.full_data.oMf[self.pend_frame_id].translation
        # Z-axis of pendulum_link in world coordinates (points along the rod)
        R_pend = self.full_data.oMi[p_jid].rotation
        rx, ry, rz = R_pend[:, 2]

        # Angle from world +Z (0 = straight UP, +-pi = straight DOWN)
        r_swing = rx if self.swing_axis == 0 else ry
        theta = float(np.arctan2(r_swing, rz))
        dtheta = float(self.dtheta)

        # 3. Stiff PD hold for all 6 Cartesian DOFs
        rot_err = pin.log3(self.R_target @ R_ee.T)
        acc_pos = 180.0 * (self.x_target - x_ee) - 28.0 * v_ee[:3]
        acc_rot = 180.0 * rot_err - 25.0 * v_ee[3:]

        # 4. Swing-Axis Control: Energy Swing-Up -> LQR Balance
        x_err = x_ee[self.swing_axis] - self.x_target[self.swing_axis]
        vx = v_ee[self.swing_axis]

        if abs(theta) < 0.35:
            mode = "LQR"
            s = np.array([x_err, vx, theta, dtheta])
            acc_pos[self.swing_axis] = -np.dot(self.K, s)
        else:
            mode = "SWING-UP"
            E = 0.5 * (self.L * dtheta) ** 2 + self.g * self.L * (np.cos(theta) - 1.0)
            k_swing = 1.2
            u_swing = k_swing * E * np.sign(dtheta * np.cos(theta))
            acc_pos[self.swing_axis] = (
                np.clip(u_swing, -5.0, 5.0) - 20.0 * x_err - 8.0 * vx
            )

        x_ddot_des = np.concatenate([acc_pos, acc_rot])

        # 5. Operational Space Inverse Dynamics
        J_pinv = J.T @ np.linalg.inv(J @ J.T + 1e-4 * np.eye(6))
        N_null = np.eye(7) - J_pinv @ J
        q_ddot_null = 25.0 * (self.q_ready - self.q) - 6.0 * self.dq
        q_ddot_des = J_pinv @ x_ddot_des + N_null @ q_ddot_null

        tau = pin.rnea(self.model, self.data, self.q, self.dq, q_ddot_des)
        tau = np.clip(tau, -150.0, 150.0)

        msg = Float64MultiArray()
        msg.data = tau.tolist()
        self.torque_pub.publish(msg)

        self.tick += 1
        if self.tick % 250 == 0:
            self.get_logger().info(
                f"[{mode}] theta={theta:.2f} rad | x_err={x_err:.3f} m | rod_z={rz:.3f}"
            )


def main(args=None):
    rclpy.init(args=args)
    node = PendulumFullController()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
