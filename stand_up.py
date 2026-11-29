import numpy as np
import pinocchio as pin
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray, String


class StandUpNode(Node):
    def __init__(self):
        super().__init__("stand_up_node")

        # Desired standing posture (radians) - elbow bent, wrist up
        self.q_target = np.array(
            [0.0, 0.0, 0.0, np.deg2rad(-90), 0.0, 0.0, 0.0]
        )
        self.arm_joint_names = [f"lbr_A{i}" for i in range(1, 8)]

        # Joint PD gains (tuned for KUKA iiwa 14)
        self.kp = np.array([150.0, 200.0, 150.0, 150.0, 80.0, 80.0, 40.0])
        self.kd = np.array([20.0, 25.0, 20.0, 20.0, 10.0, 10.0, 5.0])

        self.model = None
        self.data = None
        self.q = np.zeros(7)
        self.dq = np.zeros(7)
        self.state_received = False

        qos_urdf = rclpy.qos.QoSProfile(
            depth=1, durability=rclpy.qos.DurabilityPolicy.TRANSIENT_LOCAL
        )
        self.create_subscription(String, "/robot_description", self.urdf_cb, qos_urdf)
        self.create_subscription(JointState, "/joint_states", self.joint_state_cb, 10)
        self.torque_pub = self.create_publisher(
            Float64MultiArray, "/iiwa_torque_controller/commands", 10
        )

        # 500 Hz control loop
        self.create_timer(0.002, self.control_loop)

    def urdf_cb(self, msg: String):
        if self.model is not None:
            return
        full_model = pin.buildModelFromXML(msg.data)
        joints_to_lock = [
            full_model.getJointId(name)
            for name in full_model.names
            if name not in ["universe"] + self.arm_joint_names
        ]
        self.model = pin.buildReducedModel(
            full_model, joints_to_lock, np.zeros(full_model.nq)
        )
        self.data = self.model.createData()
        self.get_logger().info("Pinocchio model loaded. Standing up...")

    def joint_state_cb(self, msg: JointState):
        name_to_idx = {name: i for i, name in enumerate(msg.name)}
        try:
            for i, jname in enumerate(self.arm_joint_names):
                idx = name_to_idx[jname]
                self.q[i] = msg.position[idx]
                self.dq[i] = msg.velocity[idx] if len(msg.velocity) > idx else 0.0
            if not self.state_received:
                self.get_logger().info(
                    "Joint states received! Engaging torque control."
                )
            self.state_received = True
        except KeyError as e:
            self.get_logger().warn(
                f"Missing joint in /joint_states: {e}", throttle_duration_sec=2.0
            )

    def control_loop(self):
        if self.model is None or not self.state_received:
            return

        # Compute exact gravity compensation vector g(q)
        g = pin.computeGeneralizedGravity(self.model, self.data, self.q)

        # Joint-space PD + Gravity Compensation
        tau = self.kp * (self.q_target - self.q) - self.kd * self.dq + g
        tau = np.clip(tau, -150.0, 150.0)

        msg = Float64MultiArray()
        msg.data = tau.tolist()
        self.torque_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = StandUpNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
