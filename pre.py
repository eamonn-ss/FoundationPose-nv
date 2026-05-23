# import rclpy
# from rclpy.node import Node
# from geometry_msgs.msg import PoseStamped
# import numpy as np
# from tf_transformations import quaternion_from_matrix
# from moveit_msgs.srv import MoveGroup
# from moveit2_interface import MoveGroupInterface  # 假设你封装了MoveIt控制

# class GraspController(Node):
#     def __init__(self):
#         super().__init__('foundationpose_grasp_node')

#         # 初始化 MoveIt2 控制接口（可换成你的控制方式）
#         self.arm = MoveGroupInterface(node=self, group_name='manipulator')

#         # 定义相机坐标系下的位姿（FoundationPose输出）
#         self.T_obj_cam = self.get_T_object_camera()

#         # 相机坐标系到 base_link 的变换矩阵（需你手动标定）
#         self.T_cam_base = self.get_T_camera_base()

#         # 抓取点在物体坐标系下的坐标（例如顶面中心，单位米）
#         self.P_grasp_object = np.array([0.0, 0.0, 0.03, 1.0])  # 齐次坐标

#         self.execute_grasp()

#     def get_T_object_camera(self):
#         # 示例矩阵（你应从模型输出中替换）
#         R = np.array([[1.0, 0.0, 0.0],
#                       [0.0, 1.0, 0.0],
#                       [0.0, 0.0, 1.0]])
#         t = np.array([0.1, -0.05, 0.2])
#         T = np.eye(4)
#         T[:3, :3] = R
#         T[:3, 3] = t
#         return T

#     def get_T_camera_base(self):
#         # 相机坐标到机器人 base_link 的外参标定结果
#         R = np.eye(3)  # 若没有旋转，直接单位阵
#         t = np.array([0.0, 0.0, 0.5])  # 假设相机在 base_link 前方 0.5m
#         T = np.eye(4)
#         T[:3, :3] = R
#         T[:3, 3] = t
#         return T

#     def execute_grasp(self):
#         # Step 1: 把抓取点从物体坐标系 → 相机坐标系
#         P_cam = self.T_obj_cam @ self.P_grasp_object

#         # Step 2: 相机坐标系 → base_link 坐标系
#         P_base = self.T_cam_base @ P_cam

#         # Step 3: 获取抓取方向（使用物体姿态作为抓取姿态）
#         T_obj_base = self.T_cam_base @ self.T_obj_cam
#         R_obj_base = T_obj_base[:3, :3]
#         q = quaternion_from_matrix(T_obj_base)

#         # Step 4: 构造 PoseStamped 抓取目标
#         pose = PoseStamped()
#         pose.header.frame_id = 'base_link'
#         pose.pose.position.x = P_base[0]
#         pose.pose.position.y = P_base[1]
#         pose.pose.position.z = P_base[2]
#         pose.pose.orientation.x = q[0]
#         pose.pose.orientation.y = q[1]
#         pose.pose.orientation.z = q[2]
#         pose.pose.orientation.w = q[3]

#         # Step 5: 控制机器人到达目标
#         self.get_logger().info(f'Moving to grasp pose: {pose.pose}')
#         self.arm.set_pose_target(pose)
#         result = self.arm.go(wait=True)
#         if result:
#             self.get_logger().info("✅ Grasp pose reached.")
#         else:
#             self.get_logger().error("❌ Failed to reach grasp pose.")

# def main(args=None):
#     rclpy.init(args=args)
#     node = GraspController()
#     rclpy.spin(node)
#     node.destroy_node()
#     rclpy.shutdown()
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
import numpy as np
from tf_transformations import quaternion_from_matrix
from rclpy.publisher import Publisher


class GraspNode(Node):
    def __init__(self):
        super().__init__('foundationpose_grasp_node')

        # 创建抓取目标发布器（发布到你设置的抓取目标话题）
        self.pose_pub: Publisher = self.create_publisher(PoseStamped, '/target_pose', 10)

        # 模拟加载 FoundationPose 输出的位姿矩阵（T_object^camera）
        self.T_obj_cam = self.get_T_object_camera()

        # 模拟标定得到的 T_camera^base_link（相机到机器人坐标系变换）
        self.T_cam_base = self.get_T_camera_base()

        # 设置抓取点在物体坐标系中的位置（例如物体顶部偏移 3cm）
        self.P_grasp_object = np.array([0.0, 0.0, 0.03, 1.0])  # 齐次坐标

        # 执行一次抓取目标发布
        self.publish_grasp_pose()

    def get_T_object_camera(self):
        # 你需要在这里替换为真实的 FoundationPose 输出
        R = np.eye(3)
        t = np.array([0.1, -0.05, 0.25])
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = t
        return T

    def get_T_camera_base(self):
        # 相机与机器人 base_link 之间的静态外参变换
        R = np.eye(3)
        t = np.array([0.0, 0.0, 0.5])  # 相机在 base_link 前方 0.5 米
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = t
        return T

    def publish_grasp_pose(self):
        # Step 1: 抓取点从物体坐标系转换到相机坐标系
        P_cam = self.T_obj_cam @ self.P_grasp_object

        # Step 2: 相机坐标系转换到 base_link 坐标系
        P_base = self.T_cam_base @ P_cam

        # Step 3: 获取物体在 base_link 下的旋转
        T_obj_base = self.T_cam_base @ self.T_obj_cam
        q = quaternion_from_matrix(T_obj_base)

        # Step 4: 构造 PoseStamped 消息
        pose = PoseStamped()
        pose.header.frame_id = 'base_link'
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.pose.position.x = P_base[0]
        pose.pose.position.y = P_base[1]
        pose.pose.position.z = P_base[2]
        pose.pose.orientation.x = q[0]
        pose.pose.orientation.y = q[1]
        pose.pose.orientation.z = q[2]
        pose.pose.orientation.w = q[3]

        # Step 5: 发布抓取目标
        self.pose_pub.publish(pose)
        self.get_logger().info(f'✅ 发布抓取目标位姿: {pose.pose}')


def main(args=None):
    rclpy.init(args=args)
    node = GraspNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()
