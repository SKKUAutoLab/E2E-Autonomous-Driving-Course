import rclpy
from rclpy.node import Node

from rclpy.qos import QoSProfile
from rclpy.qos import QoSHistoryPolicy
from rclpy.qos import QoSDurabilityPolicy
from rclpy.qos import QoSReliabilityPolicy

from interfaces_pkg.msg import PathPlanningResult, MotionCommand
from .lib import decision_making_func_lib as DMFL


# ---------------------------------------------------------
# Topic / Control Config
# ---------------------------------------------------------
SUB_PATH_TOPIC_NAME = "path_planning_result"
PUB_TOPIC_NAME = "topic_control_signal"

# 모션 플랜 발행 주기 [sec]
TIMER = 0.1

STEERING_MIN = -7
STEERING_MAX = 7

DEFAULT_SPEED = 200


def convert_steeringangle2command(max_target_angle, target_angle):
    """
    target_angle을 차량 steering command 범위로 변환.
    출력 범위는 -7 ~ +7.
    """
    f = lambda x: 7 / (max_target_angle ** 3) * (x ** 3)

    ret_direction = round(f(target_angle))

    ret_direction = STEERING_MAX if ret_direction >= STEERING_MAX else ret_direction
    ret_direction = STEERING_MIN if ret_direction <= STEERING_MIN else ret_direction

    return ret_direction


class MotionPlanningNode(Node):
    def __init__(self):
        super().__init__('motion_planner_node')

        # ---------------------------------------------------------
        # Topic parameters
        # ---------------------------------------------------------
        # 기존 코드와 호환되도록 sub_lane_topic 이름 유지
        self.sub_path_topic = self.declare_parameter(
            'sub_lane_topic',
            SUB_PATH_TOPIC_NAME
        ).value

        self.pub_topic = self.declare_parameter(
            'pub_topic',
            PUB_TOPIC_NAME
        ).value

        self.timer_period = self.declare_parameter(
            'timer',
            TIMER
        ).value

        # ---------------------------------------------------------
        # QoS
        # ---------------------------------------------------------
        self.qos_profile = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            history=QoSHistoryPolicy.KEEP_LAST,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth=1
        )

        # ---------------------------------------------------------
        # Internal states
        # ---------------------------------------------------------
        self.path_data = None

        self.steering_command = 0
        self.left_speed_command = 0
        self.right_speed_command = 0

        # ---------------------------------------------------------
        # Subscriber
        # ---------------------------------------------------------
        self.path_sub = self.create_subscription(
            PathPlanningResult,
            self.sub_path_topic,
            self.path_callback,
            self.qos_profile
        )

        # ---------------------------------------------------------
        # Publisher
        # ---------------------------------------------------------
        self.publisher = self.create_publisher(
            MotionCommand,
            self.pub_topic,
            self.qos_profile
        )

        # ---------------------------------------------------------
        # Timer
        # ---------------------------------------------------------
        self.timer = self.create_timer(
            self.timer_period,
            self.timer_callback
        )

    # ---------------------------------------------------------
    # Callback
    # ---------------------------------------------------------
    def path_callback(self, msg: PathPlanningResult):
        self.path_data = list(zip(msg.x_points, msg.y_points))

    # ---------------------------------------------------------
    # Lane following
    # ---------------------------------------------------------
    def compute_lane_following_command(self):
        """
        차선 추종 steering/speed 계산.
        path_data가 없으면 정지.
        """
        if self.path_data is None or len(self.path_data) == 0:
            self.steering_command = 0
            self.left_speed_command = 0
            self.right_speed_command = 0
            return

        if len(self.path_data) >= 10:
            target_point = self.path_data[-10]
            start_point = self.path_data[-1]
        else:
            target_point = self.path_data[0]
            start_point = self.path_data[-1]

        target_slope = DMFL.calculate_slope_between_points(
            target_point,
            start_point
        )

        self.steering_command = convert_steeringangle2command(
            90,
            target_slope
        )
        self.left_speed_command = DEFAULT_SPEED
        self.right_speed_command = DEFAULT_SPEED

    # ---------------------------------------------------------
    # Main timer
    # ---------------------------------------------------------
    def timer_callback(self):
        # 1. 차선 추종 command 계산
        self.compute_lane_following_command()

        # 2. publish
        motion_command_msg = MotionCommand()
        motion_command_msg.steering = int(self.steering_command)
        motion_command_msg.left_speed = int(self.left_speed_command)
        motion_command_msg.right_speed = int(self.right_speed_command)

        self.publisher.publish(motion_command_msg)

        # 3. 로그
        self.get_logger().info(
            f"steer={self.steering_command}, "
            f"speed={self.left_speed_command}/{self.right_speed_command}",
            throttle_duration_sec=1.0
        )


def main(args=None):
    rclpy.init(args=args)

    node = MotionPlanningNode()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        print("\n\nshutdown\n\n")

    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()