import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from interfaces_pkg.msg import MotionCommand
from cv_bridge import CvBridge
from rclpy.qos import (
    QoSProfile,
    QoSHistoryPolicy,
    QoSDurabilityPolicy,
    QoSReliabilityPolicy,
)

import cv2
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms


# -------------------------------
# Config
# -------------------------------
PUB_TOPIC_NAME = "topic_control_signal"
SUB_TOPIC_NAME = "/camera/image_raw"
MODEL_PATH = "/home/hyo/E2E-Autonomous-Driving-Course/e2e_best.pt" #모델 경로(수정)

STEERING_MAX_ABS = 7.0
SPEED_MAX = 255.0


# -------------------------------
# Model: 학습 코드
# -------------------------------
class PureE2EModel(nn.Module):
    def __init__(self, action_dim=2):
        super().__init__()
        resnet = models.resnet18(weights=None)
        self.feature_dim = resnet.fc.in_features
        self.action_dim = action_dim

        self.encoder = nn.Sequential(*list(resnet.children())[:-1])

        self.action_head = nn.Sequential(
            nn.Linear(self.feature_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, action_dim),
        )

    def encode(self, x):
        return self.encoder(x).view(x.size(0), self.feature_dim)

    def forward(self, x):
        h = self.encode(x)
        return self.action_head(h)


# -------------------------------
# ROS2 Node
# -------------------------------
class PureE2ENode(Node):
    def __init__(self):
        super().__init__('resnet18_node')

        # GPU 있으면 사용
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.get_logger().info(f"Using device: {self.device}")

        self.bridge = CvBridge()

        # 카메라 subscription
        self.subscription = self.create_subscription(
            Image,
            SUB_TOPIC_NAME,
            self.image_callback,
            10,
        )

        # 제어 명령 publisher
        qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            history=QoSHistoryPolicy.KEEP_LAST,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth=10,
        )
        self.publisher = self.create_publisher(MotionCommand, PUB_TOPIC_NAME, qos)

        # 모델 로드
        self.model = PureE2EModel(action_dim=2).to(self.device)
        self._load_checkpoint(MODEL_PATH)
        self.model.eval()

        self.preprocess = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                [0.485, 0.456, 0.406],
                [0.229, 0.224, 0.225],
            ),
        ])

    def _load_checkpoint(self, path):
        
        checkpoint = torch.load(path, map_location=self.device)

        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
            epoch = checkpoint.get('epoch', None)
            val_score = checkpoint.get('val_score', None)
            steer_mae = checkpoint.get('val_steer_mae', None)

            msg = f"Checkpoint loaded from {path}"
            if epoch is not None:
                msg += f" (epoch={epoch + 1}"
                if val_score is not None:
                    msg += f", val_score={val_score:.4f}"
                if steer_mae is not None:
                    msg += f", steer_MAE={steer_mae:.4f}"
                msg += ")"
            self.get_logger().info(msg)
        else:
            self.model.load_state_dict(checkpoint)
            self.get_logger().info(f"Raw state_dict loaded from {path}")

    def image_callback(self, msg):
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            rgb_image = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)
            input_tensor = self.preprocess(rgb_image).unsqueeze(0).to(self.device)

            # Inference
            with torch.no_grad():
                output = self.model(input_tensor)
                steering_norm, speed_norm = output[0]

            # Denormalize
            steering = steering_norm.item() * STEERING_MAX_ABS
            speed = speed_norm.item() * SPEED_MAX

            cmd = MotionCommand()
            cmd.steering = round(steering)
            cmd.left_speed = round(speed)
            cmd.right_speed = round(speed)
            self.publisher.publish(cmd)

        except Exception as e:
            self.get_logger().error(f"Inference error: {e}")


def main(args=None):
    rclpy.init(args=args)
    node = PureE2ENode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()