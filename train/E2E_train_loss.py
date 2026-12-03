import glob
import os
import random
import re

import numpy as np
import PIL.Image
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision.models as models
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
from sklearn.model_selection import train_test_split


# -------------------------------
# Normalization Parameters
# -------------------------------
STEERING_MAX_ABS = 7.0
SPEED_MAX = 255.0


# -------------------------------
# Config 
# -------------------------------
TARGET_DIRS = [
    '/home/hyo/E2E_DATA', #dataset 경로(수정)
]

BATCH_SIZE = 32
NUM_WORKERS = 4
NUM_EPOCHS = 30 #epoch 수 조절 가능
LR = 1e-4
WARMUP_EPOCHS = 3


# -------------------------------
# Speed Loss 설정 (속도 단위: 0 ~ 255, 조향 단위: 0 ~ 7)
# -------------------------------
# 데이터의 속도(모두 200)는 정답으로 쓰지 않고, 정답 조향으로 목표 속도를 만든다.
#   조향 크기 <= STRAIGHT_STEER : 직선 -> STRAIGHT_SPEED
#   조향 크기 >= CURVE_STEER    : 곡선 -> CURVE_SPEED
STRAIGHT_SPEED = 255.0
CURVE_SPEED = 200.0
STRAIGHT_STEER = 1.0
CURVE_STEER = 4.0
SLOW_PENALTY_GAIN = 2.0   # 직선에서 목표보다 느릴 때 벌점 배율: 최대 3배
FAST_PENALTY_GAIN = 3.0   # 곡선에서 목표보다 빠를 때 벌점 배율: 최대 4배
SPEED_LOSS_WEIGHT = 1.0   # 조향 Loss 대비 속도 Loss의 비중


SAVE_DIR = '/home/hyo/E2E-Autonomous-Driving-Course' #모델 저장 경로(수정)
BEST_MODEL_PATH = os.path.join(SAVE_DIR, 'e2e_speed_best.pt')
LAST_MODEL_PATH = os.path.join(SAVE_DIR, 'e2e_speed_last.pt')

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)


# -------------------------------
# Utility
# -------------------------------
def parse_action_from_filename(path):
    basename = os.path.basename(path)

    steering_match = re.search(r'_s(-?\d+\.\d+)', basename)
    left_speed_match = re.search(r'_l(-?\d+)', basename)

    if steering_match is None or left_speed_match is None:
        raise ValueError(f'Cannot parse action from filename: {basename}')

    steering = float(steering_match.group(1))
    left_speed = int(left_speed_match.group(1))

    steering_norm = np.clip(steering / STEERING_MAX_ABS, -1.0, 1.0)
    speed_norm = np.clip(left_speed / SPEED_MAX, 0.0, 1.0)

    return torch.tensor([steering_norm, speed_norm], dtype=torch.float32)


def target_speed_from_steering(gt_steer_norm):
    """정답 조향(정규화)으로 목표 속도(정규화, 0~1)를 만든다."""
    steer_abs = gt_steer_norm.abs() * STEERING_MAX_ABS
    ratio = ((steer_abs - STRAIGHT_STEER) / (CURVE_STEER - STRAIGHT_STEER)).clamp(0.0, 1.0)
    ratio = ratio * ratio * (3.0 - 2.0 * ratio)      # 0: 직선, 1: 곡선 (부드럽게 변화)
    target_speed = STRAIGHT_SPEED - (STRAIGHT_SPEED - CURVE_SPEED) * ratio
    return target_speed / SPEED_MAX, ratio


def action_loss(pred_action, actions):
    """조향 MSE + 직선은 빠르게, 곡선은 천천히 가도록 만든 속도 Loss."""
    pred_steer = pred_action[:, 0]
    pred_speed = pred_action[:, 1]
    gt_steer = actions[:, 0]
    gt_speed = actions[:, 1]

    # 조향: 데이터의 정답을 그대로 따라 하도록 MSE
    loss_steer = F.mse_loss(pred_steer, gt_steer)

    # 속도: 데이터의 속도 대신, 정답 조향으로 만든 목표 속도와 비교
    target_speed, curve_ratio = target_speed_from_steering(gt_steer)
    # 데이터에서 차가 멈춰 있던 프레임(속도 0)은 그대로 정지를 정답으로 둔다
    target_speed = torch.where(gt_speed > 0, target_speed, gt_speed)

    # 목표보다 느릴 때: 직선일수록 벌점을 크게
    slow_error = F.relu(target_speed - pred_speed)
    slow_weight = 1.0 + SLOW_PENALTY_GAIN * (1.0 - curve_ratio)

    # 목표보다 빠를 때: 곡선일수록 벌점을 크게
    fast_error = F.relu(pred_speed - target_speed)
    fast_weight = 1.0 + FAST_PENALTY_GAIN * curve_ratio

    loss_speed = (slow_weight * slow_error.pow(2) + fast_weight * fast_error.pow(2)).mean()

    return loss_steer + SPEED_LOSS_WEIGHT * loss_speed


# -------------------------------
# Dataset
# -------------------------------
class PureE2EDataset(torch.utils.data.Dataset):
    
    def __init__(self, file_list, is_train=True, random_hflips=False):
        self.file_list = sorted(file_list)
        self.is_train = is_train
        self.random_hflips = random_hflips

        self.color_jitter = transforms.ColorJitter(0.1, 0.1, 0.1, 0.0)

        self.base_transforms = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                [0.485, 0.456, 0.406],
                [0.229, 0.224, 0.225]
            )
        ])

    def __len__(self):
        return len(self.file_list)

    def _sample_valid_index(self):
        return np.random.randint(0, len(self))

    def __getitem__(self, idx):
        path = self.file_list[idx]

        try:
            img = PIL.Image.open(path).convert('RGB')
            action = parse_action_from_filename(path)
        except Exception:
            return self.__getitem__(self._sample_valid_index())

        if self.random_hflips and np.random.rand() > 0.5:
            img = TF.hflip(img)
            action[0] = -action[0]

        if self.is_train:
            img = self.color_jitter(img)

        img_tensor = self.base_transforms(img)

        return img_tensor, action


# -------------------------------
# Model: E2E 
# -------------------------------
class PureE2EModel(nn.Module):
    
    def __init__(self, action_dim=2):
        super().__init__()

        resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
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
# Data Preparation
# -------------------------------
def collect_image_files(target_dirs):
    all_files = []

    for d in target_dirs:
        files = sorted(glob.glob(os.path.join(d, '**', '*.png'), recursive=True))
        print(f"'{os.path.basename(d)}': {len(files)}장 발견")
        all_files.extend(files)

    all_files = sorted(all_files)
    print(f'전체 이미지: {len(all_files)}장 (모두 사용)')

    if len(all_files) == 0:
        raise ValueError('데이터가 없습니다. TARGET_DIRS를 확인하세요.')

    return all_files


# -------------------------------
# Train / Validation
# -------------------------------
def train_one_epoch(model, train_loader, optimizer, device):
    model.train()

    sums = {'total': 0.0, 'action': 0.0}

    for imgs, actions in train_loader:
        imgs = imgs.to(device)
        actions = actions.to(device)

        optimizer.zero_grad()

        pred_action = model(imgs)
        loss = action_loss(pred_action, actions)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        sums['total'] += loss.item()
        sums['action'] += loss.item()

    n = len(train_loader)
    return {k: v / n for k, v in sums.items()}


@torch.no_grad()
def validate(model, test_loader, device):
    model.eval()

    sums = {'total': 0.0, 'action': 0.0, 'steer_mae': 0.0, 'speed_mae': 0.0}

    for imgs, actions in test_loader:
        imgs = imgs.to(device)
        actions = actions.to(device)

        pred_action = model(imgs)
        loss = action_loss(pred_action, actions)

        steer_mae = (pred_action[:, 0] - actions[:, 0]).abs().mean().item()
        speed_mae = (pred_action[:, 1] - actions[:, 1]).abs().mean().item()

        sums['total'] += loss.item()
        sums['action'] += loss.item()
        sums['steer_mae'] += steer_mae
        sums['speed_mae'] += speed_mae

    n = len(test_loader)
    return {k: v / n for k, v in sums.items()}


# -------------------------------
# Main
# -------------------------------
def main():
    os.makedirs(SAVE_DIR, exist_ok=True)

    all_files = collect_image_files(TARGET_DIRS)

    train_files, test_files = train_test_split(all_files, test_size=0.1, shuffle=False)

    train_dataset = PureE2EDataset(
        train_files,
        is_train=True,
        random_hflips=True
    )
    test_dataset = PureE2EDataset(
        test_files,
        is_train=False,
        random_hflips=False
    )

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        drop_last=True
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        drop_last=False
    )

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    model = PureE2EModel(action_dim=2).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Trainable parameters: {n_params:,}')

    optimizer = optim.Adam(model.parameters(), lr=LR)

    def lr_lambda(epoch):
        if epoch < WARMUP_EPOCHS:
            return (epoch + 1) / WARMUP_EPOCHS
        progress = (epoch - WARMUP_EPOCHS) / max(1, NUM_EPOCHS - WARMUP_EPOCHS)
        return 0.5 * (1 + np.cos(np.pi * progress))

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_score = float('inf')

    print(f'LOSS=Steer MSE + Adaptive Speed (straight={STRAIGHT_SPEED}, curve={CURVE_SPEED}), LR={LR}, BATCH_SIZE={BATCH_SIZE}')
    print(f'Epochs={NUM_EPOCHS}, Warmup={WARMUP_EPOCHS}')
    print(f'   Train: {len(train_files)}장, Test: {len(test_files)}장')

    for epoch in range(NUM_EPOCHS):
        train_log = train_one_epoch(model, train_loader, optimizer, device)
        test_log = validate(model, test_loader, device)
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']

        val_score = test_log['action']
        saved_mark = ''
        if val_score < best_score:
            best_score = val_score
            torch.save({
                'model_state_dict': model.state_dict(),
                'epoch': epoch,
                'val_score': val_score,
                'val_action_loss': test_log['action'],
                'val_steer_mae': test_log['steer_mae'],
                'val_speed_mae': test_log['speed_mae'],
                'config': {
                    'action_dim': 2,
                    'steering_max_abs': STEERING_MAX_ABS,
                    'speed_max': SPEED_MAX,
                    'model_type': 'pure_e2e',
                    'loss_type': 'adaptive_speed',
                    'backbone': 'resnet18',
                }
            }, BEST_MODEL_PATH)
            saved_mark = '💾'

        print(
            f"[Epoch {epoch + 1:03d}] lr={current_lr:.1e} | "
            f"Train A={train_log['action']:.4f} | "
            f"Val A={test_log['action']:.4f} "
            f"steer_MAE={test_log['steer_mae']:.4f} "
            f"speed_MAE={test_log['speed_mae']:.4f}"
            f"{saved_mark}"
        )

    torch.save(model.state_dict(), LAST_MODEL_PATH)
    print(f'\n 학습 완료. Best val score: {best_score:.4f}')
    print(f'   Best model: {BEST_MODEL_PATH}')
    print(f'   Last model: {LAST_MODEL_PATH}')


if __name__ == '__main__':
    main()