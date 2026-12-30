"""
snake_game/network.py

ニューラルネットの形と、PPOモデルの組み立て。
"""

import torch
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn

from snake_game.gym_env import SnakeEnv

N_ENVS = 16


class BoardCNN(BaseFeaturesExtractor):
    """盤面を画像のように見て、隣り合うマスの関係を取り出す"""

    def __init__(self, observation_space: spaces.Box, features_dim: int = 256):
        super().__init__(observation_space, features_dim)
        channels, height, width = observation_space.shape
        self.net = nn.Sequential(
            nn.Conv2d(channels, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * height * width, features_dim),
            nn.ReLU(),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.net(observations)


POLICY_KWARGS = {
    # 盤面を192個の数字の列として見る
    "mlp": dict(net_arch=[256, 256]),
    # 方策と価値で部品を共有しない。共有すると、価値の学習で方策まで変わってしまう
    "cnn": dict(
        net_arch=[],
        features_extractor_class=BoardCNN,
        share_features_extractor=False,
    ),
}


def pick_device(arch: str) -> str:
    # 小さなMLPはGPUに送る手間のほうが大きいので、CPUのほうが速い
    return "cuda" if arch == "cnn" and torch.cuda.is_available() else "cpu"


def make_env():
    return make_vec_env(
        SnakeEnv, n_envs=N_ENVS, monitor_kwargs={"info_keywords": ("length",)}
    )


def make_model(arch: str, env, **overrides) -> PPO:
    params = dict(
        learning_rate=0.0003,  # 学習率
        ent_coef=0.02,  # 探索を促す
        gamma=0.995,  # 割引率
        clip_range=0.2,  # 学習が後半停滞しないよう、ある程度大きく
        n_steps=512,  # 更新前に集めるステップ数
        batch_size=256,  # ミニバッチサイズ
        n_epochs=4,  # データを繰り返す回数
        verbose=1,  # 進捗表示
    )
    params.update(overrides)
    return PPO(
        "MlpPolicy",
        env,
        device=pick_device(arch),
        policy_kwargs=POLICY_KWARGS[arch],
        **params,
    )
