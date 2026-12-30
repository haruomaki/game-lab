"""
snake_game/train.py

models/<名前>/model.zip を強化学習する。あれば続きから、なければゼロから始める。
"""

import argparse
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure

from snake_game.network import POLICY_KWARGS, BoardCNN, make_env, make_model, pick_device

TOTAL_TIMESTEPS = 30_000_000  # 学習ステップ数

if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="python -m snake_game.train")
    parser.add_argument("name", nargs="?", default="PPO_1", help="モデルの名前")
    parser.add_argument(
        "--arch",
        choices=list(POLICY_KWARGS),
        default="mlp",
        help="ゼロから始めるときのネットワークの形",
    )
    parser.add_argument("--steps", type=int, default=TOTAL_TIMESTEPS, help="学習ステップ数")
    args = parser.parse_args()

    folder = Path("models") / args.name
    model_path = folder / "model.zip"
    env = make_env()

    if model_path.exists():
        print(f'"{model_path}" が見つかりました。続きから学習します')
        model = PPO.load(model_path, env=env, device="cpu")
        if isinstance(model.policy.pi_features_extractor, BoardCNN) and pick_device("cnn") != "cpu":
            model = PPO.load(model_path, env=env, device=pick_device("cnn"))
    else:
        print(f'"{model_path}" が見つかりません。ゼロから学習します')
        model = make_model(args.arch, env)

    # 学習の記録をモデルと同じフォルダに残す
    folder.mkdir(parents=True, exist_ok=True)
    model.set_logger(configure(str(folder), ["stdout", "tensorboard"]))

    try:
        model.learn(args.steps, reset_num_timesteps=False)
    except KeyboardInterrupt:
        print("中断しました。ここまでの結果を保存します")

    model.save(model_path)
    print(f"保存しました: {model_path}")
