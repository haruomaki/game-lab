"""
snake_game/pretrain.py

demos/ のお手本プレイを真似させる事前学習（行動クローニング）。

1. お手本を「学習用」と「答え合わせ用」にプレイ単位で分け、MLPとCNNを比べる
2. 実際に遊ばせて長く伸びたほうを選ぶ
3. PPOにつなぐために、価値ネットだけ先に学習させて保存する

できたモデルは、そのまま python -m snake_game.train <名前> で続きを学習できる。
"""

import argparse
import filecmp
import shutil
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import snake_game.game as game
from snake_game.gym_env import SnakeEnv
from snake_game.network import POLICY_KWARGS, make_env, make_model
from snake_game.record import Demo, load_demo

BATCH_SIZE = 256
MAX_FOLDS = 5
TRIM_BEFORE_DEATH = 10  # 死ぬ直前の手は悪い手本なので、この数だけ捨てる


def load_dataset(folder: Path, min_length: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """プレイごとの (観測, 行動) を返す"""
    env = SnakeEnv()
    plays = []
    for path in sorted(folder.glob("*.json")):
        demo: Demo = load_demo(path)
        if demo.length < min_length:
            print(f"  使わない: {path.name}（長さ{min_length}未満）")
            continue
        n = len(demo.states)
        if demo.end == "dead":
            n -= TRIM_BEFORE_DEATH
        if n <= 0:
            continue
        obs = []
        for state in demo.states[:n]:
            env.state = state
            obs.append(env._get_obs())
        plays.append((np.stack(obs), np.array(demo.actions[:n])))
        print(f"  使う: {path.name}（{n}手）")
    return plays


def augment(obs: np.ndarray, act: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """盤面の回転と反転で8倍に増やす。行動の向きも一緒に変える"""
    assert game.GRID_WIDTH == game.GRID_HEIGHT, "回転させるには正方形の盤面が必要"
    flip = np.array([0, 1, 3, 2])  # 左右反転: 左⇔右
    rot = np.array([2, 3, 1, 0])  # 反時計回りに90度: 上→左, 下→右, 左→下, 右→上
    all_obs, all_act = [], []
    for o, a in ((obs, act), (obs[..., ::-1], flip[act])):
        for _ in range(4):
            all_obs.append(o)
            all_act.append(a)
            o, a = np.rot90(o, axes=(2, 3)), rot[a]
    return np.concatenate(all_obs), np.concatenate(all_act)


def policy_params(policy) -> list[torch.nn.Parameter]:
    """方策ネットの重みだけを取り出す（価値ネットは含めない）"""
    modules = [policy.pi_features_extractor, policy.mlp_extractor.policy_net, policy.action_net]
    return [p for m in modules for p in m.parameters()]


def fit(model, plays, epochs: int, valid=None) -> list[tuple[float, float]]:
    """人間の手を真似させる。validがあれば、エポックごとの (損失, 正解率) を返す"""
    policy, device = model.policy, model.device
    pairs = [augment(*p) for p in plays]
    obs = torch.as_tensor(np.concatenate([o for o, _ in pairs]), device=device)
    act = torch.as_tensor(np.concatenate([a for _, a in pairs]), device=device)
    if valid is not None:
        v_obs = torch.as_tensor(valid[0], device=device)
        v_act = torch.as_tensor(valid[1], device=device)

    params = policy_params(policy)
    optimizer = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-2)
    history = []
    for _ in range(epochs):
        for idx in torch.randperm(len(obs), device=device).split(BATCH_SIZE):
            logits = policy.get_distribution(obs[idx]).distribution.logits
            loss = F.cross_entropy(logits, act[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if valid is not None:
            with torch.no_grad():
                logits = policy.get_distribution(v_obs).distribution.logits
            accuracy = (logits.argmax(1) == v_act).float().mean().item()
            history.append((F.cross_entropy(logits, v_act).item(), accuracy))
    return history


def play_games(model, n_games: int = 200, patience: int = 200) -> np.ndarray:
    """実際に遊ばせて、終了時の長さを返す。patience手リンゴを食べなければ打ち切る"""
    envs = [SnakeEnv() for _ in range(n_games)]
    hungry = [0] * n_games
    alive = list(range(n_games))
    while alive:
        obs = np.stack([envs[i]._get_obs() for i in alive])
        actions, _ = model.predict(obs, deterministic=False)
        still = []
        for i, a in zip(alive, actions):
            _, reward, terminated, _, _ = envs[i].step(int(a))
            hungry[i] = 0 if reward > 0 else hungry[i] + 1
            if not terminated and hungry[i] < patience:
                still.append(i)
        alive = still
    return np.array([len(e.state.body) for e in envs])


def warm_up_critic(model, steps: int):
    """方策を固定してPPOを回し、価値ネットだけを学習させる"""
    params = policy_params(model.policy)
    for p in params:
        p.requires_grad_(False)
    model.learn(steps)
    for p in params:
        p.requires_grad_(True)
    model.num_timesteps = 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="python -m snake_game.pretrain")
    parser.add_argument("name", nargs="?", default="demo", help="モデルの名前")
    parser.add_argument("--min-length", type=int, default=30, help="これより短いプレイは使わない")
    parser.add_argument("--epochs", type=int, default=30, help="お手本を繰り返す最大回数")
    parser.add_argument("--critic-steps", type=int, default=200_000, help="価値ネットの学習ステップ数")
    args = parser.parse_args()

    folder = Path("models") / args.name
    model_path = folder / "model.zip"  # trainで上書きされていく
    backup_path = folder / "pretrained.zip"  # 事前学習直後のまま残す
    if model_path.exists() and not (
        backup_path.exists() and filecmp.cmp(model_path, backup_path, shallow=False)
    ):
        parser.error(
            f"{model_path} は強化学習済みなので上書きしません。"
            "別の名前を付けてください（例: python -m snake_game.pretrain demo2）"
        )

    print("お手本を読み込みます")
    plays = load_dataset(Path("demos"), args.min_length)
    if len(plays) < 2:
        parser.error("お手本が2プレイ以上必要です。--record で録ってください")

    env = make_env()

    # 似た盤面が両方に入らないよう、手ではなくプレイ単位で分ける
    folds = np.array_split(np.arange(len(plays)), min(MAX_FOLDS, len(plays)))
    results = {}
    for arch in POLICY_KWARGS:
        histories = []
        for fold in folds:
            train = [p for i, p in enumerate(plays) if i not in fold]
            valid = tuple(np.concatenate(x) for x in zip(*(plays[i] for i in fold)))
            histories.append(fit(make_model(arch, env, verbose=0), train, args.epochs, valid))
        mean = np.mean(histories, axis=0)  # (エポック, [損失, 正解率])
        best = int(mean[:, 0].argmin())

        # 回数が決まったので、全部のお手本で学習し直す
        model = make_model(arch, env, verbose=0)
        fit(model, plays, best + 1)
        lengths = play_games(model)
        results[arch] = (lengths.mean(), model)
        print(
            f"{arch}: 人間と同じ手を選ぶ率 {mean[best, 1]:.1%} / "
            f"200回遊んだ長さ 平均{lengths.mean():.1f} 最高{lengths.max()}"
            f"（{best + 1}周学習）"
        )

    arch = max(results, key=lambda a: results[a][0])
    print(f"{arch} を採用します。続けて価値ネットを学習します（数分かかります）")

    # お手本の動きを崩さないよう、最初から強く変えすぎない設定にする
    model = make_model(
        arch, env, learning_rate=0.0001, ent_coef=0.005, clip_range=0.1, verbose=0
    )
    model.policy.load_state_dict(results[arch][1].policy.state_dict())
    warm_up_critic(model, args.critic_steps)

    folder.mkdir(parents=True, exist_ok=True)
    model.save(model_path)
    shutil.copyfile(model_path, backup_path)
    print(f"保存しました: {model_path}")
