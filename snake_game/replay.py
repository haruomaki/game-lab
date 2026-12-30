"""
snake_game/replay.py

--record で保存したプレイを再生する。
"""

import argparse
import copy
from dataclasses import dataclass
from pathlib import Path

import pygame

import engine
import snake_game.game as game
from engine.easing import ease_out
from snake_game.play import TEXT_COLOR, draw_state
from snake_game.record import Demo, load_demo

BASE_DELAY = 0.3  # 1倍速のときの1手の秒数
SPEEDS = [1, 2, 4, 8, 16]


@dataclass
class Player:
    """再生位置。リプレイを「コマを進めるゲーム」とみなして、engineで動かす"""

    index: int = 0
    prev_index: int = 0  # アニメーションの始点
    playing: bool = True


def make_frames(demo: Demo) -> list[game.State]:
    """表示する盤面の一覧。記録は各手の直前の盤面なので、最後の1手を進めた結果を足す"""
    last = copy.copy(demo.states[-1])
    if game.simulate(last, demo.actions[-1]):
        if len(last.body) > len(demo.states[-1].body):
            last.apple = None  # 次のリンゴの位置は記録にないので出さない
        return demo.states + [last]
    return demo.states


def run(demo: Demo, title: str):
    frames = make_frames(demo)
    end = len(frames) - 1
    speed = 1  # SPEEDSの添字。Rで最初に戻しても維持する

    # 戻り値は、何コマ動かすか
    def decide(player: Player):
        nonlocal speed
        while True:
            for event in engine.events:
                if event.type != pygame.KEYDOWN:
                    continue
                jump = 10 if event.mod & pygame.KMOD_SHIFT else 1
                match event.key:
                    case pygame.K_SPACE:
                        if player.index == end:  # 最後まで見た後なら最初から
                            player.playing = True
                            return -end
                        player.playing = not player.playing
                    case pygame.K_RIGHT:
                        player.playing = False
                        return jump
                    case pygame.K_LEFT:
                        player.playing = False
                        return -jump
                    case pygame.K_UP:
                        speed = min(speed + 1, len(SPEEDS) - 1)
                    case pygame.K_DOWN:
                        speed = max(speed - 1, 0)
            if player.playing and engine.elapsed >= BASE_DELAY / SPEEDS[speed]:
                return 1
            yield

    def simulate(player: Player, move: int) -> bool:
        before = player.index
        player.index = min(max(before + move, 0), end)
        # 1コマ進むときだけ動きをつけ、戻りやジャンプは瞬時に切り替える
        player.prev_index = before if player.index == before + 1 else player.index
        if player.index == end:
            player.playing = False
        return True

    def render(player: Player):
        duration = min(BASE_DELAY / SPEEDS[speed], 0.12)
        draw_state(frames[player.prev_index], frames[player.index], ease_out(duration))

        status = "PLAY" if player.playing else "PAUSE"
        if player.index == end:
            status = demo.end.upper()
        text = f"{player.index}/{end}   x{SPEEDS[speed]}   {status}"
        engine.draw.text(text, TEXT_COLOR, (10, 385))

    engine.run(
        simulate,
        decide,
        render,
        Player,
        window_title=title,
        window_size=(560, 420),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="python -m snake_game.replay")
    parser.add_argument(
        "file", nargs="?", type=Path, help="省略すると demos/ の一番新しいファイル"
    )
    args = parser.parse_args()

    path: Path | None = args.file
    if path is None:
        files = list(Path("demos").glob("*.json"))
        if not files:
            parser.error("demos/ にファイルがありません。先に --record で録ってください")
        path = max(files, key=lambda p: p.stat().st_mtime)
    elif not path.is_file():
        parser.error(f"ファイルが見つかりません: {path}")

    run(load_demo(path), path.name)
