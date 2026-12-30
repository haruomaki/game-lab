"""
snake_game/record.py

お手本プレイの記録。1プレイを1つのJSONファイルに保存する。

{
  "grid": [幅, 高さ],
  "end": "dead" | "cleared" | "quit",
  "length": 終了時の長さ,
  "steps": [
    {"direction": 直前の向き, "body": [[x, y], ...], "apple": [x, y], "action": 実際に進んだ向き},
    ...
  ]
}

向きは 0=上, 1=下, 2=左, 3=右。bodyの先頭が頭。
"""

import json
from datetime import datetime
from pathlib import Path

import snake_game.game as game
from engine import EndReason


class DemoRecorder:
    def __init__(self, folder: str):
        self.folder = Path(folder)
        self._start()

    def _start(self):
        self.steps: list[dict] = []
        self.state: game.State | None = None
        self.cleared = False

    def step(self, state: game.State, msg: game.Action) -> None:
        self.state = state  # simulateで書き換わるので、endの時点では最終状態になっている
        if state.apple is None:  # クリア後の動きは記録しない
            self.cleared = True
            return
        self.steps.append(
            {
                "direction": state.direction,
                "body": [[int(b.x), int(b.y)] for b in state.body],
                "apple": [int(state.apple.x), int(state.apple.y)],
                # 押したキーではなく、実際に進む向きを残す
                "action": game.next_direction(state, msg),
            }
        )

    def end(self, reason: EndReason) -> None:
        if reason != "reset" and self.steps and self.state is not None:
            self._save(reason, self.state)
        self._start()

    def _save(self, reason: EndReason, state: game.State) -> None:
        if self.cleared or state.apple is None:
            result = "cleared"
        else:
            result = "dead" if reason == "over" else "quit"

        length = len(state.body)
        data = {
            "grid": [game.GRID_WIDTH, game.GRID_HEIGHT],
            "end": result,
            "length": length,
            "steps": self.steps,
        }

        self.folder.mkdir(parents=True, exist_ok=True)
        name = f"{datetime.now():%Y%m%d-%H%M%S}_len{length}"
        path = self.folder / f"{name}.json"
        n = 2
        while path.exists():  # 同じ秒に終わったプレイを上書きしない
            path = self.folder / f"{name}_{n}.json"
            n += 1
        path.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
        print(f"保存しました: {path}（{len(self.steps)}手, {result}）")
