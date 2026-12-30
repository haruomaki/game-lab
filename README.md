# game-lab

A small place to make games with Python and pygame.
It has a Snake game. You can play it yourself, or let an AI play it.

## What you need

- Python 3.12 or newer
- These packages:

```powershell
pip install pygame gymnasium numpy stable-baselines3[extra]
```

`gymnasium` and `stable-baselines3` are only needed for the AI.

## Play Snake

Run these commands from the `game-lab` folder.

```powershell
python -m snake_game.play          # you play
python -m snake_game.play --step   # you play, one move per key press
python -m snake_game.play --record # you play, and every game is saved
python -m snake_game.play random   # random moves
python -m snake_game.play ai       # the AI plays
```

The `ai` mode needs a trained model at `models/PPO_1/model.zip`.
To use another model, add its name: `python -m snake_game.play ai demo`.

### Keys

| Key        | What it does   |
| ---------- | -------------- |
| Arrow keys | Move the snake |
| R          | Start again    |
| Q          | Quit           |

### Record your games

With `--record`, each game is saved to its own file in `demos/`.
You can use it together with `--step`.

- The file name has the date, time and snake length, like `20261230-120612_len43.json`.
- `R` throws away the current game. It is not saved.
- `Q` saves the current game and quits.

### Watch a recorded game

```powershell
python -m snake_game.replay                      # the newest game
python -m snake_game.replay demos/xxxx_len43.json  # a game you choose
```

| Key                | What it does                                |
| ------------------ | ------------------------------------------- |
| Space              | Pause / play (at the end: play again)       |
| Left / Right       | Go back / forward one move                  |
| Shift + Left/Right | Go back / forward ten moves                 |
| Up / Down          | Faster / slower                             |
| R                  | Back to the start                           |
| Q                  | Quit                                        |

## Train the AI

For a short step-by-step guide (in Japanese), see [snake_game/README.md](snake_game/README.md).

```powershell
python -m snake_game.pretrain        # copy your recorded games, saved as "demo"
python -m snake_game.train demo      # train "demo" more
python -m snake_game.train           # train "PPO_1"
```

- A model is saved to `models/<name>/model.zip`.
- If this file already exists, training continues from it.
- Training takes a long time. Press Ctrl+C to stop. The model is saved, and you can start again later.
- To start a new model without your games: `python -m snake_game.train scratch --arch cnn`

To watch the training charts:

```powershell
tensorboard --logdir models
```

## Folders

| Folder        | What is inside                              |
| ------------- | ------------------------------------------- |
| `engine/`     | Simple game engine (game loop, drawing)     |
| `snake_game/` | Snake game, AI environment, and training    |
| `examples/`   | Small example                               |
| `models/`     | Trained AI models (not saved in git)        |
| `demos/`      | Games you recorded with `--record`          |

## License

MIT. See [LICENSE.md](LICENSE.md).
