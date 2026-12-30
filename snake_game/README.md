# スネークAIの育て方

コマンドは `game-lab` フォルダで実行する。

## 0. 準備（最初の1回だけ）

```powershell
pip install pygame gymnasium numpy stable-baselines3[extra]
```

## 1. お手本を録る

```powershell
python -m snake_game.play --step --record
```

矢印キーで遊ぶ。終わったら Q。何プレイか録る。

## 2. お手本を真似させる

```powershell
python -m snake_game.pretrain
```

## 3. 強化学習で鍛える

```powershell
python -m snake_game.train demo
```

好きなところで Ctrl+C。もう一度打つと続きから。

## 4. AIのプレイを見る

```powershell
python -m snake_game.play ai demo
```

物足りなければ 3 に戻る。
