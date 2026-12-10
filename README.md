# Minecraft Build AI

A tiny transformer that runs **inside vanilla Minecraft Java Edition**: no mods and no command blocks, just a datapack. Write a description in a book, such as *"small wooden cabin with a dark roof"*, and the AI builds it in front of you. A "brain room" lights up its neurons while it thinks.

> Demo GIF: coming soon

## How it works

```
your words ──► word table (16 numbers per word) ──► transformer ──► shape tokens ──► blocks
                                                     (in .mcfunction)   BOX, ROOF, DOOR …
```

- **Training (outside the game):** about 3,800 real player builds, each described by a local LLM and converted into shape commands, are used to train a small PyTorch model.
- **Running (inside the game):** the trained weights are compiled into `.mcfunction` files. The game does the maths with scoreboards and builds the result.

Full details are in [docs/pipeline.md](docs/pipeline.md).

## Built on home hardware

Everything runs locally on two everyday machines. No cloud GPUs or paid APIs were used.

| Machine | CPU | RAM | GPU | Job |
|---|---|---|---|---|
| Desktop PC | AMD Ryzen 5 5600G (6 cores / 12 threads) | 32 GB | GTX 980 Ti, 6 GB | Described builds 0–3,399 and trained the models |
| Laptop | Intel i7-7700HQ (4 cores / 8 threads) | 32 GB | GTX 1050, 4 GB | Described builds 3,400–4,073 and handled data prep |

All 4,074 builds were described by **Qwen 3.5 (9B)** running in Ollama, with the work split across both machines.

## Current version: v3

| | |
|---|---|
| Parameters | 310k |
| Training time | ~64 min (40 epochs) on a GTX 980 Ti |
| Training data | 3,837 builds (cleaner shapes: real roofs, gable ends, whole walls) |
| Test loss | 1.115 (not comparable to v2: different data) |
| Input | up to 20 words |
| Output | shape tokens, max 512, sampled at temperature 0.6 |
| Build space | 32 × 48 × 32 |
| Status | Python model only: not playable in Minecraft yet |

### What v3 builds right now

| "cozy cottage with a fence" (temp 0.6) | "tall narrow brick tower" (temp 0.4) |
|---|---|
| ![v3 cottage](docs/images/v3/cozy_cottage_t60.png) | ![v3 tower](docs/images/v3/brick_tower_t40.png) |

v3 is the same size as v2 but trained on cleaner data. The cottage now has a foundation, walls, windows, a door and a stepped roof. The tower follows "brick" (v2 made it wood), but it still ignores "tall narrow".

## Known issues (v3)

- **No playable world yet.** v3 only runs in Python (PyTorch). It hasn't been compiled into a datapack, so there's no world file to download and nothing runs inside Minecraft yet.
- **Size words are ignored.** "Tall narrow" still gives a wide, low build.
- **Small details get lost,** for example the fence in "cottage with a fence".
- **Temperature matters.** 0.4 is tidy but plain, and 0.8 is detailed but messy. 0.6 is the best balance.

v4 is being planned: a size and material plan at the start of each build, building-stage markers, and material-swap augmentation. See [docs/versions/v3.md](docs/versions/v3.md) for details.

## Version history

| Version | Params | Training time | What changed | Result |
|---|---|---|---|---|
| [v1](docs/versions/v1.md) | 108k | ~25 min | First model | Right materials and size, lumpy layout, not in game yet |
| [v2](docs/versions/v2.md) | 310k | ~45 min to best (200 epoch run) | Bigger model, temperature 0.4 | More house-like, overfits after epoch 31, ignores some prompt words |
| [v3](docs/versions/v3.md) | 310k | ~64 min | Cleaner converter (roofs, GABLE, merged walls), 70% cutoff, dropout 0.1, 40 epochs | Real roofs and windows at temp 0.6, follows "brick", still ignores size words |
| v4 | ~310k | – | Plan-first tokens, building stages, material swaps | Planning |

## Download and play

Coming soon: the world file and setup steps.

## Data credits

CraftAssist house data (MIT), VoxHouse3D (CC BY-NC 4.0), Hack337 Minecraft-Schematics (MIT). Descriptions were generated locally with Qwen 3.5 9B (`qwen3.5:9b`) through Ollama.
