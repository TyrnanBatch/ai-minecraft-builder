# Minecraft Build AI

A tiny transformer that runs **inside vanilla Minecraft Java Edition**: no mods and no command blocks, just a datapack. Write a description in a book, such as *"small wooden cabin with a dark roof"*, and the AI builds it in front of you. A "brain room" lights up its neurons while it thinks.

> Demo GIF: coming soon

## How it works

```
your words ──► word table (16 numbers per word) ──► transformer ──► shape tokens ──► blocks
                                                     (in .mcfunction)   BOX, ROOF, DOOR …
```

- **Training (outside the game):** about 3,400 real player builds, each described by a local LLM and converted into shape commands, are used to train a small PyTorch model.
- **Running (inside the game):** the trained weights are compiled into `.mcfunction` files. The game does the maths with scoreboards and builds the result.

Full details are in [docs/pipeline.md](docs/pipeline.md).

## Built on home hardware

Everything runs locally on two everyday machines. No cloud GPUs or paid APIs were used.

| Machine | CPU | RAM | GPU | Job |
|---|---|---|---|---|
| Desktop PC | AMD Ryzen 5 5600G (6 cores / 12 threads) | 32 GB | GTX 980 Ti, 6 GB | Described builds 0–3,399 and trained the models |
| Laptop | Intel i7-7700HQ (4 cores / 8 threads) | 32 GB | GTX 1050, 4 GB | Described builds 3,400–4,073 and handled data prep |

All 4,074 builds were described by **Qwen 3.5 (9B)** running in Ollama, with the work split across both machines.

## Current version: v2

| | |
|---|---|
| Parameters | 310k |
| Training time | ~45 min to its best model (epoch 31) on a GTX 980 Ti |
| Test loss | 0.998 |
| Input | up to 20 words |
| Output | shape tokens, max 512 (about 60–100 shapes), sampled at temperature 0.4 |
| Build space | 32 × 48 × 32 |
| Status | Python model only: not playable in Minecraft yet |

### What v2 builds right now (temperature 0.4)

| "cozy cottage with a fence" | "tall narrow brick tower" |
|---|---|
| ![v2 cottage](docs/images/v2/cozy_cottage_with_fence_temp_40.png) | ![v2 tower](docs/images/v2/tall_narrow_brick_tower_t40.png) |

The cottage now reads as a building, with walls, corner posts, windows, a door and a roof. The tower shows the main weakness: it ignored "tall" and "brick".

## Known issues (v2)

- **No playable world yet.** v2 only runs in Python (PyTorch). It hasn't been compiled into a datapack, so there's no world file to download and nothing runs inside Minecraft yet.
- **Not good houses yet.** Roofs are stacked slabs rather than slopes, and the proportions are off.
- **Prompt details get lost.** Size and material words like "tall" and "brick" are sometimes ignored.
- **Overfitting.** Test loss was best at epoch 31 and then got worse, so the model memorises builds instead of learning general rules.

v3 is in progress: cleaner roof shapes in the training data, dropout, and shorter training. See [docs/versions/v2.md](docs/versions/v2.md) for details.

## Version history

| Version | Params | Training time | What changed | Result |
|---|---|---|---|---|
| [v1](docs/versions/v1.md) | 108k | ~25 min | First model | Right materials and size, lumpy layout, not in game yet |
| [v2](docs/versions/v2.md) | 310k | ~45 min to best (200 epoch run) | Bigger model, temperature 0.4 | More house-like, overfits after epoch 31, ignores some prompt words |
| v3 | ~310k | – | Cleaner roof shapes, dropout, ~40 epochs | In progress |

## Download and play

Coming soon: the world file and setup steps.

## Data credits

CraftAssist house data (MIT), VoxHouse3D (CC BY-NC 4.0), Hack337 Minecraft-Schematics (MIT). Descriptions were generated locally with Qwen 3.5 9B (`qwen3.5:9b`) through Ollama.
