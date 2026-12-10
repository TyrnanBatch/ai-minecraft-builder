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

## Current version: v1

| | |
|---|---|
| Parameters | 108k |
| Training time | ~25 min on a GTX 980 Ti |
| Input | up to 20 words |
| Output | shape tokens, max 512 (about 60–100 shapes) |
| Build space | 32 × 48 × 32 |
| Status | Python model only: not playable in Minecraft yet |

## Known issues (v1)

- **No playable world yet.** v1 only runs in Python (PyTorch). It hasn't been compiled into a datapack, so there's no world file to download and nothing runs inside Minecraft yet.
- **Lumpy layouts.** Builds use the right materials and size, but they don't read clearly as houses.

### What v1 builds right now

| "small wooden cabin with a dark roof" | "big stone house with a garden" |
|---|---|
| ![v1 wooden cabin](docs/images/v1/small_wooden_cabin.png) | ![v1 stone house](docs/images/v1/big_stone_house.png) |

The materials and rough size match the prompts, but the shapes are stacked slabs rather than clear houses.

See [docs/versions/v1.md](docs/versions/v1.md) for details.

## Version history

| Version | Params | Training time | What changed | Result |
|---|---|---|---|---|
| [v1](docs/versions/v1.md) | 108k | ~25 min | First model | Right materials and size, lumpy layout, not in game yet |
| v2 | ~300k | – | Bigger model, longer training | In progress |

## Download and play

Coming soon: the world file and setup steps.

## Data credits

CraftAssist house data (MIT), VoxHouse3D (CC BY-NC 4.0), Hack337 Minecraft-Schematics (MIT). Descriptions were generated locally with Qwen 3.5 9B (`qwen3.5:9b`) through Ollama.
