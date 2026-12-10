# Minecraft Build AI: progress so far

*Snapshot: 10 Dec 2026, after model v1.*

## The goal

A tiny AI that runs **inside vanilla Minecraft Java** (a datapack, no mods, no command blocks). You type a description, like "small wooden cabin with a dark roof", and it builds it. It ships as a downloadable world with a "brain room" that shows the neurons working. Training happens outside the game, on a PC.

## What we've done

1. **Collected builds.** About 7,300 player-made builds from three public datasets: CraftAssist houses, VoxHouse3D and Hack337 schematics.
2. **Filtered them** (`check_usable.py`). We kept 4,074 builds that fit in a 32 × 48 × 32 space and aren't junk like redstone farms.
3. **Described them** (`describe_builds.py`). A local LLM (qwen3.5:9b in Ollama) wrote several short text descriptions for each build, so no paid API was needed. The work was split across the laptop and the PC.
4. **Turned blocks into shapes** (`convert_builds.py`). Each build becomes a list of up to about 60 to 100 shape commands (BOX, SHELL, ROOF, DOOR, LIGHT, FENCE, BLOCK and so on) using a 32-material palette. Interiors are dropped and edge terrain is stripped. The median build still matches 99% of its original outside. We kept builds with 80% or better: **3,379 builds**.
5. **Gave words a meaning** (`make_word_table.py`). Instead of learning English from scratch, we borrow word meanings: about 10,200 words, each as 16 numbers (an Ollama embedding squeezed down with PCA). In game this is just a lookup table.
6. **Built the training set** (`build_dataset.py`). 8 rotations and mirrors per build give **27,032 sequences**. The vocabulary has 128 tokens, a sequence holds at most 512 tokens, and 5% of builds are held back for testing.
7. **Trained v1** (`train.py`) on the PC's GTX GPU.

## What v1 is

- A **108k-parameter transformer** with 64 dimensions, 3 layers, 4 heads and a 128-wide feed-forward layer. It trained for 30 epochs and reached a test loss of about 1.1.
- **Input:** up to 20 words, each turned into its 16-number meaning.
- **Output:** shape tokens, one at a time. Grammar masking means that after `BOX` it can only pick numbers, then a material, so every output is a valid build.
- **Designed to port into Minecraft:** no biases, ReLU, RMSNorm, rotary positions, and the input and output embeddings are shared. These keep the maths simple enough for `.mcfunction`.
- `train.py` also writes test builds as `.schem` files so you can look at them in-game.

## How v1 does

- **Good:** it follows the prompt's materials and size. Stone stays stone, and "tiny" stays small.
- **Not yet:** the layout is lumpy. Builds don't read clearly as houses.
- **Not yet:** there's no playable world. v1 only runs in Python, and its builds are viewed as `.schem` files.

## Next

- **v2:** about 300k parameters (96 dimensions, 4 layers, 192 feed-forward, 60 epochs). It's in progress in another thread. 300k is about the limit for a reasonable build time in game.
- If v2 is still lumpy, fix the converter. Gable roof ends currently become many thin boxes, which teaches messy patterns.
- Then compile the model into a datapack, build the brain room, and package the world.
