# Minecraft Build AI: progress so far

*Snapshot: 10 Dec 2026, after model v3.*

## The goal

A tiny AI that runs **inside vanilla Minecraft Java** (a datapack, no mods, no command blocks). You type a description, like "small wooden cabin with a dark roof", and it builds it. It ships as a downloadable world with a "brain room" that shows the neurons working. Training happens outside the game, on a PC.

## What we've done

1. **Collected builds.** About 7,300 player-made builds from three public datasets: CraftAssist houses, VoxHouse3D and Hack337 schematics.
2. **Filtered them** (`check_usable.py`). We kept 4,074 builds that fit in a 32 × 48 × 32 space and aren't junk like redstone farms.
3. **Described them** (`describe_builds.py`). A local LLM (qwen3.5:9b in Ollama) wrote several short text descriptions for each build, so no paid API was needed. The work was split across the laptop and the PC.
4. **Turned blocks into shapes** (`convert_builds.py`). Each build becomes a list of up to about 60 to 100 shape commands (BOX, SHELL, ROOF, DOOR, LIGHT, FENCE, BLOCK and so on) using a 32-material palette. Interiors are dropped and edge terrain is stripped. The median build still matches 99% of its original outside. We kept builds with 80% or better: **3,379 builds**.
5. **Gave words a meaning** (`make_word_table.py`). Instead of learning English from scratch, we borrow word meanings: about 10,200 words, each as 16 numbers (an Ollama embedding squeezed down with PCA). In game this is just a lookup table.
6. **Built the training set** (`build_dataset.py`). 8 rotations and mirrors per build give **27,032 sequences**. The vocabulary has 128 tokens, a sequence holds at most 512 tokens, and 5% of builds are held back for testing.
7. **Trained v1, v2 and v3** (`train.py`) on the PC's GTX 980 Ti.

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

## What v2 is

- The **same design, 3× bigger:** 310k parameters, with 96 dimensions, 4 layers and a 192-wide feed-forward layer. That's about the most that can still build in reasonable time inside Minecraft.
- The **best test loss was 0.998** (v1: about 1.1), reached at epoch 31 of a 200-epoch overnight run. After that it overfit, memorising builds instead of learning general rules, so about 40 epochs is enough.
- Builds are drawn at **temperature 0.4** instead of 0.8.

## How v2 does

- **Better:** at temperature 0.4, builds look much more like buildings, with walls, corner posts, windows, doors and roofs.
- **Not yet:** they still aren't good houses. Roofs are stacked slabs, and prompt words like "tall" and "brick" are sometimes ignored.
- **Not yet:** there's still no playable world. v2 only runs in Python.

## What v3 is

- The **same size as v2** (310k), trained on **cleaner data**. The converter now finds sloped roofs and writes them as one shape, writes the triangle end walls as one new GABLE shape, and merges small boxes into whole walls. A typical build went from about 528 tokens to 424.
- **More builds:** 3,837 at a 70% cutoff (v2 used 3,379).
- **Dropout 0.1** and **40 epochs**, about 64 minutes.

## How v3 does

- **Better:** at temperature 0.6 the cottage is a real house (foundation, windows, door, stepped roof), "brick" is now followed, and there's no overfitting.
- **Not yet:** size words like "tall narrow" are ignored, small details like fences are lost, and builds get messy at higher temperatures.
- **Not yet:** there's still no playable world.

## Next (v4, planning)

- **Plan first:** a few tokens for size and main materials at the start of each build, so it follows the prompt.
- **Building stages:** marker tokens for floor, walls, roof and details.
- **Material swaps** for more varied training data.
- After that: compile the model into a datapack, build the brain room, and package the world.
- Long term: build anything, not just houses (for example voxelised 3D models, and cylinder and cone shapes).
