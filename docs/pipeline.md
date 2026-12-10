# Pipeline: how the training data and model are made

Each step is one script, run from the project folder with `.venv/bin/python <script>`.

| # | Script | What it does | Output |
|---|---|---|---|
| 1 | `check_usable.py` | Filters raw builds: must fit 32×48×32, not junk or redstone farms | `data/usable_ids.txt` (4,074 builds) |
| 2 | `prepare_training_data.py` | Copies usable builds into one folder | `training_data/builds/`, `index.jsonl` |
| 3 | `describe_builds.py` | Local LLM (Ollama, Qwen 3.5 9B) writes short descriptions of each build. Run split across two machines: PC `0:3400`, laptop `3400:` | `descriptions_pc.jsonl` + `descriptions_laptop.jsonl` (merged) |
| 4 | `convert_builds.py` | Turns blocks into shape commands (BOX, SHELL, ROOF, GABLE, DOOR …) with a 32-material palette. Drops interiors and edge terrain, finds sloped roofs from any block, writes gable ends as one GABLE shape, and merges same-material boxes into whole walls. `--preview-dir` writes before/after `.schem` pairs | `shapes.jsonl`, `palette.json` |
| 5 | `make_word_table.py` | Embeds about 10k words (nomic-embed-text), then PCA down to 16 numbers each | `word_table.npz` |
| 6 | `build_dataset.py` | Keeps builds above the match cutoff (`--cutoff`, 0.8 for v1–v2, 0.7 from v3 = 3,837 builds), adds 8 rotations/mirrors, makes the 128-token vocab | `dataset.npz`, `vocab.json`, `prompts.json` |
| 7 | `train.py` | Trains the transformer (`--dropout` from v3) and writes test builds | `models/<name>/`, `test_model_schem/<name>/*.schem` |

Helpers:
- `npz_to_schem.py` exports any build to a `.schem` file to view in game (for example with WorldEdit in a test world).
- `monitor.py` shows a live view of a training run from `models/<name>/log.csv`: loss bar charts, time left, and an overfitting warning. Run it on the training machine, for example `python3 monitor.py v2`.

## Drawing test builds

`train.py` draws test builds automatically at the end of training. To draw more from a saved model, with your own prompts and temperature, run:

```
python train.py --name v2 --d 96 --layers 4 --ff 192 --sample-only --temperature 0.4 --prompt "wooden barn"
```

Lower temperature means safer, more typical builds. 0.4 works much better than 0.8.

## Data sources

| Source | Builds | Licence |
|---|---|---|
| CraftAssist houses | 2,586 | MIT |
| VoxHouse3D | 4,030 | CC BY-NC 4.0 |
| Hack337 Minecraft-Schematics | 669 | MIT |

## Coming later

- Compile weights into a datapack (`.mcfunction`)
- Brain room visualisation
- Packaged world download

## Setup

```
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

For an older NVIDIA GPU, install PyTorch from the cu126 index first (see the comments in `requirements.txt`). Steps 3 and 5 also need [Ollama](https://ollama.com) running locally.
