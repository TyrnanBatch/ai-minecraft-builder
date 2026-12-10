"""Copy every usable build into training_data/, all in one format.

Reads data/usable_ids.txt (made by check_usable.py) and writes:

    training_data/builds/<dataset>__<id>.npz   one file per build
    training_data/index.jsonl                  one line per build: source, label, size, licence

Each .npz holds:
    blocks  uint16 array indexed [x, y, z], y up, trimmed to the build (no empty border)
    vocab   block names; blocks values index into it, vocab[0] is always "air"

Block names are modern ("minecraft:oak_stairs[facing=north]"). Builds from old
worlds (CraftAssist, legacy VoxHouse3D) only have the block type, e.g. "minecraft:oak_stairs".
The original downloads in data/ are left untouched.

Run from the project folder:
    .venv/bin/python prepare_training_data.py
"""
import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np

from check_usable import find_craftassist, find_hack337, find_voxhouse, tqdm, trim
from legacy_ids import legacy_name

LICENCES = {"craftassist": "MIT (CraftAssist repo; Meta)",
            "voxhouse3d": "CC-BY-NC-4.0 (credit VoxHouse3D)",
            "hack337": "MIT (Hack337/Minecraft-Schematics)"}


def full(name):
    name = str(name).strip()
    if name in ("", "air", "minecraft:air", "cave_air", "minecraft:cave_air"):
        return "air"
    return name if ":" in name.split("[")[0] else "minecraft:" + name


def names_craftassist(path):
    a = np.load(Path(path) / "schematic.npy", allow_pickle=False)[..., 0].transpose(2, 0, 1)
    ids = np.unique(a)
    return a, {int(i): full(legacy_name(i)) for i in ids}


def names_voxhouse(path):
    with np.load(path, allow_pickle=False) as z:
        vocab, g = z["vocab"], z["blockstates"]
    names = {}
    for i in np.unique(g):
        s = str(vocab[i])
        names[int(i)] = full(legacy_name(int(s.split(":")[1]))) if s.startswith("legacy:") else full(s)
    return g, names


def names_hack337(path):
    bp = json.loads(Path(path).read_text(encoding="utf-8"))
    chars = {".": 0}
    names = {0: "air"}
    for ch, name in bp["palette"].items():
        if ch != ".":
            chars[ch] = len(names)
            names[chars[ch]] = full(name)
    layers = bp["layers"]
    dy, dz = len(layers), max(len(l) for l in layers)
    dx = max((len(r) for l in layers for r in l), default=0)
    g = np.zeros((dx, dy, dz), dtype=np.uint16)
    for y, layer in enumerate(layers):
        for z, row in enumerate(layer):
            for x, ch in enumerate(row):
                g[x, y, z] = chars.get(ch, 0)
    return g, names


LOADERS = {"craftassist": names_craftassist, "voxhouse3d": names_voxhouse, "hack337": names_hack337}


def to_common(g, names):
    """Re-index so vocab is compact, sorted, with air at 0."""
    present = [int(i) for i in np.unique(g)]
    vocab = ["air"] + sorted({names[i] for i in present} - {"air"})
    pos = {n: k for k, n in enumerate(vocab)}
    lut = np.zeros(int(g.max()) + 1, dtype=np.uint16)
    for i in present:
        lut[i] = pos[names[i]]
    return trim(lut[g]), np.array(vocab)


def safe(s):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s)[:120]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="training_data")
    a = ap.parse_args()
    data, out = Path(a.data), Path(a.out)

    ids_file = data / "usable_ids.txt"
    if not ids_file.exists():
        sys.exit(f"{ids_file} not found: run check_usable.py first")
    wanted = {l.strip() for l in ids_file.read_text(encoding="utf-8").splitlines() if l.strip()}

    found = (find_craftassist(data / "craftassist") + find_voxhouse(data / "voxhouse3d")
             + find_hack337(data / "hack337_schematics"))
    tasks = [t for t in found if f"{t[0]}/{t[1]}" in wanted]
    missing = len(wanted) - len(tasks)

    if (out / "builds").exists():
        shutil.rmtree(out / "builds")       # rebuild from scratch so removed builds disappear
    (out / "builds").mkdir(parents=True, exist_ok=True)

    index, failed = [], []
    for dataset, bid, path, label, _ in tqdm(tasks, total=len(tasks), desc="Copying builds"):
        try:
            g, names = LOADERS[dataset](path)
            blocks, vocab = to_common(g, names)
        except Exception as e:
            failed.append(f"{dataset}/{bid}: {type(e).__name__}: {e}")
            continue
        fname = f"{dataset}__{safe(bid)}.npz"
        np.savez_compressed(out / "builds" / fname, blocks=blocks, vocab=vocab)
        dx, dy, dz = blocks.shape
        index.append({"file": f"builds/{fname}", "dataset": dataset, "id": bid,
                      "label": (label if label not in ("", "text") else "generic_house"), "size": [dx, dy, dz],
                      "blocks": int((blocks > 0).sum()), "licence": LICENCES[dataset],
                      "source": str(Path(path))})

    with open(out / "index.jsonl", "w", encoding="utf-8") as f:
        for r in index:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"\nCopied {len(index)} builds to {out / 'builds'}")
    for ds in LICENCES:
        print(f"  {ds:12s} {sum(r['dataset'] == ds for r in index)}")
    if missing:
        print(f"{missing} ids in usable_ids.txt weren't found in {data}")
    for f_ in failed:
        print("  failed:", f_)
    print(f"Index: {out / 'index.jsonl'}")


if __name__ == "__main__":
    main()
