"""Assemble the training set: descriptions + shape tokens, 8 rotations/mirrors per build.

Reads   training_data/shapes.jsonl        (from convert_builds.py)
        training_data/descriptions*.jsonl (from describe_builds.py; all files are merged)
        training_data/palette.json, training_data/word_table.npz (from make_word_table.py)
Writes  training_data/vocab.json          the 128 output tokens
        training_data/dataset.npz         seqs [N, L] uint8 (padded with 0), lens, build, aug, val
        training_data/prompts.json        descriptions per build (picked at random during training)

Run from the project folder:
    .venv/bin/python build_dataset.py              # 80% match cutoff (our decision)
    .venv/bin/python build_dataset.py --cutoff 0.7
"""
import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ARITY = {"BOX": 7, "SHELL": 7, "CYL": 6, "CONE": 6, "ROOF": 7, "DOOR": 5, "LIGHT": 4,
         "FENCE": 6, "TREE": 5, "BLOCK": 4, "GABLE": 7}
FACINGS, AXES = ["N", "E", "S", "W"], ["X", "Z"]
LIGHT_KINDS, TREE_KINDS = ["lantern", "torch", "glowstone"], ["oak", "spruce", "birch"]
VOCAB_SIZE = 128


def make_vocab(palette):
    v = ["<pad>", "<bos>", "<sep>", "<eos>"] + [str(i) for i in range(48)] + list(ARITY) \
        + palette + FACINGS + AXES + LIGHT_KINDS + TREE_KINDS
    v += [f"<reserved{i}>" for i in range(VOCAB_SIZE - len(v))]
    assert len(v) == VOCAB_SIZE, len(v)
    return v


def parse(tokens):
    shapes, i = [], 0
    while i < len(tokens):
        op = tokens[i]
        n = ARITY[op]
        shapes.append([op] + tokens[i + 1:i + 1 + n])
        i += 1 + n
    return shapes


def transform(shapes, size, rot, mirror):
    """Mirror along x (optional), then rotate `rot` quarter turns. size = [X, Y, Z]."""
    X, _, Z = size

    def xz(x, z):
        x, z, xd, zd = int(x), int(z), X, Z
        if mirror:
            x = xd - 1 - x
        for _ in range(rot):
            x, z, xd, zd = zd - 1 - z, x, zd, xd
        return x, z

    def face(f):
        i = FACINGS.index(f)
        if mirror and f in "EW":
            i = (i + 2) % 4
        return FACINGS[(i + rot) % 4]

    def axis(a):
        return a if rot % 2 == 0 else ("Z" if a == "X" else "X")

    out = []
    for s in shapes:
        op, a = s[0], s[1:]
        if op in ("BOX", "SHELL"):
            (x0, z0), (x1, z1) = xz(a[0], a[2]), xz(a[3], a[5])
            out.append([op, min(x0, x1), a[1], min(z0, z1), max(x0, x1), a[4], max(z0, z1), a[6]])
        elif op in ("ROOF", "GABLE", "FENCE"):
            (x0, z0), (x1, z1) = xz(a[0], a[1]), xz(a[2], a[3])
            rest = [a[4], axis(a[5]), a[6]] if op != "FENCE" else [a[4], a[5]]
            out.append([op, min(x0, x1), min(z0, z1), max(x0, x1), max(z0, z1)] + rest)
        elif op in ("DOOR", "LIGHT", "BLOCK"):
            x, z = xz(a[0], a[2])
            extra = [face(a[3]), a[4]] if op == "DOOR" else a[3:]
            out.append([op, x, a[1], z] + extra)
        elif op in ("CYL", "CONE", "TREE"):
            x, z = xz(a[0], a[1])
            out.append([op, x, z] + a[2:])
    return [[str(t) for t in s] for s in out]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default="training_data")
    ap.add_argument("--cutoff", type=float, default=0.8)
    ap.add_argument("--val", type=float, default=0.05, help="share of builds kept back for testing")
    a = ap.parse_args()
    data = Path(a.data)

    palette = json.loads((data / "palette.json").read_text())["palette"]
    vocab = make_vocab(palette)
    tid = {t: i for i, t in enumerate(vocab)}
    (data / "vocab.json").write_text(json.dumps(vocab, indent=0))

    descs = defaultdict(set)
    for f in sorted(data.glob("descriptions*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                descs[r["file"]].add(r["description"])

    rows = [json.loads(l) for l in (data / "shapes.jsonl").read_text().splitlines() if l.strip()]
    keep = [r for r in rows if r.get("status") == "ok" and r["match"] >= a.cutoff and descs.get(r["file"])]
    no_desc = sum(1 for r in rows if r.get("status") == "ok" and r["match"] >= a.cutoff and not descs.get(r["file"]))
    print(f"{len(rows)} converted builds, {len(keep)} pass {a.cutoff:.0%} and have descriptions"
          + (f" ({no_desc} passed but have no description)" if no_desc else ""))

    rng = random.Random(0)
    files = [r["file"] for r in keep]
    val_files = set(rng.sample(files, max(1, int(len(files) * a.val))))

    seqs, build, aug, val, prompts = [], [], [], [], []
    for b, r in enumerate(keep):
        shapes = parse(r["tokens_list"])
        prompts.append(sorted(descs[r["file"]]))
        for k in range(8):
            t = transform(shapes, r["size"], rot=k % 4, mirror=k >= 4)
            ids = [tid[x] for s in t for x in s] + [tid["<eos>"]]
            seqs.append(ids); build.append(b); aug.append(k); val.append(r["file"] in val_files)

    L = max(map(len, seqs))
    arr = np.zeros((len(seqs), L), np.uint8)
    for i, s in enumerate(seqs):
        arr[i, :len(s)] = s
    np.savez_compressed(data / "dataset.npz", seqs=arr, lens=np.array([len(s) for s in seqs], np.int16),
                        build=np.array(build, np.int32), aug=np.array(aug, np.uint8), val=np.array(val))
    (data / "prompts.json").write_text(json.dumps({"files": files, "prompts": prompts}))

    # word coverage against the borrowed word table
    wt = data / "word_table.npz"
    if wt.exists():
        known = set(np.load(wt)["words"].tolist())
        words = Counter(w for p in prompts for d in p for w in re.findall(r"[a-z]+", d))
        miss = [w for w in words if w not in known]
        print(f"Description words: {len(words)} different, {len(miss)} not in the word table"
              + (f" (e.g. {', '.join(miss[:8])})" if miss else ""))
    else:
        print("No word_table.npz yet: run make_word_table.py")

    n_val = sum(val) // 8
    print(f"Saved {len(seqs)} sequences ({len(keep)} builds x 8 rotations/mirrors), longest {L} tokens")
    print(f"Train {len(keep) - n_val} builds, test {n_val} builds; "
          f"{sum(len(p) for p in prompts)} descriptions -> about {len(seqs) * 3:,} examples")


if __name__ == "__main__":
    main()
