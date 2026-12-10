"""Turn one of our training_data/builds/*.npz files into a WorldEdit .schem file.

    .venv/bin/python npz_to_schem.py                      # random build -> ~/Downloads
    .venv/bin/python npz_to_schem.py training_data/builds/craftassist__xxx.npz --out ~/Downloads

Writes Sponge schematic v2 (gzipped NBT), which WorldEdit, FAWE and Litematica can load:
put it in .minecraft/config/worldedit/schematics/ then //schem load <name> and //paste.
No extra packages needed beyond numpy.
"""
import argparse
import gzip
import random
import struct
from pathlib import Path

import numpy as np

DATA_VERSION = 3700  # 1.20.4; WorldEdit upgrades older/newer as needed


# --- minimal NBT writer -------------------------------------------------------
def _name(n):
    b = n.encode("utf-8")
    return struct.pack(">H", len(b)) + b


def tag(t, name, payload):
    return bytes([t]) + _name(name) + payload


def t_short(n, v): return tag(2, n, struct.pack(">h", v))
def t_int(n, v): return tag(3, n, struct.pack(">i", v))
def t_bytes(n, b): return tag(7, n, struct.pack(">i", len(b)) + b)
def t_compound(n, items): return tag(10, n, b"".join(items) + b"\x00")
def t_ints(n, vals): return tag(11, n, struct.pack(">i", len(vals)) + b"".join(struct.pack(">i", v) for v in vals))


def varints(values):
    out = bytearray()
    for v in values:
        v = int(v)
        while v & ~0x7F:
            out.append((v & 0x7F) | 0x80)
            v >>= 7
        out.append(v)
    return bytes(out)


def convert(npz_path, out_path):
    with np.load(npz_path, allow_pickle=False) as z:
        blocks, vocab = z["blocks"], [str(v) for v in z["vocab"]]
    return write_schem(blocks, vocab, out_path)


def write_schem(blocks, vocab, out_path):
    """blocks: int array [x, y, z] indexing vocab (block names)."""
    vocab = ["minecraft:air" if v == "air" else v for v in vocab]
    w, h, l = blocks.shape                                  # [x, y, z]
    order = blocks.transpose(1, 2, 0).ravel()               # index = x + z*W + y*W*L
    root = t_compound("Schematic", [
        t_int("Version", 2),
        t_int("DataVersion", DATA_VERSION),
        t_short("Width", w), t_short("Height", h), t_short("Length", l),
        t_ints("Offset", [0, 0, 0]),
        t_int("PaletteMax", len(vocab)),
        t_compound("Palette", [t_int(name, i) for i, name in enumerate(vocab)]),
        t_bytes("BlockData", varints(order)),
    ])
    out_path.write_bytes(gzip.compress(root))
    return w, h, l, int((blocks > 0).sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("npz", nargs="?", help="build file (default: a random one)")
    ap.add_argument("--builds", default="training_data/builds")
    ap.add_argument("--out", default="~/Downloads")
    a = ap.parse_args()
    src = Path(a.npz) if a.npz else random.choice(sorted(Path(a.builds).glob("*.npz")))
    out_dir = Path(a.out).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / (src.stem.replace(".", "_") + ".schem")
    w, h, l, n = convert(src, dst)
    print(f"{src.name} -> {dst}  ({w}x{h}x{l}, {n} blocks)")


if __name__ == "__main__":
    main()
