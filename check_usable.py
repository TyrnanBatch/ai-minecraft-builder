"""Check which downloaded builds are usable as training data.

Goes through CraftAssist, VoxHouse3D and Hack337 builds, measures each one and
writes a report:

    data/usable_report.csv   one row per build, with every measurement and why it failed
    data/usable_ids.txt      just the usable builds, as "dataset/id"

Run from the project folder:

    .venv/bin/pip install numpy tqdm
    .venv/bin/python check_usable.py            # all datasets
    .venv/bin/python check_usable.py --limit 50 # quick test on 50 builds per dataset

Criteria (thresholds can be changed with the command-line options):
  1 fits       trimmed build fits 32 x 32 footprint and 48 tall
  2 size       between --min-blocks and --max-blocks non-air blocks
  3 building   has enough enclosed, roofed air inside ("interior air")
  4 finished   not a junk/test entry (CraftAssist folder names)
  5 palette    at least --min-mappable of blocks are ordinary building blocks
  6 unique     not a copy (or rotation) of an earlier build
  7 shapes     the largest --max-shapes boxes cover at least --coverage of the blocks
               (a rough stand-in for the real shape-token converter, which comes later)
  8 label      recorded only; doesn't decide usability
"""
import argparse
import csv
import hashlib
import json
import os
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from legacy_ids import legacy_name

try:
    from tqdm import tqdm
except ImportError:  # small fallback so the script still runs without tqdm
    def tqdm(it, total=None, desc="", **_):
        total = total or len(it)
        last = -1
        for i, x in enumerate(it, 1):
            done = int(30 * i / total)
            if done != last or i == total:
                last = done
                sys.stderr.write(f"\r{desc} [{'#' * done}{'.' * (30 - done)}] {i}/{total}")
                sys.stderr.flush()
            yield x
        sys.stderr.write("\n")


# ---------------------------------------------------------------- block categories
# Each block name maps to a coarse material category. The model's final palette
# will be roughly this size. None = not something we can build with.
CATEGORY_RULES = [
    # (category, substrings) — checked in order, first match wins
    ("unmappable", ["redstone", "command_block", "rail", "piston", "tnt", "water", "lava",
                    "fire", "portal", "barrier", "structure", "spawner", "observer",
                    "hopper", "dispenser", "dropper", "comparator", "repeater", "tripwire",
                    "lever", "pressure_plate", "daylight", "shulker", "slime", "end_gateway",
                    "unknown_", "jigsaw", "moving_piston", "bubble_column"]),
    ("stairs", ["stairs"]),
    ("slab", ["slab"]),
    ("fence", ["fence"]),          # includes fence gates
    ("wall", ["_wall"]),           # cobblestone_wall etc (wall signs/torches caught below)
    ("door", ["door"]),            # trapdoor matched first below via order
    ("glass_pane", ["glass_pane", "iron_bars"]),
    ("glass", ["glass"]),
    ("light", ["torch", "lantern", "glowstone", "sea_lantern", "lamp", "end_rod",
               "campfire", "shroomlight", "froglight", "candle"]),
    ("leaves", ["leaves"]),
    ("log", ["log", "wood", "stem", "hyphae", "bamboo_block"]),
    ("planks", ["planks", "double_wooden_slab", "bookshelf"]),
    ("stone_bricks", ["stone_bricks", "end_stone_bricks", "nether_bricks", "deepslate_bricks",
                      "deepslate_tiles", "polished_blackstone_bricks", "mud_bricks"]),
    ("bricks", ["bricks"]),
    ("cobblestone", ["cobblestone", "cobbled"]),
    ("sandstone", ["sandstone"]),
    ("quartz", ["quartz", "purpur", "calcite"]),
    ("terracotta", ["terracotta"]),
    ("concrete", ["concrete"]),
    ("wool", ["wool", "carpet"]),
    ("snow_ice", ["snow", "ice"]),
    ("stone", ["stone", "andesite", "diorite", "granite", "deepslate", "tuff", "blackstone",
               "basalt", "obsidian", "prismarine", "netherrack", "end_stone", "magma",
               "double_stone_slab", "bedrock", "mud", "clay"]),
    ("ground", ["dirt", "grass_block", "grass_path", "dirt_path", "sand", "gravel",
                "mycelium", "podzol", "farmland", "moss_block"]),
    ("metal", ["iron_block", "gold_block", "diamond_block", "emerald_block", "lapis_block",
               "coal_block", "copper", "netherite_block", "anvil", "cauldron", "chain"]),
    ("plant", ["flower", "grass", "fern", "sapling", "vine", "mushroom", "dandelion", "poppy",
               "bush", "lily", "cactus", "sugar_cane", "wheat", "carrots", "potatoes",
               "beetroots", "melon", "pumpkin", "cocoa", "nether_wart", "kelp", "seagrass",
               "azalea", "hay_block", "chorus", "tulip", "orchid", "allium", "bluet",
               "daisy", "rose", "lilac", "peony", "sunflower", "cornflower", "lily_of"]),
    ("deco", ["chest", "crafting_table", "furnace", "bed", "sign", "banner", "ladder",
              "flower_pot", "skull", "head", "cake", "jukebox", "note_block", "enchanting",
              "brewing", "beacon", "anvil", "trapdoor", "button", "painting", "item_frame",
              "barrel", "smoker", "loom", "lectern", "composter", "bell", "grindstone",
              "stonecutter", "cartography", "fletching", "smithing", "scaffolding", "cobweb",
              "sponge", "dragon_egg", "end_portal_frame", "frame", "ore"]),
]
# trapdoor must win over door, wall signs/torches/banners must not count as walls
PRE_RULES = [("deco", ["trapdoor", "wall_sign", "wall_banner", "wall_head", "wall_skull"]),
             ("light", ["wall_torch"])]

CATEGORIES = ["air"] + [c for c, _ in CATEGORY_RULES]
CAT_ID = {c: i for i, c in enumerate(CATEGORIES)}
NON_STRUCTURAL = {CAT_ID[c] for c in ("plant", "light", "deco", "unmappable")}
_cat_cache = {}


def clean_name(name: str) -> str:
    name = name.split("[", 1)[0].strip().lower()
    return name.split(":", 1)[1] if ":" in name else name


def category(name: str) -> int:
    if name in _cat_cache:
        return _cat_cache[name]
    n = clean_name(name)
    if n in ("", "air", "cave_air", "void_air"):
        cid = 0
    else:
        cid = None
        for cat, subs in PRE_RULES + CATEGORY_RULES:
            if any(s in n for s in subs):
                cid = CAT_ID[cat]
                break
        if cid is None:
            cid = CAT_ID["unmappable"]
    _cat_cache[name] = cid
    return cid


# ---------------------------------------------------------------- loaders
# Every loader returns a uint8 grid of category ids indexed [x, y, z], y up.

def load_craftassist(path):
    a = np.load(Path(path) / "schematic.npy", allow_pickle=False)  # (y, z, x, [id, meta])
    ids = a[..., 0].transpose(2, 0, 1)                               # -> (x, y, z)
    lut = np.array([category(legacy_name(i)) for i in range(256)], dtype=np.uint8)
    return lut[ids]


def vocab_to_cats(vocab):
    out = []
    for s in vocab:
        s = str(s)
        if s.startswith("legacy:"):
            out.append(category(legacy_name(int(s.split(":")[1]))))
        else:
            out.append(category(s))
    return np.array(out, dtype=np.uint8)


def load_voxhouse(path):
    with np.load(path, allow_pickle=False) as z:
        lut = vocab_to_cats(z["vocab"])
        return lut[z["blockstates"]]


def load_hack337(path):
    bp = json.loads(Path(path).read_text(encoding="utf-8"))
    pal = {k: category(v) for k, v in bp["palette"].items()}
    pal.setdefault(".", 0)
    layers = bp["layers"]                      # layers[y][z] is a row string over x
    dy, dz = len(layers), max(len(l) for l in layers)
    dx = max((len(r) for l in layers for r in l), default=0)
    g = np.zeros((dx, dy, dz), dtype=np.uint8)
    for y, layer in enumerate(layers):
        for z, row in enumerate(layer):
            for x, ch in enumerate(row):
                c = pal.get(ch, CAT_ID["unmappable"])
                if c:
                    g[x, y, z] = c
    return g


# ---------------------------------------------------------------- measurements

def trim(g):
    nz = np.argwhere(g > 0)
    if len(nz) == 0:
        return g[:0, :0, :0]
    lo, hi = nz.min(0), nz.max(0) + 1
    return g[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]


def interior_air(g):
    """Air cells with a structural block somewhere above, and walls on both sides
    along x and along z. A rough 'is this a shelter' measure."""
    solid = (g > 0) & ~np.isin(g, list(NON_STRUCTURAL))
    air = g == 0

    def between(axis):
        fwd = np.maximum.accumulate(solid, axis=axis)
        bwd = np.flip(np.maximum.accumulate(np.flip(solid, axis), axis=axis), axis)
        return fwd & bwd

    above = np.flip(np.maximum.accumulate(np.flip(solid, 1), axis=1), 1)
    return int((air & above & between(0) & between(2)).sum())


def greedy_boxes(g):
    """Greedy meshing: cover all non-air blocks with same-category boxes.
    Returns box volumes, largest first."""
    visited = np.zeros(g.shape, dtype=bool)
    X, Y, Z = g.shape
    vols = []
    for y in range(Y):
        for z in range(Z):
            for x in range(X):
                c = g[x, y, z]
                if c == 0 or visited[x, y, z]:
                    continue
                x2 = x
                while x2 + 1 < X and g[x2 + 1, y, z] == c and not visited[x2 + 1, y, z]:
                    x2 += 1
                z2 = z
                while z2 + 1 < Z:
                    s = slice(x, x2 + 1)
                    if (g[s, y, z2 + 1] == c).all() and not visited[s, y, z2 + 1].any():
                        z2 += 1
                    else:
                        break
                y2 = y
                while y2 + 1 < Y:
                    blk = (slice(x, x2 + 1), y2 + 1, slice(z, z2 + 1))
                    if (g[blk] == c).all() and not visited[blk].any():
                        y2 += 1
                    else:
                        break
                visited[x:x2 + 1, y:y2 + 1, z:z2 + 1] = True
                vols.append((x2 - x + 1) * (y2 - y + 1) * (z2 - z + 1))
    vols.sort(reverse=True)
    return vols


def shape_key(g):
    """Same key for a build and its 90-degree rotations."""
    keys = []
    for k in range(4):
        r = np.ascontiguousarray(np.rot90(g, k, axes=(0, 2)))
        keys.append(hashlib.sha1(str(r.shape).encode() + r.tobytes()).hexdigest())
    return min(keys)


def measure(task):
    dataset, bid, path, label, extra, opts = task
    row = {"dataset": dataset, "id": bid, "label": label, **extra}
    try:
        loader = {"craftassist": load_craftassist, "voxhouse3d": load_voxhouse,
                  "hack337": load_hack337}[dataset]
        g = trim(loader(path))
    except Exception as e:  # a broken file is just unusable, not a crash
        row["error"] = f"{type(e).__name__}: {e}"[:200]
        return row
    dx, dy, dz = g.shape if g.size else (0, 0, 0)
    n = int((g > 0).sum())
    unm = int((g == CAT_ID["unmappable"]).sum())
    row.update(dx=dx, dy=dy, dz=dz, blocks=n,
               mappable=round(1 - unm / n, 3) if n else 0.0)
    fits = max(dx, dz) <= opts["max_xz"] and dy <= opts["max_y"]
    if n and fits and n <= opts["max_blocks"] * 2:
        row["interior_air"] = interior_air(g)
        vols = greedy_boxes(g)
        row["boxes_total"] = len(vols)
        cum = np.cumsum(vols)
        need = int(np.searchsorted(cum, opts["coverage"] * n) + 1)
        row["boxes_needed"] = need
        row["coverage_at_max"] = round(float(cum[min(opts["max_shapes"], len(cum)) - 1]) / n, 3)
        row["_key"] = shape_key(g)
    return row


# ---------------------------------------------------------------- dataset discovery

def find_craftassist(root):
    root = Path(root) / "houses"
    if not root.is_dir():
        return []
    tasks = []
    for d in sorted(root.iterdir()):
        if not (d / "schematic.npy").exists():
            continue
        extra = {"junk_name": int(not d.name.startswith("workdir"))}
        tasks.append(("craftassist", d.name, str(d), "", extra))
    return tasks


def find_voxhouse(root):
    root = Path(root)
    meta = root / "metadata" / "builds.jsonl"
    tasks = []
    if meta.exists():
        for line in meta.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            m = json.loads(line)
            geo = root / m["geometry"] if m.get("geometry") else None
            if geo is None or not geo.exists():
                hits = list((root / "geometry").glob(f"{m['public_id']}*.npz"))
                geo = hits[0] if hits else None
            if geo:
                tasks.append(("voxhouse3d", str(m["public_id"]), str(geo),
                              m.get("class", ""), {}))
    else:  # no metadata: just take every npz
        for f in sorted((root / "geometry").glob("*.npz")):
            tasks.append(("voxhouse3d", f.stem, str(f), "", {}))
    return tasks


def _hack337_titles(root):
    """Best-effort: map blueprint file stem -> a short English description."""
    titles = {}
    f = Path(root) / "blueprints_mapping.jsonl"
    if not f.exists():
        return titles
    for line in f.read_text(encoding="utf-8").splitlines():
        try:
            m = json.loads(line)
        except json.JSONDecodeError:
            continue
        strings = {k: v for k, v in m.items() if isinstance(v, str)}
        name = next((v for v in strings.values() if v.endswith(".json")), None)
        if not name:
            continue
        text = next((v for k, v in strings.items()
                     if not v.endswith(".json") and re.search(r"en|query|title|desc", k, re.I)
                     and not re.search(r"[а-яА-Я]", v)), "")
        titles[Path(name).stem] = " ".join(text.split())[:100]
    return titles


def find_hack337(root):
    root = Path(root)
    titles = _hack337_titles(root)
    return [("hack337", f.stem, str(f), titles.get(f.stem, "text"), {})
            for f in sorted((root / "blueprints").glob("*.json"))]


# ---------------------------------------------------------------- decide + report

def decide(rows, opts):
    seen = {}
    for r in rows:
        why = []
        if "error" in r:
            why.append("unreadable")
        else:
            if max(r["dx"], r["dz"]) > opts["max_xz"] or r["dy"] > opts["max_y"]:
                why.append("too_big")
            if r["blocks"] < opts["min_blocks"]:
                why.append("too_few_blocks")
            if r["blocks"] > opts["max_blocks"]:
                why.append("too_many_blocks")
            if r.get("junk_name"):
                why.append("junk_entry")
            if r["mappable"] < opts["min_mappable"]:
                why.append("odd_blocks")
            if "interior_air" in r and r["interior_air"] < max(
                    opts["min_interior"], opts["min_interior_frac"] * r["blocks"]):
                why.append("not_a_building")
            if "boxes_needed" in r and r["boxes_needed"] > opts["max_shapes"]:
                why.append("too_many_shapes")
            key = r.get("_key")
            if key:
                if key in seen:
                    why.append("duplicate")
                    r["duplicate_of"] = seen[key]
                else:
                    seen[key] = f"{r['dataset']}/{r['id']}"
        r["usable"] = int(not why)
        r["fail_reasons"] = " ".join(why)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default="data", help="folder holding the three datasets")
    ap.add_argument("--limit", type=int, default=0, help="only check N builds per dataset")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--max-xz", type=int, default=32)
    ap.add_argument("--max-y", type=int, default=48)
    ap.add_argument("--min-blocks", type=int, default=100)
    ap.add_argument("--max-blocks", type=int, default=8000)
    ap.add_argument("--min-mappable", type=float, default=0.90)
    ap.add_argument("--min-interior", type=int, default=10)
    ap.add_argument("--min-interior-frac", type=float, default=0.05)
    ap.add_argument("--max-shapes", type=int, default=100)
    ap.add_argument("--coverage", type=float, default=0.85)
    a = ap.parse_args()
    opts = {k: v for k, v in vars(a).items() if k not in ("data", "limit", "workers")}

    data = Path(a.data)
    found = {
        "craftassist": find_craftassist(data / "craftassist"),
        "voxhouse3d": find_voxhouse(data / "voxhouse3d"),
        "hack337": find_hack337(data / "hack337_schematics"),
    }
    tasks = []
    for name, ts in found.items():
        ts = ts[:a.limit] if a.limit else ts
        print(f"{name:12s} {len(ts):5d} builds")
        tasks += [t + (opts,) for t in ts]
    if not tasks:
        sys.exit(f"No builds found under {data.resolve()}")

    rows = []
    with Pool(a.workers) as pool:
        for r in tqdm(pool.imap_unordered(measure, tasks, chunksize=4),
                      total=len(tasks), desc="Checking builds"):
            rows.append(r)
    order = {n: i for i, n in enumerate(found)}
    rows.sort(key=lambda r: (order[r["dataset"]], r["id"]))
    rows = decide(rows, opts)

    cols = ["dataset", "id", "usable", "fail_reasons", "label", "dx", "dy", "dz", "blocks",
            "mappable", "interior_air", "boxes_total", "boxes_needed", "coverage_at_max",
            "duplicate_of", "junk_name", "error"]
    report = data / "usable_report.csv"
    with open(report, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    ok = [f"{r['dataset']}/{r['id']}" for r in rows if r["usable"]]
    (data / "usable_ids.txt").write_text("\n".join(ok) + "\n", encoding="utf-8")

    print(f"\n{'dataset':12s} {'checked':>8s} {'usable':>8s}")
    for name in found:
        rs = [r for r in rows if r["dataset"] == name]
        if rs:
            print(f"{name:12s} {len(rs):8d} {sum(r['usable'] for r in rs):8d}")
    print(f"{'total':12s} {len(rows):8d} {len(ok):8d}\n\nWhy builds failed (a build can fail several):")
    counts = {}
    for r in rows:
        for why in r["fail_reasons"].split():
            counts[why] = counts.get(why, 0) + 1
    for why, c in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"  {why:18s} {c}")
    print(f"\nWrote {report} and {data / 'usable_ids.txt'}")


if __name__ == "__main__":
    main()
