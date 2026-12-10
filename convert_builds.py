"""Convert every real build into shape tokens (proposal v2) and score how well each converts.

Reads   training_data/index.jsonl + training_data/builds/*.npz
Writes  training_data/palette.json   the 32 materials (made on the first run, from block counts)
        training_data/shapes.jsonl   one line per build: file, tokens, shapes, token count, match score
        <preview-dir>/               a few before/after .schem pairs to look at in game

Run from the project folder:
    .venv/bin/python convert_builds.py                  # all builds, report + 20 previews
    .venv/bin/python convert_builds.py --limit 50       # quick test
    .venv/bin/python convert_builds.py --remake-palette # recount materials

Nothing is thrown away yet: every build is written with its score, and the report shows how
many pass each cutoff so we can choose one together.
"""
import argparse
import json
import random
import re
from collections import Counter, deque
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from npz_to_schem import write_schem

W, H = 32, 48                # footprint and height limits
BUDGET = 490                 # build tokens allowed (proposal v2: ~490 + prompt in 512)
PALETTE_SIZE = 32
OP_COST = {"BOX": 8, "SHELL": 8, "CYL": 7, "CONE": 7, "ROOF": 8, "DOOR": 6,
           "LIGHT": 5, "FENCE": 7, "TREE": 6, "BLOCK": 5, "GABLE": 8}

WOODS = ("pale_oak", "dark_oak", "oak", "spruce", "birch", "jungle", "acacia", "mangrove",
         "cherry", "bamboo", "crimson", "warped")
COLOURS = ("light_blue", "light_gray", "white", "orange", "magenta", "yellow", "lime", "pink",
           "gray", "cyan", "purple", "blue", "brown", "green", "red", "black")
NATURAL = {"grass_block", "dirt", "coarse_dirt", "rooted_dirt", "podzol", "mycelium", "stone", "sand",
           "red_sand", "gravel", "clay", "water", "lava", "bedrock", "snow", "ice", "dirt_path",
           "grass_path", "farmland", "netherrack", "end_stone", "andesite", "diorite", "granite",
           "deepslate", "tuff", "short_grass", "grass", "tall_grass", "fern", "large_fern"}
LIGHTS = {"lantern": "lantern", "soul_lantern": "lantern", "torch": "torch", "wall_torch": "torch",
          "soul_torch": "torch", "soul_wall_torch": "torch", "redstone_torch": "torch",
          "glowstone": "glowstone", "sea_lantern": "glowstone", "redstone_lamp": "glowstone",
          "jack_o_lantern": "glowstone", "shroomlight": "glowstone", "froglight": "glowstone",
          "lit_redstone_lamp": "glowstone"}
DECOR = ("bed", "chest", "crafting_table", "furnace", "smoker", "carpet", "flower_pot", "potted_",
         "painting", "item_frame", "sign", "banner", "cauldron", "anvil", "brewing_stand",
         "enchanting_table", "jukebox", "note_block", "lever", "button", "pressure_plate", "rail",
         "redstone", "repeater", "comparator", "ladder", "vine", "cobweb", "tripwire", "trapdoor",
         "iron_bars", "skull", "head", "candle", "cake", "dispenser", "dropper", "hopper", "piston",
         "observer", "tnt", "barrel", "lectern", "loom", "grindstone", "stonecutter", "composter",
         "bell", "beacon", "end_rod", "flower", "poppy", "dandelion", "tulip", "orchid", "allium",
         "bluet", "daisy", "cornflower", "lily", "rose", "sapling", "mushroom", "dead_bush",
         "sugar_cane", "wheat", "carrots", "potatoes", "beetroots", "pumpkin_stem", "melon_stem",
         "seagrass", "kelp", "fire", "portal", "spawner", "bubble_column", "piston_head", "web")
SEE_THROUGH = ("glass",)


# ---------------------------------------------------------------- block names -> materials
def base(name):
    n = str(name).split("[")[0]
    return n.split(":", 1)[1] if ":" in n else n


def states(name):
    m = re.search(r"\[(.*)\]", str(name))
    return dict(kv.split("=", 1) for kv in m.group(1).split(",") if "=" in kv) if m else {}


def wood_of(n):
    return next((w for w in WOODS if n.startswith(w + "_") or n == w), None)


def full_block(n):
    """Base material of a stair/slab/wall/fence/door name, or the name itself."""
    legacy = {"planks": "oak_planks", "log": "oak_log", "log2": "acacia_log", "wool": "white_wool",
              "leaves": "oak_leaves", "leaves2": "acacia_leaves", "stained_hardened_clay": "terracotta",
              "hardened_clay": "terracotta", "stonebrick": "stone_bricks", "brick_block": "bricks",
              "double_stone_slab": "smooth_stone", "stained_glass": "glass", "stained_glass_pane": "glass",
              "glass_pane": "glass", "wooden_door": "oak_door", "fence": "oak_fence",
              "quartz_block": "quartz_block", "concrete": "white_concrete", "lit_pumpkin": "jack_o_lantern"}
    n = legacy.get(n, n)
    if n.startswith("infested_"):                     # looks exactly like the normal block
        n = n[len("infested_"):]
        n = {"cobblestone": "cobblestone", "chiseled_stone_bricks": "stone_bricks"}.get(n, n)
    if n.endswith("_stained_glass") or n.endswith("_stained_glass_pane") or n.endswith("glass_pane"):
        return "glass"
    for suf in ("_stairs", "_slab", "_wall", "_fence_gate", "_fence", "_door", "_wood", "_hyphae"):
        if n.endswith(suf):
            stem = n[: -len(suf)]
            if suf in ("_wood", "_hyphae"):
                return stem + ("_log" if suf == "_wood" else "_stem")
            w = wood_of(stem + "_")
            if w and stem == w:
                return w + "_planks"
            for cand in (stem, stem + "s", stem + "_block"):
                if cand in KNOWN_FULL:
                    return cand
            return stem
    return n


KNOWN_FULL = {"stone_bricks", "bricks", "nether_bricks", "red_nether_bricks", "mud_bricks",
              "deepslate_bricks", "deepslate_tiles", "polished_blackstone_bricks", "end_stone_bricks",
              "prismarine_bricks", "quartz_block", "purpur_block", "cobblestone", "mossy_cobblestone",
              "mossy_stone_bricks", "sandstone", "red_sandstone", "smooth_stone", "stone",
              "smooth_sandstone", "smooth_quartz", "cobbled_deepslate", "blackstone", "andesite",
              "polished_andesite", "diorite", "polished_diorite", "granite", "polished_granite",
              "tuff_bricks", "prismarine", "dark_prismarine", "cut_copper", "mud_bricks"}


def classify(name):
    """-> (kind, material) with kind in solid/stair/slab/door/light/fence/glass/decor/air."""
    n = base(name)
    if n in ("air", "cave_air", "void_air", ""):
        return "air", None
    if n in LIGHTS or n.endswith("froglight"):
        return "light", LIGHTS.get(n, "glowstone")
    if n.endswith("_door") or n == "wooden_door" or n == "iron_door":
        return "door", full_block(n if n != "iron_door" else "oak_door")
    if n.endswith("_fence") or n.endswith("_fence_gate") or n.endswith("_wall") or n == "fence":
        return "fence", full_block(n)
    if any(d in n for d in DECOR) and not n.endswith("_block"):
        return "decor", None
    if "glass" in n:
        return "glass", "glass"
    if n.endswith("_stairs"):
        return "stair", full_block(n)
    if n.endswith("_slab") or n in ("stone_slab", "wooden_slab", "stone_slab2"):
        return "slab", full_block(n if not n.startswith("wooden") else "oak_slab")
    return "solid", full_block(n)


def nearest(mat, palette, order):
    """Map any material to a palette entry by family, then by overall frequency."""
    if mat in palette:
        return mat
    w = wood_of(mat)
    if w:
        for cand in (w + "_planks", w + "_log"):
            if cand in palette:
                return cand
        woods = [p for p in order if wood_of(p) and p.endswith("planks")]
        if woods:
            return woods[0]
    col = next((c for c in COLOURS if mat.startswith(c + "_")), None)
    if col:
        same = [p for p in order if p.startswith(col + "_")]
        fam = mat[len(col) + 1:]
        fams = [p for p in order if p.endswith(fam)]
        if same or fams:
            return (same or fams)[0]
    for key in ("leaves", "log", "brick", "cobble", "deepslate", "blackstone", "sandstone", "quartz",
                "stone", "terracotta", "concrete", "wool", "prismarine", "purpur", "copper", "planks"):
        if key in mat:
            hits = [p for p in order if key in p]
            if hits:
                return hits[0]
    return order[0]


# ---------------------------------------------------------------- loading + clean-up
def load(path):
    with np.load(path, allow_pickle=False) as z:
        return z["blocks"], [str(v) for v in z["vocab"]]


def outside_air(solid):
    """Air cells reachable from outside the bounding box (6-connected)."""
    pad = np.pad(~solid, 1, constant_values=True)
    out = np.zeros_like(pad)
    out[0, :, :] = out[-1, :, :] = out[:, 0, :] = out[:, -1, :] = out[:, :, 0] = out[:, :, -1] = True
    out &= pad
    while True:
        grow = out.copy()
        grow[1:] |= out[:-1]; grow[:-1] |= out[1:]
        grow[:, 1:] |= out[:, :-1]; grow[:, :-1] |= out[:, 1:]
        grow[:, :, 1:] |= out[:, :, :-1]; grow[:, :, :-1] |= out[:, :, 1:]
        grow &= pad
        if grow.sum() == out.sum():
            return out[1:-1, 1:-1, 1:-1]
        out = grow


def visible(grid):
    """Non-air cells touching outside air: what you see walking around the build."""
    solid = grid != 0
    air = outside_air(solid)
    p = np.pad(air, 1)
    touch = (p[2:, 1:-1, 1:-1] | p[:-2, 1:-1, 1:-1] | p[1:-1, 2:, 1:-1] | p[1:-1, :-2, 1:-1]
             | p[1:-1, 1:-1, 2:] | p[1:-1, 1:-1, :-2])
    return solid & touch


def strip_terrain(natural):
    """Natural blocks connected to the sides or bottom of the build area."""
    flood = np.zeros_like(natural)
    flood[0], flood[-1], flood[:, 0], flood[:, :, 0], flood[:, :, -1] = (
        natural[0], natural[-1], natural[:, 0], natural[:, :, 0], natural[:, :, -1])
    while True:
        g = flood.copy()
        g[1:] |= flood[:-1]; g[:-1] |= flood[1:]
        g[:, 1:] |= flood[:, :-1]; g[:, :-1] |= flood[:, 1:]
        g[:, :, 1:] |= flood[:, :, :-1]; g[:, :, :-1] |= flood[:, :, 1:]
        g &= natural
        if g.sum() == flood.sum():
            return flood
        flood = g


def trim_box(mask):
    idx = np.argwhere(mask)
    if not len(idx):
        return None
    return idx.min(0), idx.max(0) + 1


# ---------------------------------------------------------------- shape finding
def largest_rect(mask):
    """Largest all-True rectangle in a 2D mask -> (area, r0, r1, c0, c1) inclusive."""
    rows, cols = mask.shape
    h = np.zeros(cols, int)
    best = (0, 0, 0, 0, 0)
    for r in range(rows):
        h = np.where(mask[r], h + 1, 0)
        stack = []
        for c in range(cols + 1):
            cur = h[c] if c < cols else 0
            start = c
            while stack and stack[-1][1] >= cur:
                s, hh = stack.pop()
                area = hh * (c - s)
                if area > best[0]:
                    best = (area, r - hh + 1, r, s, c - 1)
                start = s
            stack.append((start, cur))
    return best


def rects(mask):
    m = mask.copy()
    out = []
    while m.any():
        area, r0, r1, c0, c1 = largest_rect(m)
        out.append((r0, r1, c0, c1))
        m[r0:r1 + 1, c0:c1 + 1] = False
    return out


def boxes_for(mask):
    """Cover a 3D [x,y,z] mask with boxes: rectangles per layer, merged upwards."""
    open_, done = {}, []
    for y in range(mask.shape[1]):
        cur = {}
        for x0, x1, z0, z1 in rects(mask[:, y, :]):
            key = (x0, x1, z0, z1)
            cur[key] = open_.pop(key, y)
        for (x0, x1, z0, z1), y0 in open_.items():
            done.append((x0, y0, z0, x1, y - 1, z1))
        open_ = cur
    for (x0, x1, z0, z1), y0 in open_.items():
        done.append((x0, y0, z0, x1, mask.shape[1] - 1, z1))
    return done


def find_shells(boxes):
    """Replace 4 thin wall boxes forming a ring with one SHELL (over the heights they share);
    any extra height of a wall stays as a box. boxes: (x0,y0,z0,x1,y1,z1)."""
    boxes = list(boxes)
    xs = [b for b in boxes if b[2] == b[5]]          # 1 thick in z, runs along x
    zs = [b for b in boxes if b[0] == b[3]]          # 1 thick in x, runs along z
    cands = set()
    for strips, along_x in ((xs, True), (zs, False)):
        for i, a in enumerate(strips):
            for c in strips[i + 1:]:
                if min(a[4], c[4]) - max(a[1], c[1]) < 1:
                    continue
                for e in (0, 1):
                    if along_x and (a[0], a[3]) == (c[0], c[3]):
                        cands.add((a[0] - e, a[3] + e, min(a[2], c[2]), max(a[2], c[2]), max(a[1], c[1]), min(a[4], c[4])))
                    if not along_x and (a[2], a[5]) == (c[2], c[5]):
                        cands.add((min(a[0], c[0]), max(a[0], c[0]), a[2] - e, a[5] + e, max(a[1], c[1]), min(a[4], c[4])))
    shells, used = [], set()
    for x0, x1, z0, z1, ya, yb in sorted(cands, key=lambda r: -(r[1] - r[0]) * (r[3] - r[2]) * (r[5] - r[4] + 1)):
        if x1 - x0 < 2 or z1 - z0 < 2:
            continue
        free = [b for b in boxes if b not in used and b[1] <= yb and b[4] >= ya and
                ((b[0] == b[3] and b[0] in (x0, x1) and z0 <= b[2] and b[5] <= z1) or
                 (b[2] == b[5] and b[2] in (z0, z1) and x0 <= b[0] and b[3] <= x1))]
        ring = [(x, z) for x in range(x0, x1 + 1) for z in (z0, z1)] + \
               [(x, z) for z in range(z0 + 1, z1) for x in (x0, x1)]
        parts, lo, hi = set(), ya, yb
        for (x, z) in ring:
            b = next((b for b in free if b[0] <= x <= b[3] and b[2] <= z <= b[5]), None)
            if b is None:
                break
            parts.add(b); lo, hi = max(lo, b[1]), min(hi, b[4])
        else:
            if hi - lo >= 1:
                used |= parts
                shells.append((x0, lo, z0, x1, hi, z1))
                for b in parts:
                    if b[1] < lo:
                        boxes.append((b[0], b[1], b[2], b[3], lo - 1, b[5]))
                    if b[4] > hi:
                        boxes.append((b[0], hi + 1, b[2], b[3], b[4], b[5]))
    return shells, [b for b in boxes if b not in used]


def gable(x0, z0, x1, z1, y, axis):
    """Cells of a gable roof: list of (x, y, z, part) with part 'lo', 'hi' or 'ridge'."""
    cells, k = [], 0
    a0, a1 = (z0, z1) if axis == "X" else (x0, x1)
    while a0 + k <= a1 - k and y + k < H:
        lo, hi = a0 + k, a1 - k
        for t in range(x0, x1 + 1) if axis == "X" else range(z0, z1 + 1):
            for s, part in ((lo, "lo"), (hi, "hi")) if lo != hi else ((lo, "ridge"),):
                cells.append((t, y + k, s, part) if axis == "X" else (s, y + k, t, part))
        k += 1
    return cells


def gable_ends(x0, z0, x1, z1, y, axis):
    """Cells of the triangular end walls under a roof: (x, y, z) in the planes x=x0 and x=x1
    (axis X, triangle across z) or z=z0 and z=z1 (axis Z, triangle across x)."""
    cells, k = [], 0
    s0, s1 = (z0, z1) if axis == "X" else (x0, x1)
    ends = {x0, x1} if axis == "X" else {z0, z1}
    while s0 + k <= s1 - k and y + k < H:
        for e in ends:
            for s in range(s0 + k, s1 - k + 1):
                cells.append((e, y + k, s) if axis == "X" else (s, y + k, e))
        k += 1
    return cells


def runs(line):
    """Maximal runs of True in a 1D bool array -> [(start, end)] inclusive."""
    out, start = [], None
    for i, v in enumerate(list(line) + [False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            out.append((start, i - 1)); start = None
    return out


def inside(p, shape):
    return all(0 <= p[i] < shape[i] for i in range(3))


def find_block_roofs(M, ok, min_layers=2):
    """Gable roofs drawn with any block (stairs, slabs or full blocks).
    M: cells of one material still to explain; ok: cells that may be covered (M + windows).
    Seeds are pairs of same-length rows at the same height; a seed is a roof when the rows
    step inwards by one per layer (>=85% of the roof surface present) and the outside of each
    step is open (so walls and solid boxes are not mistaken for roofs).
    -> list of (x0, z0, x1, z1, y, axis, cells)"""
    found = []
    for axis in ("X", "Z"):
        rows = {}
        for y in range(M.shape[1]):
            for s in range(M.shape[2] if axis == "X" else M.shape[0]):
                line = M[:, y, s] if axis == "X" else M[s, y, :]
                for t0, t1 in runs(line):
                    if t1 - t0 >= 1:
                        rows.setdefault((y, t0, t1), []).append(s)
        for (y, t0, t1), ss in rows.items():
            for i, sa in enumerate(ss):
                for sb in ss[i + 1:]:
                    if sb - sa < 2:
                        continue
                    x0, x1, z0, z1 = (t0, t1, sa, sb) if axis == "X" else (sa, sb, t0, t1)
                    want = [(x, yy, z) for x, yy, z, _ in gable(x0, z0, x1, z1, y, axis)]
                    want = [p for p in want if inside(p, M.shape)]
                    layers = len({p[1] for p in want})
                    if layers < min_layers or layers < (sb - sa) // 2:
                        continue
                    cov = sum(ok[p] for p in want) / len(want)
                    if cov < 0.85:
                        continue
                    # outside of every step (one out, same height) must be mostly open
                    outer, k = [], 1
                    while sa + k <= sb - k and y + k < M.shape[1]:
                        for t in range(t0, t1 + 1):
                            for s in (sa + k - 1, sb - k + 1):
                                outer.append((t, y + k, s) if axis == "X" else (s, y + k, t))
                        k += 1
                    if outer and sum(M[p] for p in outer) / len(outer) > 0.3:
                        continue
                    found.append((len(want), x0, z0, x1, z1, y, axis, want))
    found.sort(key=lambda f: -f[0])
    taken, out = np.zeros_like(M), []
    for n, x0, z0, x1, z1, y, axis, want in found:
        if sum(taken[p] for p in want) > 0.2 * n:
            continue
        for p in want:
            taken[p] = True
        out.append((x0, z0, x1, z1, y, axis, want))
    return out


def find_gable_ends(M, ok):
    """Triangular walls (a gable end under a roof): a row with each layer above one shorter at
    both ends, at least 3 layers, >=85% present, open just outside the slope.
    Two matching triangles in parallel planes become one GABLE.
    -> list of (x0, z0, x1, z1, y, axis, cells)"""
    tris = []
    for axis in ("X", "Z"):                       # axis X: planes x = c, triangle across z
        for c in range(M.shape[0] if axis == "X" else M.shape[2]):
            plane = M[c] if axis == "X" else M[:, :, c]          # [y, s] for X, [x?]..
            if axis == "Z":
                plane = M[:, :, c].T                              # [y, x]
            for y in range(plane.shape[0]):
                for s0, s1 in runs(plane[y]):
                    if s1 - s0 < 4:
                        continue
                    cells, outer, k = [], [], 0
                    while s0 + k <= s1 - k and y + k < plane.shape[0]:
                        cells += [(y + k, s) for s in range(s0 + k, s1 - k + 1)]
                        if k:
                            outer += [(y + k, s0 + k - 1), (y + k, s1 - k + 1)]
                        k += 1
                    if k < 3:
                        continue
                    if y + k < plane.shape[0]:
                        outer.append((y + k, (s0 + s1) // 2))
                    to3 = (lambda yy, s: (c, yy, s)) if axis == "X" else (lambda yy, s: (s, yy, c))
                    cells3 = [to3(*p) for p in cells]
                    if sum(ok[p] for p in cells3) / len(cells3) < 0.85:
                        continue
                    if sum(M[to3(*p)] for p in outer) / len(outer) > 0.25:
                        continue
                    tris.append((len(cells3), axis, c, s0, s1, y, cells3))
    tris.sort(key=lambda t: -t[0])
    taken, chosen = np.zeros_like(M), []
    for t in tris:
        if any(taken[p] for p in t[6]):
            continue
        for p in t[6]:
            taken[p] = True
        chosen.append(t)
    out, used = [], set()
    for i, (n, axis, c, s0, s1, y, cells) in enumerate(chosen):
        if i in used:
            continue
        mate = next((j for j, o in enumerate(chosen) if j > i and j not in used and
                     (o[1], o[3], o[4], o[5]) == (axis, s0, s1, y)), None)
        e0, e1, cells = c, c, list(cells)
        if mate is not None:
            used.add(mate); e1 = chosen[mate][2]; cells += chosen[mate][6]
            e0, e1 = min(e0, e1), max(e0, e1)
        used.add(i)
        x0, x1, z0, z1 = (e0, e1, s0, s1) if axis == "X" else (s0, s1, e0, e1)
        out.append((x0, z0, x1, z1, y, axis, cells))
    return out


def components(mask):
    seen = np.zeros_like(mask)
    out = []
    for start in map(tuple, np.argwhere(mask)):
        if seen[start]:
            continue
        comp, q = [], deque([start])
        seen[start] = True
        while q:
            p = q.popleft()
            comp.append(p)
            for d in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1),
                      (1, 1, 0), (-1, 1, 0), (0, 1, 1), (0, 1, -1), (1, -1, 0), (-1, -1, 0), (0, -1, 1), (0, -1, -1)):
                n = (p[0] + d[0], p[1] + d[1], p[2] + d[2])
                if all(0 <= n[i] < mask.shape[i] for i in range(3)) and mask[n] and not seen[n]:
                    seen[n] = True
                    q.append(n)
        out.append(comp)
    return out


# ---------------------------------------------------------------- rendering (tokens -> grid)
def render(shapes, shape_xyz, mat_id, door_id, light_id, fence_id):
    g = np.zeros(shape_xyz, np.int16)
    clip = lambda a, b, n: (max(a, 0), min(b, n - 1))
    for s in shapes:
        op = s[0]
        if op == "BOX":
            _, x0, y0, z0, x1, y1, z1, m = s
            g[x0:x1 + 1, y0:y1 + 1, z0:z1 + 1] = mat_id[m]
        elif op == "SHELL":
            _, x0, y0, z0, x1, y1, z1, m = s
            v = mat_id[m]
            g[x0:x1 + 1, y0:y1 + 1, z0] = v; g[x0:x1 + 1, y0:y1 + 1, z1] = v
            g[x0, y0:y1 + 1, z0:z1 + 1] = v; g[x1, y0:y1 + 1, z0:z1 + 1] = v
        elif op == "ROOF":
            _, x0, z0, x1, z1, y, axis, m = s
            for x, yy, z, _p in gable(x0, z0, x1, z1, y, axis):
                if x < shape_xyz[0] and yy < shape_xyz[1] and z < shape_xyz[2]:
                    g[x, yy, z] = mat_id[m]
        elif op == "GABLE":
            _, x0, z0, x1, z1, y, axis, m = s
            for x, yy, z in gable_ends(x0, z0, x1, z1, y, axis):
                if x < shape_xyz[0] and yy < shape_xyz[1] and z < shape_xyz[2]:
                    g[x, yy, z] = mat_id[m]
        elif op == "BLOCK":
            _, x, y, z, m = s
            g[x, y, z] = mat_id[m]
        elif op == "DOOR":
            _, x, y, z, _f, _m = s
            g[x, y:min(y + 2, shape_xyz[1]), z] = door_id
        elif op == "LIGHT":
            _, x, y, z, _k = s
            g[x, y, z] = light_id
        elif op == "FENCE":
            _, x0, z0, x1, z1, y, _m = s
            g[x0:x1 + 1, y, z0:z1 + 1] = fence_id
    return g


def score(orig, recon):
    """F1 of visible cells that match in place and material."""
    vo, vr = visible(orig), visible(recon)
    hits = (vo & vr & (orig == recon)).sum()
    if not vo.sum() or not vr.sum():
        return 0.0
    p, r = hits / vr.sum(), hits / vo.sum()
    return float(2 * p * r / (p + r)) if p + r else 0.0


def volume(s):
    op = s[0]
    if op in ("BOX", "SHELL"):
        return (s[4] - s[1] + 1) * (s[5] - s[2] + 1) * (s[6] - s[3] + 1)
    if op in ("ROOF", "GABLE"):
        return (s[3] - s[1] + 1) * (s[4] - s[2] + 1)
    if op == "FENCE":
        return max(s[3] - s[1], s[4] - s[2]) + 1
    return 1


# ---------------------------------------------------------------- merging
def sort_structural(shapes):
    """Bottom-up; at the same height bigger shapes first, so smaller ones paint over them."""
    def y0(s):
        return s[5] if s[0] in ("ROOF", "GABLE") else s[2]
    return sorted(shapes, key=lambda s: (y0(s), -volume(s)))


def merge_boxes(boxes, others, detail, target, before, draw, absorb=2):
    """Greedily join two boxes into their bounding box when that box covers no empty cell
    (only cells of its material, windows/doors, or pieces drawn over it later) and the drawn
    build does not change at all. Same-material boxes first; then a tiny box (<= `absorb`
    cells, e.g. one odd accent block) may be swallowed by a much bigger neighbour of another
    material, which changes only those few cells. `before` is updated in place."""
    boxes = list(boxes)
    mat_val = {}
    for b in boxes:
        mat_val.setdefault(b[7], int(target[b[1], b[2], b[3]]) if target[b[1], b[2], b[3]] < 100 else None)
    for absorbing in (False, True):
        changed = True
        while changed:
            changed = False
            boxes.sort(key=volume)
            for i in range(len(boxes)):
                a = boxes[i]
                if absorbing and volume(a) > absorb:
                    break
                cands = []
                for j, b in enumerate(boxes):
                    if j == i or (b[7] != a[7]) != absorbing:
                        continue
                    if absorbing and volume(b) < 4 * volume(a):
                        continue
                    lo = [min(a[k], b[k]) for k in (1, 2, 3)]
                    hi = [max(a[k], b[k]) for k in (4, 5, 6)]
                    # must touch or nearly touch (gap of at most 2) on every axis
                    if any(max(a[k], b[k]) - min(a[k + 3], b[k + 3]) > 3 for k in (1, 2, 3)):
                        continue
                    region = target[lo[0]:hi[0] + 1, lo[1]:hi[1] + 1, lo[2]:hi[2] + 1]
                    if (region == 0).any():
                        continue
                    cands.append((region.size, j, lo, hi, b[7]))
                for _, j, lo, hi, name in sorted(cands):
                    m = ("BOX", *lo, *hi, name)
                    trial = [b for k, b in enumerate(boxes) if k not in (i, j)] + [m]
                    after = draw(others + trial)
                    sl = np.s_[lo[0]:hi[0] + 1, lo[1]:hi[1] + 1, lo[2]:hi[2] + 1]
                    want = before[sl].copy()
                    if absorbing:
                        v = mat_val.get(name)
                        if v is None:
                            continue
                        al = np.s_[a[1] - lo[0]:a[4] - lo[0] + 1, a[2] - lo[1]:a[5] - lo[1] + 1,
                                   a[3] - lo[2]:a[6] - lo[2] + 1]
                        if (want[al] != mat_val.get(a[7], -1)).any():
                            continue             # tiny box is (partly) painted over anyway: skip
                        want[al] = v
                    if np.array_equal(after[sl], want):
                        boxes = trial
                        before[sl] = want
                        changed = True
                        break
                if changed:
                    break
    return boxes


def shells_where_safe(others, boxes, before, draw):
    """Rings of 4 thin walls of one material -> SHELL, kept only if the drawing is unchanged."""
    out = list(boxes)
    for name in sorted({b[7] for b in boxes}):
        mine = [tuple(b[1:7]) for b in out if b[0] == "BOX" and b[7] == name]
        shells, left = find_shells(mine)
        if not shells:
            continue
        trial = [b for b in out if not (b[0] == "BOX" and b[7] == name)] + \
                [("SHELL", *s, name) for s in shells] + [("BOX", *b, name) for b in left]
        if np.array_equal(draw(others + trial), before):
            out = trial
    return others + out


# ---------------------------------------------------------------- one build
def convert(path, palette, order):
    blocks, vocab = load(path)
    info = [classify(v) for v in vocab]
    kind = np.array([k for k, _ in info])[blocks]
    mats = [m for _, m in info]

    # 1. terrain off, furniture off, fit check
    natural = np.isin(blocks, [i for i, v in enumerate(vocab) if base(v) in NATURAL])
    keep = ~strip_terrain(natural) & (kind != "air") & (kind != "decor")
    bb = trim_box(keep)
    if bb is None:
        return {"status": "empty"}
    (a, b) = bb
    blocks, kind, keep = (arr[a[0]:b[0], a[1]:b[1], a[2]:b[2]] for arr in (blocks, kind, keep))
    X, Y, Z = blocks.shape
    if X > W or Z > W or Y > H:
        return {"status": "too_big", "size": [X, Y, Z]}

    # 2. target grid in palette ids (1..32), specials for door / light / fence
    pal_id = {m: i + 1 for i, m in enumerate(palette)}
    door_id, light_id, fence_id = 100, 101, 102
    vmat = np.zeros(len(vocab), np.int16)
    for i, (k, m) in enumerate(info):
        if k in ("solid", "stair", "slab", "glass"):
            vmat[i] = pal_id[nearest(m, palette, order)]
    target = np.where(keep, vmat[blocks], 0)
    target[keep & (kind == "door")] = door_id
    target[keep & (kind == "light")] = light_id
    target[keep & (kind == "fence")] = fence_id

    shapes = []
    rest = keep & np.isin(kind, ("solid", "stair", "slab", "glass"))

    # 3. roofs: stair/slab clusters shaped like a gable
    roofy = rest & np.isin(kind, ("stair", "slab"))
    for comp in components(roofy):
        if len(comp) < 6:
            continue
        c = np.array(comp)
        (x0, y0, z0), (x1, y1, z1) = c.min(0), c.max(0)
        cells = {tuple(p) for p in comp}
        m = Counter(int(target[p]) for p in comp).most_common(1)[0][0]
        best = None
        for axis in ("X", "Z"):
            want = {(x, y, z) for x, y, z, _ in gable(x0, z0, x1, z1, y0, axis)}
            iou = len(want & cells) / len(want | cells)
            if not best or iou > best[0]:
                best = (iou, axis, want)
        if best[0] >= 0.6:
            shapes.append(("ROOF", int(x0), int(z0), int(x1), int(z1), int(y0), best[1], palette[m - 1]))
            for p in cells & best[2]:
                rest[p] = False

    see = keep & ((kind == "glass") | (kind == "door"))

    # 3b. more roofs (any block, also several roofs touching), then gable-end triangles
    for finder, op in ((find_block_roofs, "ROOF"), (find_gable_ends, "GABLE")):
        for mid in np.unique(target[rest & (kind != "glass")]):
            if mid == 0 or mid >= 100:
                continue
            M = rest & (target == mid) & (kind != "glass")
            if M.sum() < 6:
                continue
            for x0, z0, x1, z1, y, axis, cells in finder(M, M | see):
                shapes.append((op, int(x0), int(z0), int(x1), int(z1), int(y), axis, palette[mid - 1]))
                for p in cells:
                    if M[p]:
                        rest[p] = False

    # 4. boxes per material; windows/doors inside a wall count as wall (punched out later)
    boxes = []
    for mid in np.unique(target[rest & (kind != "glass")]):
        if mid == 0 or mid >= 100:
            continue
        mask = rest & (target == mid) & (kind != "glass")
        fill = mask.copy()
        for p in map(tuple, np.argwhere(see)):
            for ax in range(3):
                hit = []
                for step in (1, -1):
                    q = list(p)
                    while True:
                        q[ax] += step
                        if not 0 <= q[ax] < blocks.shape[ax]:
                            hit.append(False); break
                        if see[tuple(q)]:
                            continue
                        hit.append(bool(mask[tuple(q)])); break
                if all(hit):
                    fill[p] = True
                    break
        boxes += [("BOX", *b, palette[mid - 1]) for b in boxes_for(fill)]

    # 5. windows (glass), then doors, fences, lights
    detail = []
    gmask = rest & (kind == "glass")
    for x0, y0, z0, x1, y1, z1 in boxes_for(gmask):
        detail.append(("BLOCK", x0, y0, z0, "glass") if (x0, y0, z0) == (x1, y1, z1)
                      else ("BOX", x0, y0, z0, x1, y1, z1, "glass"))
    for p in map(tuple, np.argwhere(target == door_id)):
        if p[1] > 0 and target[p[0], p[1] - 1, p[2]] == door_id:
            continue                                         # upper half
        st = states(vocab[blocks[p]])
        f = {"north": "N", "east": "E", "south": "S", "west": "W"}.get(st.get("facing"), "N")
        m = nearest(mats[blocks[p]] or "oak_planks", palette, order)
        detail.append(("DOOR", *map(int, p), f, m))
    fm = target == fence_id
    for y in range(Y):
        layer = fm[:, y, :]
        for x0, x1, z0, z1 in rects(layer):
            m = nearest(mats[blocks[x0, y, z0]] or "oak_planks", palette, order)
            # FENCE draws a straight line; split wide rects into lines along their long side
            if x1 - x0 >= z1 - z0:
                for z in range(z0, z1 + 1):
                    detail.append(("FENCE", x0, z, x1, z, y, m))
            else:
                for x in range(x0, x1 + 1):
                    detail.append(("FENCE", x, z0, x, z1, y, m))
    for p in map(tuple, np.argwhere(target == light_id)):
        detail.append(("LIGHT", *map(int, p), mats[blocks[p]] or "lantern"))
    detail.sort(key=lambda s: ["BOX", "BLOCK", "DOOR", "FENCE", "LIGHT"].index(s[0]))

    # 6. merge boxes that belong together (a wall, a floor) into one bigger box drawn first, with the
    #    pieces of other materials drawn over it afterwards; then rings of 4 walls -> SHELL.
    #    Both steps are only kept where the drawn result stays exactly the same.
    mat_id = {m: pal_id[m] for m in palette}
    draw = lambda sh: render(sort_structural(sh) + detail, blocks.shape, mat_id, door_id, light_id, fence_id)
    before = draw(shapes + boxes)
    boxes = merge_boxes(boxes, shapes, detail, target, before, draw)
    structural = shells_where_safe(shapes, boxes, before, draw)
    structural = sort_structural([("BLOCK", s[1], s[2], s[3], s[7]) if s[0] == "BOX" and s[1:4] == s[4:7] else s
                                  for s in structural])

    # 7. fit the budget: drop smallest shapes (never doors) until it fits
    seq = structural + detail
    cost = sum(OP_COST[s[0]] for s in seq)
    full_shapes, full_tokens, dropped = len(seq), cost, 0
    if cost > BUDGET:
        ranked = sorted((s for s in seq if s[0] != "DOOR"), key=volume)
        gone = set()
        for s in ranked:
            if cost <= BUDGET:
                break
            gone.add(id(s)); cost -= OP_COST[s[0]]; dropped += 1
        seq = [s for s in seq if id(s) not in gone]

    recon = render(seq, blocks.shape, mat_id, door_id, light_id, fence_id)
    seq = [tuple(int(v) if isinstance(v, (np.integer,)) else v for v in s) for s in seq]
    return {"status": "ok", "size": [X, Y, Z], "shapes": len(seq), "tokens": cost, "dropped": dropped,
            "full_shapes": full_shapes, "full_tokens": full_tokens,
            "match": round(score(target, recon), 3), "seq": seq,
            "_target": target, "_recon": recon}


# ---------------------------------------------------------------- previews
def stairs_of(m):
    w = wood_of(m)
    if w and m.endswith("_planks"):
        return w + "_stairs"
    special = {"stone_bricks": "stone_brick_stairs", "bricks": "brick_stairs", "quartz_block": "quartz_stairs",
               "purpur_block": "purpur_stairs", "nether_bricks": "nether_brick_stairs",
               "mossy_stone_bricks": "mossy_stone_brick_stairs", "deepslate_bricks": "deepslate_brick_stairs",
               "deepslate_tiles": "deepslate_tile_stairs", "mud_bricks": "mud_brick_stairs",
               "polished_blackstone_bricks": "polished_blackstone_brick_stairs",
               "prismarine_bricks": "prismarine_brick_stairs", "end_stone_bricks": "end_stone_brick_stairs"}
    if m in special:
        return special[m]
    if m in ("cobblestone", "mossy_cobblestone", "stone", "sandstone", "red_sandstone", "andesite",
             "diorite", "granite", "blackstone", "cobbled_deepslate", "smooth_sandstone", "smooth_quartz",
             "prismarine", "dark_prismarine", "polished_andesite", "polished_diorite", "polished_granite"):
        return m + "_stairs"
    return None


def preview_blocks(seq, size):
    """Draw a token sequence with real block names, for a .schem preview."""
    names = ["minecraft:air"]
    ids = {}
    def nid(n):
        n = "minecraft:" + n
        if n not in ids:
            ids[n] = len(names); names.append(n)
        return ids[n]
    g = np.zeros(size, np.uint16)
    face = {"N": "north", "E": "east", "S": "south", "W": "west"}
    for s in seq:
        op = s[0]
        if op in ("BOX", "SHELL"):
            _, x0, y0, z0, x1, y1, z1, m = s
            v = nid(m)
            if op == "BOX":
                g[x0:x1 + 1, y0:y1 + 1, z0:z1 + 1] = v
            else:
                g[x0:x1 + 1, y0:y1 + 1, z0] = v; g[x0:x1 + 1, y0:y1 + 1, z1] = v
                g[x0, y0:y1 + 1, z0:z1 + 1] = v; g[x1, y0:y1 + 1, z0:z1 + 1] = v
        elif op == "ROOF":
            _, x0, z0, x1, z1, y, axis, m = s
            st = stairs_of(m)
            for x, yy, z, part in gable(x0, z0, x1, z1, y, axis):
                if x >= size[0] or yy >= size[1] or z >= size[2]:
                    continue
                if not st or part == "ridge":
                    g[x, yy, z] = nid(m)
                else:
                    f = {("X", "lo"): "south", ("X", "hi"): "north", ("Z", "lo"): "east", ("Z", "hi"): "west"}[(axis, part)]
                    g[x, yy, z] = nid(f"{st}[facing={f}]")
        elif op == "GABLE":
            _, x0, z0, x1, z1, y, axis, m = s
            for x, yy, z in gable_ends(x0, z0, x1, z1, y, axis):
                if x < size[0] and yy < size[1] and z < size[2]:
                    g[x, yy, z] = nid(m)
        elif op == "BLOCK":
            _, x, y, z, m = s
            g[x, y, z] = nid(m)
        elif op == "DOOR":
            _, x, y, z, f, m = s
            w = wood_of(m) or "oak"
            g[x, y, z] = nid(f"{w}_door[facing={face[f]},half=lower]")
            if y + 1 < size[1]:
                g[x, y + 1, z] = nid(f"{w}_door[facing={face[f]},half=upper]")
        elif op == "LIGHT":
            _, x, y, z, k = s
            g[x, y, z] = nid({"lantern": "lantern", "torch": "torch"}.get(k, "glowstone"))
        elif op == "FENCE":
            _, x0, z0, x1, z1, y, m = s
            w = wood_of(m)
            g[x0:x1 + 1, y, z0:z1 + 1] = nid(f"{w}_fence" if w else ("cobblestone_wall" if "cobble" in m else "oak_fence"))
    return g, names


# ---------------------------------------------------------------- palette
def count_materials(path):
    blocks, vocab = load(path)
    ids, n = np.unique(blocks, return_counts=True)
    c = Counter()
    for i, k in zip(ids, n):
        kind, m = classify(vocab[i])
        if kind in ("solid", "stair", "slab") and base(vocab[i]) not in NATURAL:
            c[m] += int(k)
    return c


def make_palette(files, workers):
    total = Counter()
    with Pool(workers) as pool:
        for c in pool.imap_unordered(count_materials, files, chunksize=16):
            total.update(c)
    order = [m for m, _ in total.most_common()]
    pal = ["glass"] + [m for m in order if m != "glass"][:PALETTE_SIZE - 2] + ["air"]
    return pal, total


# ---------------------------------------------------------------- main
def work(args):
    path, palette, order = args
    try:
        r = convert(path, palette, order)
    except Exception as e:
        r = {"status": f"error: {type(e).__name__}: {e}"}
    r.pop("_target", None); r.pop("_recon", None)
    return str(path), r


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default="training_data")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--previews", type=int, default=20)
    ap.add_argument("--preview-dir", default="test_converter_schem1")
    ap.add_argument("--remake-palette", action="store_true")
    a = ap.parse_args()

    data = Path(a.data)
    index = [json.loads(l) for l in (data / "index.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    if a.limit:
        index = random.Random(0).sample(index, min(a.limit, len(index)))
    files = [data / r["file"] for r in index]

    pal_path = data / "palette.json"
    if a.remake_palette or not pal_path.exists():
        print("Counting materials for the palette...")
        all_files = [data / json.loads(l)["file"] for l in (data / "index.jsonl").read_text().splitlines() if l.strip()]
        palette, total = make_palette(all_files, a.workers)
        pal_path.write_text(json.dumps({"palette": palette, "counts": dict(total.most_common(80))}, indent=1))
        print("Palette:", ", ".join(palette), "\n")
    pal = json.loads(pal_path.read_text())
    palette, order = pal["palette"], [m for m in pal["counts"] if m in pal["palette"]] + ["air"]
    order = [m for m in order if m != "air"] or palette

    results = {}
    with Pool(a.workers) as pool:
        for k, (p, r) in enumerate(pool.imap_unordered(work, [(f, palette, order) for f in files], chunksize=4), 1):
            results[p] = r
            w = 30
            print(f"\r[{'#' * (w * k // len(files))}{'.' * (w - w * k // len(files))}] {k}/{len(files)}", end="", flush=True)
    print()

    with open(data / "shapes.jsonl", "w", encoding="utf-8") as out:
        for r in index:
            res = results[str(data / r["file"])]
            row = {"file": r["file"], **{k: v for k, v in res.items() if k != "seq"}}
            if "seq" in res:
                row["tokens_list"] = [str(t) for s in res["seq"] for t in s]
            out.write(json.dumps(row) + "\n")

    ok = [r for r in results.values() if r["status"] == "ok"]
    st = Counter(r["status"] if not r["status"].startswith("error") else "error" for r in results.values())
    print(f"\n{len(results)} builds: " + ", ".join(f"{k} {v}" for k, v in st.most_common()))
    if ok:
        m = np.array([r["match"] for r in ok]); t = np.array([r["tokens"] for r in ok])
        print(f"match score: median {np.median(m):.2f}")
        for cut in (0.5, 0.6, 0.7, 0.8, 0.9):
            print(f"  >= {cut:.0%}: {int((m >= cut).sum()):5d} builds ({(m >= cut).mean():.0%})")
        print(f"tokens: median {int(np.median(t))}, {sum(r['dropped'] > 0 for r in ok)} builds had small shapes dropped to fit")
        print(f"shapes: median {int(np.median([r['shapes'] for r in ok]))} "
              f"(before dropping: median {int(np.median([r['full_shapes'] for r in ok]))} shapes, "
              f"{int(np.median([r['full_tokens'] for r in ok]))} tokens)")
    errs = [r["status"] for r in results.values() if r["status"].startswith("error")][:5]
    for e in errs:
        print("  ", e)

    if a.previews and ok:
        out = Path(a.preview_dir).expanduser()
        out.mkdir(parents=True, exist_ok=True)
        picks = random.Random(1).sample([p for p, r in results.items() if r["status"] == "ok"],
                                        min(a.previews, len(ok)))
        for p in picks:
            r = convert(Path(p), palette, order)
            stem = Path(p).stem.replace(".", "_")[:60]
            blocks, vocab = load(p)
            write_schem(blocks, vocab, out / f"{stem}_a_original.schem")
            g, names = preview_blocks(r["seq"], r["size"])
            write_schem(g, names, out / f"{stem}_b_shapes_{int(r['match'] * 100)}pct.schem")
        print(f"\n{len(picks)} before/after pairs in {out} (file names show the match score)")
    print(f"Saved {data / 'shapes.jsonl'}")


if __name__ == "__main__":
    main()
