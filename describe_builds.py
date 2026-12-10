"""Write a short text description for every build, using a local model through Ollama.

The local model can't see the build, so for each file we first boil it down to plain
facts (size, height, main materials, roof, windows, lights...) and ask the model to
turn those facts into a short request a player might type, e.g.
"small spruce cabin with a stone chimney".

Reads   training_data/index.jsonl + training_data/builds/*.npz
Writes  training_data/descriptions.jsonl   one line per description:
        {"file": ..., "description": ..., "facts": ...}

Safe to stop with Ctrl+C and run again: builds already described are skipped.

Setup (once):
    ollama pull qwen3.5:9b
Run from the project folder:
    .venv/bin/python describe_builds.py
    .venv/bin/python describe_builds.py --per-build 3 --limit 20     # quick test
Split across two machines (then join the two files with cat):
    python describe_builds.py --range 0:2700 --out descriptions_pc.jsonl
    python describe_builds.py --range 2700: --out descriptions_laptop.jsonl
"""
import argparse
import json
import re
import shutil
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np

PROMPT = """You write short requests that a player would type to ask for a Minecraft build.

Example facts:
size: small, normal height
main materials: spruce, cobblestone
roof: dark oak sloped roof
has: a garden, fences
Good requests:
small spruce cabin with a dark roof
cozy cottage with a fenced garden
little wooden house on a stone base

Now the real build:
{facts}

Write {n} different requests for this build, one per line.
Rules: under 48 characters each, lowercase, normal sentences with spaces
between words, no numbers, no quotes, no numbering. Mention only the 1-3
most noticeable things. Use only the facts given, do not invent anything.
Do not just list features."""

# words that tell us about features, matched against the block's base name
FEATURES = {
    "lights": ("lantern", "torch", "glowstone", "sea_lantern", "redstone_lamp", "candle"),
    "fences": ("fence",),
    "a garden": ("flower", "poppy", "dandelion", "tulip", "rose", "leaves", "grass_block", "sapling"),
    "water": ("water",),
    "snow": ("snow",),
    "bookshelves": ("bookshelf",),
}
DETAIL_HINTS = sum(FEATURES.values(), ()) + ("stairs", "slab", "carpet", "trapdoor", "sign", "bed",
                                             "chest", "furnace", "crafting", "pane", "button", "lever",
                                             "anvil", "ladder", "cobweb", "door", "glass")


def base(name):
    return str(name).split("[")[0].replace("minecraft:", "")


def describe_material(n):
    n = n.replace("infested_", "").replace("_planks", "").replace("_block", "").replace("_", " ")
    return n


def facts_for(path):
    with np.load(path, allow_pickle=False) as z:
        blocks, vocab = z["blocks"], z["vocab"]
    names = [base(v) for v in vocab]
    dx, dy, dz = blocks.shape
    counts = Counter()
    ids, n = np.unique(blocks, return_counts=True)
    for i, c in zip(ids, n):
        if i:
            counts[names[i]] += int(c)

    foot = max(dx, dz)
    size = "small" if foot <= 10 else "medium" if foot <= 20 else "large"
    shape = "tall and narrow" if dy > 1.5 * foot else "wide and low" if dy * 2 < foot else "normal height"

    mains = [m for m, _ in counts.most_common() if not any(h in m for h in DETAIL_HINTS)][:3]
    top = blocks[:, int(dy * 0.6):, :]
    top_names = Counter(names[i] for i in np.unique(top) if i)
    roof = [m for m in top_names if "stairs" in m or "slab" in m]
    feats = [f for f, keys in FEATURES.items() if any(k in m for m in counts for k in keys)]

    lines = [f"size: {size} ({dx} x {dz} blocks, {dy} tall, {shape})",
             f"main materials: {', '.join(describe_material(m) for m in mains) or 'mixed'}"]
    if roof:
        lines.append(f"roof: {describe_material(roof[0].replace('_stairs', '').replace('_slab', ''))} sloped roof")
    if feats:
        lines.append(f"has: {', '.join(feats)}")
    return "\n".join(lines)


def ask(url, model, prompt, timeout=300):
    payload = {"model": model, "prompt": prompt, "stream": False, "think": False,
               "options": {"temperature": 0.7}}
    for attempt in (1, 2):
        req = urllib.request.Request(url, json.dumps(payload).encode(), {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())["response"]
        except urllib.error.HTTPError as e:
            if e.code == 400 and "think" in payload:   # model without a thinking switch
                payload.pop("think")
                continue
            raise


def clean(text, n):
    out = []
    for line in text.splitlines():
        line = re.sub(r"^\s*(\d+[.)]|[-*•])\s*", "", line).strip().strip("\"'").lower()
        line = re.sub(r"[\s_]+", " ", line)                      # odd spaces / underscores -> space
        line = re.sub(r"[^a-z ,'-]", "", line)
        line = re.sub(r" +", " ", line).strip(" ,-")
        if 3 <= len(line) <= 60 and " " in line and line not in out:
            out.append(line)
    return out[:n]


def bar(done, total, start):
    width = max(10, min(40, shutil.get_terminal_size().columns - 40))
    fill = int(width * done / total) if total else width
    rate = (time.time() - start) / done if done else 0
    eta = f"{int(rate * (total - done) // 60)}m left" if done else ""
    return f"[{'#' * fill}{'.' * (width - fill)}] {done}/{total} {eta}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default="training_data")
    ap.add_argument("--model", default="qwen3.5:9b")
    ap.add_argument("--url", default="http://localhost:11434/api/generate")
    ap.add_argument("--per-build", type=int, default=3, help="descriptions to ask for per build")
    ap.add_argument("--limit", type=int, default=0, help="only do this many builds (for testing)")
    ap.add_argument("--range", default="", help="only builds START:END of the index, e.g. 0:2700 or 2700:")
    ap.add_argument("--out", default="", help="output file name (default descriptions.jsonl)")
    a = ap.parse_args()

    data = Path(a.data)
    index = [json.loads(l) for l in (data / "index.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    if a.range:
        lo, hi = (a.range.split(":") + [""])[:2]
        index = index[int(lo or 0):int(hi) if hi else None]
    out_path = data / (a.out or "descriptions.jsonl")
    done = set()
    if out_path.exists():
        done = {json.loads(l)["file"] for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()}
    todo = [r for r in index if r["file"] not in done]
    if a.limit:
        todo = todo[:a.limit]
    total = len(todo)
    print(f"{len(index)} builds, {len(done)} already described, {total} to do, model {a.model}\n")

    start, failures = time.time(), 0
    with open(out_path, "a", encoding="utf-8") as out:
        for k, r in enumerate(todo, 1):
            name = Path(r["file"]).name
            try:
                facts = facts_for(data / r["file"])
                descs = clean(ask(a.url, a.model, PROMPT.format(facts=facts, n=a.per_build)), a.per_build)
            except urllib.error.URLError as e:
                sys.exit(f"\nCan't reach Ollama at {a.url} ({e.reason}). Is `ollama serve` running?")
            except Exception as e:
                failures += 1
                print(f"\r\033[K{name}: FAILED ({type(e).__name__}: {e})")
                descs = []
            for d in descs:
                out.write(json.dumps({"file": r["file"], "description": d, "facts": facts}) + "\n")
                print(f"\r\033[K{name}: {d}")
            out.flush()
            print("\r\033[K" + bar(k, total, start), end="", flush=True)

    mins = (time.time() - start) / 60
    print(f"\n\nDone: {total - failures}/{total} builds in {mins:.1f} min. Saved to {out_path}")


if __name__ == "__main__":
    main()
