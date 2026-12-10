"""Make the borrowed word-meaning table: ~10,000 words x 16 numbers.

Each word is embedded by a local embedding model through Ollama, then all the vectors are
squeezed down to 16 numbers with PCA (keeps the most important directions of meaning).
Words close in meaning ("manor", "mansion") end up close together.

Words = the most common English words (from the wordfreq package) + every word used in
our build descriptions, so nothing the training text uses is missing.

Setup (once):
    ollama pull nomic-embed-text
    .venv/bin/python -m pip install wordfreq
Run from the project folder:
    .venv/bin/python make_word_table.py
Writes training_data/word_table.npz  (words, vectors float32 [N, 16], mean, components)
"""
import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np


def description_words(data):
    words = set()
    for f in sorted(data.glob("descriptions*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                words.update(re.findall(r"[a-z]+", json.loads(line)["description"].lower()))
    return words


def embed(url, model, words, timeout=600):
    body = json.dumps({"model": model, "input": [f"classification: {w}" for w in words]}).encode()
    req = urllib.request.Request(url, body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())["embeddings"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default="training_data")
    ap.add_argument("--words", type=int, default=10000, help="how many common English words")
    ap.add_argument("--dims", type=int, default=16)
    ap.add_argument("--model", default="nomic-embed-text")
    ap.add_argument("--url", default="http://localhost:11434/api/embed")
    a = ap.parse_args()
    data = Path(a.data)

    try:
        from wordfreq import top_n_list
    except ImportError:
        sys.exit("Needs wordfreq: .venv/bin/python -m pip install wordfreq")
    common = [w for w in top_n_list("en", a.words * 2) if re.fullmatch(r"[a-z]+", w)][:a.words]
    extra = sorted(description_words(data) - set(common))
    words = common + extra
    print(f"{len(common)} common words + {len(extra)} extra from descriptions = {len(words)}")

    vecs, start, batch = [], time.time(), 256
    try:
        for i in range(0, len(words), batch):
            vecs += embed(a.url, a.model, words[i:i + batch])
            done = min(i + batch, len(words))
            w = 30
            print(f"\r[{'#' * (w * done // len(words))}{'.' * (w - w * done // len(words))}] {done}/{len(words)}",
                  end="", flush=True)
    except urllib.error.URLError as e:
        sys.exit(f"\nCan't use Ollama at {a.url} ({getattr(e, 'reason', e)}). "
                 f"Is it running, and did you `ollama pull {a.model}`?")
    print(f"\nEmbedded in {time.time() - start:.0f}s")

    X = np.array(vecs, np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    mean = X.mean(0)
    _, s, vt = np.linalg.svd(X - mean, full_matrices=False)
    comps = vt[:a.dims]
    small = (X - mean) @ comps.T
    small /= np.abs(small).max()                       # into -1..1, ready for int8 later
    kept = (s[:a.dims] ** 2).sum() / (s ** 2).sum()
    np.savez_compressed(data / "word_table.npz", words=np.array(words), vectors=small.astype(np.float32),
                        mean=mean, components=comps)
    print(f"Saved {data / 'word_table.npz'}: {len(words)} words x {a.dims} numbers "
          f"({kept:.0%} of the meaning variation kept)")

    # quick sanity check: nearest neighbours of a few words
    norm = small / np.linalg.norm(small, axis=1, keepdims=True)
    pos = {w: i for i, w in enumerate(words)}
    for q in ("mansion", "cabin", "tower", "stone", "cozy", "garden"):
        if q in pos:
            sims = norm @ norm[pos[q]]
            near = [words[j] for j in np.argsort(-sims)[1:7]]
            print(f"  {q:8s} -> {', '.join(near)}")


if __name__ == "__main__":
    main()
