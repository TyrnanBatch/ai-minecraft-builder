"""Train the tiny build transformer, then draw a few test builds as .schem files.

The model reads a prompt as borrowed word meanings (16 numbers per word, from
word_table.npz) and writes shape tokens one at a time. Built to be easy to run in
Minecraft later: no biases, ReLU, RMSNorm, rotary positions (RoPE), tied input/output
embeddings, and grammar masking (after each op only the right kind of token is allowed).

Run from the project folder:
    .venv/bin/python train.py --smoke                 # 1-minute check that everything works
    .venv/bin/python train.py                         # real run (default ~100k parameters)
    .venv/bin/python train.py --d 96 --layers 4 --name v2     # bigger model
    .venv/bin/python train.py --d 96 --layers 4 --ff 192 --dropout 0.1 --epochs 40 --name v3
    .venv/bin/python train.py --sample-only --name v1 --prompt "grand stone manor"

Writes models/<name>/model.pt, config.json, log.csv and test_model_schem/<name>/*.schem
"""
import argparse
import csv
import json
import math
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ARGS = {"BOX": "NNNNNNM", "SHELL": "NNNNNNM", "CYL": "NNNNNM", "CONE": "NNNNNM", "ROOF": "NNNNNAM",
        "DOOR": "NNNFM", "LIGHT": "NNNL", "FENCE": "NNNNNM", "TREE": "NNNNT", "BLOCK": "NNNM",
        "GABLE": "NNNNNAM"}
CLASSES = "ONMFALT"      # O = op or <eos>, N number, M material, F facing, A axis, L light kind, T tree kind
MAX_WORDS = 20
TEST_PROMPTS = ["small wooden cabin with a dark roof", "big stone house with a garden",
                "tall narrow brick tower", "white quartz modern house with lots of windows",
                "cozy cottage with a fence", "grand manor", "rustic log lodge", "tiny hut"]


# ---------------------------------------------------------------- grammar
def class_masks(vocab):
    tid = {t: i for i, t in enumerate(vocab)}
    m = torch.zeros(len(CLASSES), len(vocab), dtype=torch.bool)
    ops = list(ARGS)
    nums = [str(i) for i in range(48)]
    i_ops = [tid[o] for o in ops] + [tid["<eos>"]]
    m[0, i_ops] = True
    m[1, [tid[n] for n in nums]] = True
    start, end = tid[list(ARGS)[-1]] + 1, tid["N"]
    m[2, start:end] = True                                    # materials sit between the ops and facings
    m[3, [tid[f] for f in "NESW"]] = True
    m[4, [tid["X"], tid["Z"]]] = True
    m[5, [tid[k] for k in ("lantern", "torch", "glowstone")]] = True
    m[6, [tid[k] for k in ("oak", "spruce", "birch")]] = True
    return m


def target_classes(seq, vocab):
    """Class of every token in a sequence (what kind of token was allowed there)."""
    out, pending = [], []
    for t in seq:
        if pending:
            out.append(CLASSES.index(pending.pop(0)))
        else:
            out.append(0)
            name = vocab[t]
            if name in ARGS:
                pending = list(ARGS[name])
    return out


# ---------------------------------------------------------------- model
class RMSNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * self.w


def rope(x, cos, sin):
    a, b = x[..., ::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2)


class Block(nn.Module):
    def __init__(self, d, heads, ff, dropout=0.0):
        super().__init__()
        self.h = heads
        self.drop = nn.Dropout(dropout)          # training only; does nothing in Minecraft
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.up = nn.Linear(d, ff, bias=False)
        self.down = nn.Linear(ff, d, bias=False)

    def forward(self, x, cos, sin, mask):
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        q, k = rope(q, cos, sin), rope(k, cos, sin)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.drop(self.out(a.transpose(1, 2).reshape(B, T, D)))
        return x + self.drop(self.down(F.relu(self.up(self.n2(x)))))


class BuildModel(nn.Module):
    def __init__(self, vocab_size=128, word_dim=16, d=64, layers=3, heads=4, ff=128, max_len=512 + MAX_WORDS + 1,
                 dropout=0.0):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, d)
        self.word = nn.Linear(word_dim, d, bias=False)
        self.blocks = nn.ModuleList(Block(d, heads, ff, dropout) for _ in range(layers))
        self.drop = nn.Dropout(dropout)
        self.norm = RMSNorm(d)
        hd = d // heads
        inv = 1.0 / (10000 ** (torch.arange(0, hd, 2).float() / hd))
        ang = torch.arange(max_len).float()[:, None] * inv[None]
        self.register_buffer("cos", ang.cos(), persistent=False)
        self.register_buffer("sin", ang.sin(), persistent=False)

    def forward(self, words, word_ok, tokens):
        """words [B, W, 16], word_ok [B, W] bool, tokens [B, T] -> logits [B, T, vocab]."""
        x = self.drop(torch.cat([self.word(words), self.tok(tokens)], 1))
        B, L, _ = x.shape
        W = words.shape[1]
        causal = torch.ones(L, L, dtype=torch.bool, device=x.device).tril()
        keys = torch.cat([word_ok, torch.ones(B, L - W, dtype=torch.bool, device=x.device)], 1)
        eye = torch.eye(L, dtype=torch.bool, device=x.device)
        mask = ((causal[None] & keys[:, None, :]) | eye[None])[:, None]    # self always visible: no empty rows
        cos, sin = self.cos[:L], self.sin[:L]
        for b in self.blocks:
            x = b(x, cos, sin, mask)
        h = self.norm(x[:, W:])
        return h @ self.tok.weight.T


# ---------------------------------------------------------------- data
class Data:
    def __init__(self, folder, device):
        d = Path(folder)
        self.vocab = json.loads((d / "vocab.json").read_text())
        z = np.load(d / "dataset.npz")
        self.seqs, self.lens, self.build, self.val = z["seqs"], z["lens"], z["build"], z["val"]
        self.prompts = json.loads((d / "prompts.json").read_text())["prompts"]
        wt = np.load(d / "word_table.npz")
        self.wvec = {w: v for w, v in zip(wt["words"].tolist(), wt["vectors"])}
        self.wdim = wt["vectors"].shape[1]
        self.cls = np.zeros_like(self.seqs)
        for i, (s, n) in enumerate(zip(self.seqs, self.lens)):
            self.cls[i, :n] = target_classes(s[:n], self.vocab)
        self.masks = class_masks(self.vocab).to(device)
        self.tid = {t: i for i, t in enumerate(self.vocab)}
        self.device = device
        self.train_idx = np.where(~self.val)[0]
        self.val_idx = np.where(self.val)[0]

    def encode(self, text, augment=False):
        words = re.findall(r"[a-z]+", text.lower())
        vecs = []
        for w in words:
            if augment and random.random() < 0.05 and len(w) > 3:       # typo
                i = random.randrange(len(w) - 1)
                w = random.choice([w[:i] + w[i + 1:], w[:i] + w[i + 1] + w[i] + w[i + 2:], w[:i] + w[i] + w[i:]])
            if augment and random.random() < 0.1:                         # word dropout
                continue
            if w in self.wvec:
                vecs.append(self.wvec[w])
        vecs = vecs[:MAX_WORDS]
        arr = np.zeros((MAX_WORDS, self.wdim), np.float32)
        ok = np.zeros(MAX_WORDS, bool)
        if vecs:
            arr[:len(vecs)] = vecs
            ok[:len(vecs)] = True
        return arr, ok

    def batch(self, idx, augment):
        n = int(self.lens[idx].max())
        words, oks = zip(*(self.encode(random.choice(self.prompts[self.build[i]]), augment) for i in idx))
        seq = torch.from_numpy(self.seqs[idx, :n].astype(np.int64))
        cls = torch.from_numpy(self.cls[idx, :n].astype(np.int64))
        inp = torch.cat([torch.full((len(idx), 1), self.tid["<sep>"]), seq[:, :-1]], 1)
        tgt = seq.masked_fill(torch.arange(n)[None] >= torch.from_numpy(self.lens[idx].astype(np.int64))[:, None], -100)
        dv = self.device
        return (torch.from_numpy(np.stack(words)).to(dv), torch.from_numpy(np.stack(oks)).to(dv),
                inp.to(dv), tgt.to(dv), cls.to(dv))


def loss_fn(model, masks, batch):
    words, ok, inp, tgt, cls = batch
    logits = model(words, ok, inp)
    logits = logits.masked_fill(~masks[cls], -1e4)
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), ignore_index=-100)


# ---------------------------------------------------------------- sampling
@torch.no_grad()
def generate(model, data, text, temperature=0.8, max_len=491):
    model.eval()
    w, ok = data.encode(text)
    words = torch.from_numpy(w)[None].to(data.device)
    ok = torch.from_numpy(ok)[None].to(data.device)
    toks = [data.tid["<sep>"]]
    pending = []
    out = []
    for _ in range(max_len):
        logits = model(words, ok, torch.tensor([toks], device=data.device))[0, -1]
        c = CLASSES.index(pending[0]) if pending else 0
        logits = logits.masked_fill(~data.masks[c], -1e4)
        t = int(torch.multinomial(F.softmax(logits / temperature, -1), 1))
        name = data.vocab[t]
        if name == "<eos>":
            break
        if pending:
            pending.pop(0)
        elif name in ARGS:
            pending = list(ARGS[name])
        toks.append(t)
        out.append(name)
    return out


def to_shapes(tokens):
    shapes, i = [], 0
    while i < len(tokens):
        op = tokens[i]
        n = len(ARGS[op])
        if i + n >= len(tokens):
            break                                   # unfinished last shape
        a = [int(x) if x.isdigit() else x for x in tokens[i + 1:i + 1 + n]]
        cx = lambda v: min(v, 31)
        if op in ("BOX", "SHELL"):
            x0, x1 = sorted((cx(a[0]), cx(a[3]))); y0, y1 = sorted((a[1], a[4])); z0, z1 = sorted((cx(a[2]), cx(a[5])))
            a = [x0, y0, z0, x1, y1, z1, a[6]]
        elif op in ("ROOF", "GABLE", "FENCE"):
            x0, x1 = sorted((cx(a[0]), cx(a[2]))); z0, z1 = sorted((cx(a[1]), cx(a[3])))
            a = [x0, z0, x1, z1] + a[4:]
        elif op in ("DOOR", "LIGHT", "BLOCK"):
            a = [cx(a[0]), a[1], cx(a[2])] + a[3:]
        else:
            a = [cx(a[0]), cx(a[1])] + a[2:]
        shapes.append(tuple([op] + a))
        i += 1 + n
    return shapes


def write_previews(model, data, name, prompts, temperature=0.8):
    from convert_builds import preview_blocks
    from npz_to_schem import write_schem
    out = Path("test_model_schem") / name
    out.mkdir(parents=True, exist_ok=True)
    for p in prompts:
        toks = generate(model, data, p, temperature)
        shapes = [s for s in to_shapes(toks) if s[0] not in ("CYL", "CONE", "TREE")]
        g, names = preview_blocks(shapes, (32, 48, 32))
        f = out / (re.sub(r"[^a-z0-9]+", "_", p.lower())[:50] + f"_t{int(temperature * 100)}.schem")
        write_schem(g, names, f)
        print(f"  {p!r}: {len(shapes)} shapes, {len(toks)} tokens -> {f}")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default="training_data")
    ap.add_argument("--name", default="v1")
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ff", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--dropout", type=float, default=0.0, help="e.g. 0.1 to fight overfitting")
    ap.add_argument("--smoke", action="store_true", help="tiny quick run to check everything works")
    ap.add_argument("--sample-only", action="store_true")
    ap.add_argument("--prompt", action="append", help="prompt(s) for test builds")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--temperature", type=float, default=0.8, help="lower = safer, more typical builds")
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() and not a.cpu else "cpu"
    torch.manual_seed(0); random.seed(0)
    print(f"Loading data (device: {dev})...")
    data = Data(a.data, dev)
    mdir = Path("models") / a.name
    prompts = a.prompt or TEST_PROMPTS

    if a.sample_only:
        cfg = json.loads((mdir / "config.json").read_text())
        model = BuildModel(len(data.vocab), data.wdim, cfg["d"], cfg["layers"], cfg["heads"], cfg["ff"]).to(dev)
        model.load_state_dict(torch.load(mdir / "model.pt", map_location=dev))
        write_previews(model, data, a.name, prompts, a.temperature)
        return

    cfg = {"d": a.d, "layers": a.layers, "heads": a.heads, "ff": a.ff}
    model = BuildModel(len(data.vocab), data.wdim, **cfg, dropout=a.dropout).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {n_params:,} parameters, {len(data.train_idx):,} training / {len(data.val_idx):,} test sequences")

    steps_per_epoch = 20 if a.smoke else math.ceil(len(data.train_idx) / a.bs)
    epochs = 2 if a.smoke else a.epochs
    total = steps_per_epoch * epochs
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=total, pct_start=0.05)
    mdir.mkdir(parents=True, exist_ok=True)
    (mdir / "config.json").write_text(json.dumps({**cfg, "params": n_params, "vocab": len(data.vocab),
                                             "dropout": a.dropout}))
    log = open(mdir / "log.csv", "w", newline="")
    w = csv.writer(log); w.writerow(["epoch", "train_loss", "test_loss", "minutes"])

    best, start, step = 1e9, time.time(), 0
    for ep in range(1, epochs + 1):
        model.train()
        order = np.random.permutation(data.train_idx)
        tl = []
        for s in range(steps_per_epoch):
            idx = order[s * a.bs:(s + 1) * a.bs]
            if len(idx) == 0:
                break
            loss = loss_fn(model, data.masks, data.batch(idx, augment=True))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); step += 1
            tl.append(loss.item())
            if s % 20 == 0:
                el = time.time() - start
                eta = el / step * (total - step) / 60
                print(f"\r  epoch {ep}/{epochs}  step {s}/{steps_per_epoch}  loss {np.mean(tl[-20:]):.3f}  "
                      f"{eta:.0f} min left   ", end="", flush=True)
        model.eval()
        with torch.no_grad():
            vidx = data.val_idx if not a.smoke else data.val_idx[:64]
            vl = [loss_fn(model, data.masks, data.batch(vidx[i:i + a.bs], augment=False)).item()
                  for i in range(0, len(vidx), a.bs)]
        vl = float(np.mean(vl)); mins = (time.time() - start) / 60
        print(f"\repoch {ep}/{epochs}: train loss {np.mean(tl):.3f}, test loss {vl:.3f}, {mins:.1f} min" + " " * 20)
        w.writerow([ep, round(float(np.mean(tl)), 4), round(vl, 4), round(mins, 2)]); log.flush()
        if vl < best:
            best = vl
            torch.save(model.state_dict(), mdir / "model.pt")

    print(f"\nBest test loss {best:.3f}. Saved {mdir / 'model.pt'}")
    model.load_state_dict(torch.load(mdir / "model.pt", map_location=dev))
    print("Drawing test builds:")
    write_previews(model, data, a.name, prompts[:2] if a.smoke else prompts, a.temperature)


if __name__ == "__main__":
    main()
