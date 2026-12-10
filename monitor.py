"""Watch a training run by reading models/<name>/log.csv (written by train.py after every epoch).

Run it on the laptop, reading the PC over SSH:
    python3 monitor.py v2 --host tyrnan@192.168.1.219
Or on the PC itself:
    python3 monitor.py v2

Refreshes every minute. Ctrl+C to quit. No extra packages needed.
"""
import argparse, csv, io, subprocess, sys, time
from pathlib import Path

BARS = " ▁▂▃▄▅▆▇█"


def read_log(a):
    rel = f"models/{a.name}/log.csv"
    if a.host:
        r = subprocess.run(["ssh", "-o", "BatchMode=yes", a.host, f"cat {a.dir}/{rel}"],
                           capture_output=True, text=True, timeout=30)
        if r.returncode != 0:
            raise RuntimeError(r.stderr.strip() or "ssh failed")
        text = r.stdout
    else:
        text = (Path(a.dir).expanduser() / rel).read_text()
    rows = list(csv.DictReader(io.StringIO(text)))
    return [{k: float(v) for k, v in row.items()} for row in rows]


def spark(vals, width=60):
    if len(vals) > width:                      # squash to fit the terminal
        step = len(vals) / width
        vals = [vals[int(i * step)] for i in range(width)]
    lo, hi = min(vals), max(vals)
    span = (hi - lo) or 1
    return "".join(BARS[1 + int((v - lo) / span * (len(BARS) - 2))] for v in vals)


def report(rows, total_epochs, patience):
    ep = int(rows[-1]["epoch"])
    tr = [r["train_loss"] for r in rows]
    te = [r["test_loss"] for r in rows]
    best_i = min(range(len(te)), key=te.__getitem__)
    since_best = ep - int(rows[best_i]["epoch"])
    mins = rows[-1]["minutes"]
    out = [f"Epoch {ep}" + (f"/{total_epochs}" if total_epochs else "") + f"   {mins:.0f} min elapsed"]
    if total_epochs:
        left = mins / ep * (total_epochs - ep)
        done_at = time.strftime("%H:%M", time.localtime(time.time() + left * 60))
        out[0] += f"   ~{left:.0f} min left (done about {done_at})"
    out += [
        f"train loss {tr[-1]:.3f}   test loss {te[-1]:.3f}",
        f"best test  {te[best_i]:.3f} at epoch {int(rows[best_i]['epoch'])} ({since_best} epochs ago)  <- this is the saved model",
        "",
        f"train {spark(tr)}",
        f"test  {spark(te)}",
        "",
    ]
    gap = te[-1] - tr[-1]
    if since_best >= patience and tr[-1] < tr[max(0, best_i)]:
        out.append(f"! Test loss hasn't improved for {since_best} epochs while train loss keeps falling: "
                   "it's overfitting. The best model is already saved, so you can stop early.")
    elif since_best >= patience:
        out.append(f"! No improvement for {since_best} epochs. It may have plateaued.")
    else:
        out.append(f"OK: still improving (test - train gap {gap:+.3f}).")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name", nargs="?", default="v2")
    ap.add_argument("--host", help="e.g. tyrnan@192.168.1.219 to read the log over SSH")
    ap.add_argument("--dir", default="~/minecraft-build-ai", help="project folder (on the host if --host)")
    ap.add_argument("--epochs", type=int, default=0, help="total epochs, for the time-left estimate")
    ap.add_argument("--every", type=int, default=60, help="seconds between refreshes")
    ap.add_argument("--patience", type=int, default=15, help="epochs without improvement before warning")
    ap.add_argument("--once", action="store_true", help="print once and exit")
    a = ap.parse_args()
    while True:
        try:
            rows = read_log(a)
            msg = report(rows, a.epochs, a.patience) if rows else "Log exists but no epochs finished yet."
        except Exception as e:
            msg = f"Can't read log yet: {e}"
        if not a.once:
            sys.stdout.write("\033[2J\033[H")    # clear screen
        print(f"[{time.strftime('%H:%M:%S')}] run {a.name}\n\n{msg}")
        if a.once:
            break
        try:
            time.sleep(a.every)
        except KeyboardInterrupt:
            break


if __name__ == "__main__":
    main()
