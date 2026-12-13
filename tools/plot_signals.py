"""
Plot a narrator signal log (from cam_predict.py / assist_play.py --log-csv) and print
the statistics needed to pick thresholds for the next phases.

    python tools/plot_signals.py logs/emu_signals_20261210_230000.csv
    python tools/plot_signals.py run.csv --t0 20 --t1 80      # zoom into a time window
    python tools/plot_signals.py run.csv --no-show            # just save the PNG

Saves <csv>.png next to the log. truth_* columns (emulator runs only) are drawn when present.

Time axis = GAME time = step / 15 (both scripts take 15 model decisions per real second),
so runs recorded at --fps 0 (faster than real time) are still comparable with camera runs.
"""
import argparse
import csv
from pathlib import Path

import numpy as np


STEPS_PER_S = 15.0


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f"{path} is empty")
    cols = {}
    for k in rows[0]:
        try:
            cols[k] = np.array([float(r[k]) for r in rows])
        except ValueError:
            pass
    cols["t_wall"] = cols["t"]
    cols["t"] = (cols["step"] - cols["step"][0]) / STEPS_PER_S  # game time
    return cols


def shade(ax, t, mask, color, label=None):
    """Shade the time spans where mask is true."""
    mask = mask.astype(bool)
    if not mask.any():
        return
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    for i, (a, b) in enumerate(zip(edges[::2], edges[1::2])):
        ax.axvspan(t[a], t[min(b, len(t) - 1)], color=color, alpha=0.25, lw=0, label=label if i == 0 else None)


def pct(x, ps=(1, 5, 50, 95, 99)):
    return "  ".join(f"p{p}={np.percentile(x, p):.2f}" for p in ps)


def report(c):
    print(f"\n{len(c['t'])} steps = {c['t'][-1]:.0f} s game time ({c['t_wall'][-1] - c['t_wall'][0]:.0f} s wall clock)")
    for k in ("value", "danger", "p_jump", "brightness", "motion", "scroll", "scroll_conf"):
        if k in c:
            print(f"  {k:<11} {pct(c[k])}")
    if "p_jump" in c:
        mid = np.mean((c["p_jump"] > 0.1) & (c["p_jump"] < 0.9))
        print(f"  p_jump between 0.1 and 0.9 on {mid:.0%} of steps "
              f"({'gradual -> rising tone works' if mid > 0.15 else 'very confident -> try --p-temp 2-3'})")
    if "truth_x" in c and "scroll" in c:
        dx = np.r_[0, np.diff(c["truth_x"])]
        ok = (np.abs(dx) < 40) & (c["scroll_conf"] > 0)  # drop resets / level changes
        if ok.sum() > 10 and np.std(c["scroll"][ok]) > 0 and np.std(dx[ok]) > 0:
            r = np.corrcoef(c["scroll"][ok], dx[ok])[0, 1]
            print(f"  scroll vs true progress (RAM x_pos): correlation r={r:.2f} on {ok.sum()} steps")
    for k, name in (("truth_dead", "deaths"), ("truth_flag", "flags")):
        if k in c:
            print(f"  {name}: {int(c[k].sum())}")
    if "truth_dead" in c and "value" in c:
        # how does value behave in the 2 s before each death?
        t = c["t"]
        for td in t[c["truth_dead"] > 0][:5]:
            w = (t > td - 2) & (t <= td)
            base = (t > td - 6) & (t <= td - 2)
            if w.any() and base.any():
                print(f"  death at {td:6.1f}s: value {c['value'][base].mean():.2f} (2-6 s before) "
                      f"-> {c['value'][w].mean():.2f} (last 2 s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--t0", type=float, default=None)
    ap.add_argument("--t1", type=float, default=None)
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()

    c = load(args.csv)
    if args.t0 is not None or args.t1 is not None:
        m = (c["t"] >= (args.t0 or -np.inf)) & (c["t"] <= (args.t1 if args.t1 is not None else np.inf))
        c = {k: v[m] for k, v in c.items()}
    report(c)

    import matplotlib
    if args.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = c["t"]
    has_truth = "truth_x" in c
    n = 5 if has_truth else 4
    fig, ax = plt.subplots(n, 1, sharex=True, figsize=(14, 2.3 * n))

    def events(a):
        if "cue_active" in c:
            shade(a, t, c["cue_active"], "tab:green", "cue on")
        for k, col, lab in (("truth_dead", "red", "death"), ("truth_flag", "gold", "flag")):
            if k in c:
                for i, x in enumerate(t[c[k] > 0]):
                    a.axvline(x, color=col, lw=1.5, label=lab if i == 0 else None)

    ax[0].plot(t, c["value"], lw=1, label="value V(s)")
    ax[0].plot(t, c["v_avg"], lw=1, ls="--", label="v_avg")
    ax[0].plot(t, c["danger"], lw=1, label="danger")
    ax[0].set_ylabel("critic")

    ax[1].plot(t, c["p_jump"], lw=0.8, alpha=0.6, label="p_jump")
    ax[1].plot(t, c["p_jump_s"], lw=1.2, label="p_jump smoothed")
    if "player_a" in c:
        ax[1].plot(t, c["player_a"] * 1.05, lw=0, marker="|", ms=4, color="k", label="player holds A")
    ax[1].set_ylim(-0.05, 1.12)
    ax[1].set_ylabel("jump")

    ax[2].plot(t, c["brightness"], lw=1, label="brightness")
    ax[2].plot(t, c["motion"], lw=1, label="motion")
    ax[2].set_ylabel("0-255")

    ax[3].plot(t, c["scroll"], lw=1, label="scroll (px/step)")
    ax[3].plot(t, c["scroll_conf"] * 10, lw=0.8, alpha=0.6, label="scroll_conf x10")
    ax[3].set_ylabel("scroll")

    if has_truth:
        ax[4].plot(t, c["truth_x"], lw=1, color="k", label="RAM x_pos")
        if "truth_on_ground" in c:
            shade(ax[4], t, 1 - c["truth_on_ground"], "tab:blue", "in air")
        ax[4].set_ylabel("truth")

    for a in ax:
        events(a)
        a.legend(loc="upper left", fontsize=7, ncol=6)
        a.grid(alpha=0.3)
    ax[-1].set_xlabel("game time (s) = step / 15")
    fig.suptitle(Path(args.csv).name)
    fig.tight_layout()
    out = Path(args.csv).with_suffix(".png")
    fig.savefig(out, dpi=110)
    print(f"\nSaved {out}")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
