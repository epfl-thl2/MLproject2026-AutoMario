"""
Check the narrator's camera-only events against the emulator's RAM truth.

    python mario_assist.py --log-csv run.csv      # play (or let the model play) in the emulator
    python tools/eval_events.py run.csv

Reports: were all level resets caught (and nothing else called a reset)? Was "level clear"
vs "death" right? How far off is the scroll distance? What did the voice say, how often,
and did a line ever START while the jump tone was on?
"""
import argparse
import csv
from collections import Counter

RESET_EVENTS = {"level_clear", "quick_death", "near_miss", "same_spot", "attempt", "death", "retry"}
DEATH_EVENTS = RESET_EVENTS - {"level_clear", "retry"}
STEPS_PER_S = 15.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--show", type=int, default=25, help="print the first N spoken lines")
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.csv, newline="")))
    if "truth_done" not in rows[0]:
        raise SystemExit("no truth_* columns - this must be an emulator log (python mario_assist.py --log-csv)")
    n = len(rows)
    ev = [set(filter(None, r.get("events", "").split("|"))) for r in rows]
    done = [r["truth_done"] == "1" for r in rows]
    flag = [r["truth_flag"] == "1" for r in rows]

    # The row where done=1 still shows the pre-reset frame; the narrator sees the level
    # start on the NEXT row. Allow up to 3 rows.
    hits = clear_ok = death_ok = 0
    matched = set()
    dist_err = []
    for i in [i for i in range(n) if done[i]]:
        js = [j for j in range(i + 1, min(n, i + 4)) if ev[j] & RESET_EVENTS]
        if not js:
            print(f"  MISSED reset at row {i} (step {rows[i]['step']})")
            continue
        j = js[0]
        matched.add(j)
        hits += 1
        names = ev[j] & RESET_EVENTS
        if flag[i]:
            clear_ok += "level_clear" in names
        else:
            death_ok += bool(names & DEATH_EVENTS) or "retry" in names
        try:
            dist_err.append(float(rows[i]["dist"]) - (float(rows[i]["truth_x"]) - 40))
        except (KeyError, ValueError):
            pass
    false_resets = [j for j in range(n) if ev[j] & RESET_EVENTS and j not in matched]

    n_resets, n_flags = sum(done), sum(1 for i in range(n) if done[i] and flag[i])
    print(f"\n{n} steps = {n / STEPS_PER_S / 60:.1f} min of game time")
    print(f"resets caught      : {hits}/{n_resets}   false resets: {len(false_resets)}")
    print(f"level clear correct: {clear_ok}/{n_flags}")
    print(f"death correct      : {death_ok}/{n_resets - n_flags}")
    if dist_err:
        dist_err.sort()
        print(f"distance at reset vs RAM x: median error {dist_err[len(dist_err) // 2]:+.0f} px")

    counts = Counter(e for s in ev for e in s)
    print("\nevents detected:", ", ".join(f"{k} {v}" for k, v in counts.most_common()))

    said = [(i, r["said"]) for i, r in enumerate(rows) if r.get("said")]
    on_cue = [i for i, _ in said if rows[i]["cue_active"] == "1"]
    mins = n / STEPS_PER_S / 60
    print(f"\nlines spoken: {len(said)} ({len(said) / max(mins, 1e-9):.1f} per minute); "
          f"started while the jump tone was on: {len(on_cue)}")
    print("by event:", ", ".join(f"{k} {v}" for k, v in Counter(s.split(':')[0] for _, s in said).most_common()))
    for i, s in said[: a.show]:
        print(f"  {i / STEPS_PER_S:7.1f}s  attempt {rows[i].get('attempt', '?'):>3}  {s}")


if __name__ == "__main__":
    main()
