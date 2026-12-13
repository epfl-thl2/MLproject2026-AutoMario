"""CSV logger: one row per agent step. Columns are fixed by the first row written."""
import csv
import time
from pathlib import Path


def resolve_log_path(arg, prefix):
    """--log-csv given without a value -> logs/<prefix>_YYYYmmdd_HHMMSS.csv"""
    if arg in (None, ""):
        return None
    if arg == "auto":
        return Path("logs") / f"{prefix}_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    return Path(arg)


class SignalLogger:
    def __init__(self, path, flush_every=30):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(self.path, "w", newline="")
        self._w = None
        self._n = 0
        self.flush_every = flush_every
        self.t0 = time.monotonic()

    def write(self, row):
        row = dict(row)
        row.setdefault("t", round(time.monotonic() - self.t0, 4))
        logits = row.pop("logits", None)
        if logits is not None:
            for i, v in enumerate(logits):
                row[f"logit_{i}"] = round(float(v), 4)
        for k, v in row.items():
            if isinstance(v, float):
                row[k] = round(v, 5)
            elif isinstance(v, bool):
                row[k] = int(v)
        if self._w is None:
            fields = ["t"] + [k for k in row if k != "t"]
            self._w = csv.DictWriter(self._f, fieldnames=fields, extrasaction="ignore")
            self._w.writeheader()
        self._w.writerow(row)
        self._n += 1
        if self._n % self.flush_every == 0:
            self._f.flush()

    def close(self):
        if not self._f.closed:
            self._f.flush()
            self._f.close()
            print(f"Signal log: {self.path} ({self._n} rows)")
