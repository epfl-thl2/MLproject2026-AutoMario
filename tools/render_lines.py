"""
Render the narrator's line bank (camera/narrator/lines.yaml) to audio clips + manifest.json.

    python tools/render_lines.py                       # macOS `say` placeholder voice
    python tools/render_lines.py --backend espeak      # Linux (espeak-ng / espeak)
    python tools/render_lines.py --backend silent      # silent clips of realistic length (testing)
    python tools/render_lines.py --say-voice Samantha  # pick another macOS voice

Clips are cached by (backend, voice, text): editing lines.yaml and re-running only renders
what changed. Every clip is trimmed, loudness-matched and faded so lines sound consistent
next to the jump tone. Later, GPT-SoVITS becomes one more backend here; the game reads only
manifest.json, so nothing else changes.

Needs PyYAML:  pip install pyyaml
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LINES = ROOT / "camera" / "narrator" / "lines.yaml"
OUT = ROOT / "sounds" / "narrator"
TARGET_RMS_DBFS = -20.0
PEAK_LIMIT = 0.89
FADE_MS = 15


# ----------------------------------------------------------------- backends
def tts_say(text, path, voice, rate):
    cmd = ["say", "-r", str(rate)]
    if voice:
        cmd += ["-v", voice]
    cmd += ["--file-format=WAVE", "--data-format=LEI16@22050", "-o", str(path), text]
    subprocess.run(cmd, check=True)


def tts_espeak(text, path, voice, rate):
    exe = shutil.which("espeak-ng") or shutil.which("espeak")
    if not exe:
        raise SystemExit("espeak-ng / espeak not found")
    subprocess.run([exe, "-s", str(int(rate * 0.85)), "-w", str(path), text], check=True)


def tts_silent(text, path, voice, rate):
    sr = 22050
    n = int(sr * (0.3 + 0.065 * len(text)))
    write_wav(path, np.zeros(n, np.float32), sr)


BACKENDS = {"say": tts_say, "espeak": tts_espeak, "silent": tts_silent}


# -------------------------------------------------------------------- audio
def read_wav(path):
    with wave.open(str(path), "rb") as w:
        sr, ch, sw, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        raw = w.readframes(n)
    if sw != 2:
        raise ValueError(f"{path}: expected 16-bit audio")
    x = np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(1)
    return x, sr


def write_wav(path, x, sr):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (np.clip(x, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(data.tobytes())


def polish(x, sr):
    """Trim silence, match loudness, limit peaks, short fades."""
    if len(x) == 0 or not np.any(x):
        return x
    env = np.abs(x)
    thr = max(0.01, env.max() * 0.02)
    idx = np.flatnonzero(env > thr)
    pad = int(0.03 * sr)
    x = x[max(0, idx[0] - pad): idx[-1] + pad]
    rms = np.sqrt(np.mean(x ** 2)) + 1e-9
    x = x * (10 ** (TARGET_RMS_DBFS / 20) / rms)
    peak = np.abs(x).max()
    if peak > PEAK_LIMIT:
        x = x * (PEAK_LIMIT / peak)
    f = min(int(FADE_MS / 1000 * sr), len(x) // 2)
    if f > 0:
        x[:f] *= np.linspace(0, 1, f)
        x[-f:] *= np.linspace(1, 0, f)
    return x


# ------------------------------------------------------------------- render
def expand(event_cfg):
    """lines.yaml entries -> list of (text, slot)."""
    out = []
    slots = event_cfg.get("slots")
    for entry in event_cfg.get("lines", []):
        if isinstance(entry, dict):
            out.append((entry["text"], entry.get("slot")))
        elif "{n}" in entry and slots:
            out += [(entry.replace("{n}", str(n)), n) for n in slots]
        else:
            out.append((entry, None))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lines", default=str(LINES))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--backend", choices=sorted(BACKENDS), default="say" if sys.platform == "darwin" else "espeak")
    ap.add_argument("--say-voice", default=None, help="override settings.say_voice")
    ap.add_argument("--rate", type=int, default=None, help="override settings.say_rate")
    ap.add_argument("--only", nargs="*", default=None, help="only these events (others keep their clips)")
    a = ap.parse_args()

    try:
        import yaml
    except ImportError:
        raise SystemExit("PyYAML missing:  pip install pyyaml")
    cfg = yaml.safe_load(Path(a.lines).read_text())
    settings = cfg.get("settings", {})
    voice = a.say_voice or settings.get("say_voice")
    rate = a.rate or settings.get("say_rate", 200)

    if a.backend == "say":
        if not shutil.which("say"):
            raise SystemExit("`say` not found (macOS only) - use --backend espeak or silent")
        voices = subprocess.run(["say", "-v", "?"], capture_output=True, text=True).stdout
        if voice and not any(line.split()[0] == voice for line in voices.splitlines() if line.strip()):
            print(f"Voice '{voice}' not installed - using the system default voice")
            voice = None
    else:
        voice = None if a.backend == "silent" else voice

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"
    old = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"events": {}}
    tts = BACKENDS[a.backend]
    manifest = {"backend": a.backend, "voice": voice, "events": {}}
    made = reused = 0

    with tempfile.TemporaryDirectory() as tmp:
        for name, ev in cfg["events"].items():
            meta = {k: ev[k] for k in ("priority", "expiry_s", "cooldown_s", "chance", "weight", "group") if k in ev}
            if a.only is not None and name not in a.only and name in old["events"]:
                manifest["events"][name] = {**old["events"][name], **meta}
                continue
            clips = []
            for text, slot in expand(ev):
                key = hashlib.sha1(f"{a.backend}|{voice}|{rate}|{text}".encode()).hexdigest()[:10]
                rel = Path(name) / f"{key}.wav"
                dst = out / rel
                if dst.exists():
                    reused += 1
                else:
                    raw = Path(tmp) / f"{key}.wav"
                    tts(text, raw, voice, rate)
                    x, sr = read_wav(raw)
                    write_wav(dst, polish(x, sr), sr)
                    made += 1
                x, sr = read_wav(dst)
                clips.append({"text": text, "slot": slot, "file": rel.as_posix(),
                              "duration": round(len(x) / sr, 3)})
            manifest["events"][name] = {**meta, "clips": clips}
            print(f"  {name:<16} {len(clips):3d} clips", flush=True)

    manifest_path.write_text(json.dumps(manifest, indent=1))
    print(f"\n{made} rendered, {reused} reused -> {manifest_path}")


if __name__ == "__main__":
    main()
