"""
Render the narrator's line bank to audio clips + manifest.json, per language and voice.

    python tools/render_lines.py                                   # English, macOS `say` placeholder
    python tools/render_lines.py --lang sv                         # Swedish placeholder (say voice Alva)
    python tools/render_lines.py --backend chatterbox --lang en --voice all     # cloned voices
    python tools/render_lines.py --backend chatterbox --lang sv --voice zlatan
    python tools/render_lines.py --backend espeak | silent         # Linux / testing

Output: sounds/narrator/<lang>/<voice>/  (voice = "say" | "espeak" | "silent" | a name from
voices.yaml). The game picks it with --lang / --voice.

Clips are cached by (backend, voice settings, text): after editing lines.yaml only the changed
lines are rendered again. Every clip is trimmed, loudness-matched and faded.

Chatterbox (zero-shot voice cloning, English + Swedish + ~20 more) runs best in its own venv:
    python -m venv .venv-voice && source .venv-voice/bin/activate
    pip install chatterbox-tts pyyaml "setuptools<81"
The first run downloads the model (~3 GB) from Hugging Face. Uses Apple GPU (mps) / CUDA if present.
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
NARR = ROOT / "camera" / "narrator"
OUT = ROOT / "sounds" / "narrator"
TARGET_RMS_DBFS = -20.0
PEAK_LIMIT = 0.89
FADE_MS = 15
META_KEYS = ("priority", "expiry_s", "cooldown_s", "chance", "weight", "group")


# ------------------------------------------------------------------ numbers
_EN = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen " \
      "sixteen seventeen eighteen nineteen".split()
_EN_T = {20: "twenty", 30: "thirty", 40: "forty", 50: "fifty"}
_SV = "noll ett två tre fyra fem sex sju åtta nio tio elva tolv tretton fjorton femton " \
      "sexton sjutton arton nitton".split()
_SV_T = {20: "tjugo", 30: "trettio", 40: "fyrtio", 50: "femtio"}


def number_words(n, lang):
    small, tens, join = (_SV, _SV_T, "") if lang == "sv" else (_EN, _EN_T, "-")
    if n < 20:
        return small[n]
    t, u = divmod(n, 10)
    if t * 10 not in tens:
        return str(n)
    return tens[t * 10] + (join + small[u] if u else "")


# ----------------------------------------------------------------- backends
class Say:
    def __init__(self, voice, rate):
        if not shutil.which("say"):
            raise SystemExit("`say` not found (macOS only) - use --backend espeak or silent")
        voices = subprocess.run(["say", "-v", "?"], capture_output=True, text=True).stdout
        if voice and not any(line.split()[0] == voice for line in voices.splitlines() if line.strip()):
            print(f"Voice '{voice}' not installed (System Settings > Accessibility > Spoken Content) "
                  f"- using the default voice")
            voice = None
        self.voice, self.rate = voice, rate
        self.key = f"say|{voice}|{rate}"

    def render(self, text, path):
        cmd = ["say", "-r", str(self.rate)] + (["-v", self.voice] if self.voice else [])
        subprocess.run(cmd + ["--file-format=WAVE", "--data-format=LEI16@22050", "-o", str(path), text], check=True)
        return read_wav(path)


class Espeak:
    def __init__(self, lang, rate):
        self.exe = shutil.which("espeak-ng") or shutil.which("espeak")
        if not self.exe:
            raise SystemExit("espeak-ng / espeak not found")
        self.lang, self.rate = lang, rate
        self.key = f"espeak|{lang}|{rate}"

    def render(self, text, path):
        subprocess.run([self.exe, "-v", self.lang, "-s", str(int(self.rate * 0.85)), "-w", str(path), text], check=True)
        return read_wav(path)


class Silent:
    key = "silent"

    def render(self, text, path):
        return np.zeros(int(22050 * (0.3 + 0.065 * len(text))), np.float32), 22050


class Chatterbox:
    _model = None

    def __init__(self, lang, voice_cfg, name, device=None):
        ref = ROOT / voice_cfg["ref"]
        if not ref.exists():
            raise SystemExit(f"Reference for '{name}' missing: {ref}\n"
                             f"Make it with tools/prepare_voice.py (see the source in voices.yaml)")
        self.lang, self.ref = lang, ref
        self.exaggeration = float(voice_cfg.get("exaggeration", 0.5))
        self.cfg_weight = float(voice_cfg.get("cfg_weight", 0.5))
        self.temperature = float(voice_cfg.get("temperature", 0.8))
        ref_hash = hashlib.sha1(ref.read_bytes()).hexdigest()[:8]
        self.key = f"cbx|{lang}|{ref_hash}|{self.exaggeration}|{self.cfg_weight}|{self.temperature}"
        if Chatterbox._model is None:
            try:
                import torch
                from chatterbox.mtl_tts import ChatterboxMultilingualTTS
            except ImportError:
                raise SystemExit("chatterbox-tts missing - see the setup notes at the top of this file")
            dev = device or ("cuda" if torch.cuda.is_available()
                             else "mps" if torch.backends.mps.is_available() else "cpu")
            print(f"Loading Chatterbox Multilingual on {dev} (first time downloads the model)...", flush=True)
            Chatterbox._model = ChatterboxMultilingualTTS.from_pretrained(device=dev)
        self.model = Chatterbox._model
        self.model.prepare_conditionals(str(ref), exaggeration=self.exaggeration)

    def render(self, text, path):
        wav = self.model.generate(text, language_id=self.lang, exaggeration=self.exaggeration,
                                  cfg_weight=self.cfg_weight, temperature=self.temperature)
        return wav.squeeze(0).cpu().numpy().astype(np.float32), self.model.sr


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
    x = x[max(0, idx[0] - pad): idx[-1] + pad].copy()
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


# ------------------------------------------------------------------- lines
def load_lines(path):
    import yaml
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if "inherit" in cfg:  # e.g. Swedish lines reuse the English timing settings
        base = load_lines(Path(path).with_name(cfg["inherit"]))
        events = {}
        for name, ev in base["events"].items():
            merged = {k: v for k, v in ev.items() if k != "lines"}
            merged.update(cfg["events"].get(name, {}))
            merged.setdefault("lines", ev.get("lines", []))
            events[name] = merged
        cfg = {"settings": {**base.get("settings", {}), **cfg.get("settings", {})}, "events": events}
    return cfg


def expand(event_cfg, lang, spell):
    """lines.yaml entries -> list of (text, slot)."""
    out = []
    slots = event_cfg.get("slots")
    for entry in event_cfg.get("lines", []):
        if isinstance(entry, dict):
            out.append((entry["text"], entry.get("slot")))
        elif "{n}" in entry and slots:
            for n in slots:
                word = number_words(n, lang) if spell else str(n)
                text = entry.replace("{n}", word)
                out.append((text[0].upper() + text[1:], n))
        else:
            out.append((entry, None))
    return out


def render_voice(backend, lang, voice_name, cfg, out, only):
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"
    old = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"events": {}}
    spell = isinstance(backend, Chatterbox)
    manifest = {"lang": lang, "voice": voice_name, "backend": backend.key.split("|")[0], "events": {}}
    made = reused = 0
    with tempfile.TemporaryDirectory() as tmp:
        for name, ev in cfg["events"].items():
            meta = {k: ev[k] for k in META_KEYS if k in ev}
            if only is not None and name not in only and name in old["events"]:
                manifest["events"][name] = {**old["events"][name], **meta}
                continue
            clips = []
            for text, slot in expand(ev, lang, spell):
                key = hashlib.sha1(f"{backend.key}|{text}".encode()).hexdigest()[:10]
                rel = Path(name) / f"{key}.wav"
                dst = out / rel
                if dst.exists():
                    reused += 1
                else:
                    x, sr = backend.render(text, Path(tmp) / f"{key}.wav")
                    write_wav(dst, polish(x, sr), sr)
                    made += 1
                    print(f"    {name}: {text}", flush=True)
                x, sr = read_wav(dst)
                clips.append({"text": text, "slot": slot, "file": rel.as_posix(),
                              "duration": round(len(x) / sr, 3)})
            manifest["events"][name] = {**meta, "clips": clips}
    manifest_path.write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    print(f"  {lang}/{voice_name}: {made} rendered, {reused} reused -> {manifest_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="en", help="en | sv (see voices.yaml)")
    ap.add_argument("--backend", choices=["say", "espeak", "silent", "chatterbox"],
                    default="say" if sys.platform == "darwin" else "espeak")
    ap.add_argument("--voice", default=None, help="chatterbox: a name from voices.yaml, or 'all' (default)")
    ap.add_argument("--lines", default=None, help="override the lines file")
    ap.add_argument("--voices", default=str(NARR / "voices.yaml"))
    ap.add_argument("--say-voice", default=None, help="say backend: override the macOS voice")
    ap.add_argument("--rate", type=int, default=None)
    ap.add_argument("--device", default=None, help="chatterbox: cpu | mps | cuda (default: best available)")
    ap.add_argument("--only", nargs="*", default=None, help="only these events (others keep their clips)")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()

    try:
        import yaml
    except ImportError:
        raise SystemExit("PyYAML missing:  pip install pyyaml")
    cast = yaml.safe_load(Path(a.voices).read_text(encoding="utf-8"))["languages"]
    if a.lang not in cast:
        raise SystemExit(f"Unknown --lang {a.lang}; voices.yaml has: {', '.join(cast)}")
    lines_file = Path(a.lines) if a.lines else NARR / cast[a.lang]["lines"]
    cfg = load_lines(lines_file)
    settings = cfg.get("settings", {})
    rate = a.rate or settings.get("say_rate", 200)
    out_root = Path(a.out) / a.lang

    if a.backend == "chatterbox":
        voices = cast[a.lang]["voices"]
        names = list(voices) if a.voice in (None, "all") else [a.voice]
        for n in names:
            if n not in voices:
                raise SystemExit(f"No voice '{n}' for {a.lang} in voices.yaml ({', '.join(voices)})")
            print(f"== {a.lang}/{n}", flush=True)
            render_voice(Chatterbox(a.lang, voices[n], n, a.device), a.lang, n, cfg, out_root / n, a.only)
        return
    if a.backend == "say":
        backend, name = Say(a.say_voice or settings.get("say_voice"), rate), "say"
    elif a.backend == "espeak":
        backend, name = Espeak(a.lang, rate), "espeak"
    else:
        backend, name = Silent(), "silent"
    render_voice(backend, a.lang, a.voice or name, cfg, out_root / (a.voice or name), a.only)


if __name__ == "__main__":
    main()
