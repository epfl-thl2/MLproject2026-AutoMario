"""
Turn a recording (local file or a YouTube section) into a clean ~10 s voice reference
for cloning. Chatterbox only uses the first 10 s of a reference, so it should be DENSE,
clean speech that starts on a word.

Writes sounds/voices/<name>/:
    clean.wav            the whole cleaned recording (mono 24 kHz, loudness-normalised)
    ref.wav, ref2.wav, ref3.wav   the three best 10 s candidates (best first) - listen and
                                  keep the one that sounds most like the voice you want;
                                  voices.yaml points at ref.wav by default
"""
import argparse
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT_ROOT = ROOT / "sounds" / "voices"
SR = 24000
FRAME = 0.02  # VAD frame, seconds


def run(cmd):
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def to_seconds(t):
    if t is None:
        return None
    parts = [float(p) for p in str(t).split(":")]
    s = 0.0
    for p in parts:
        s = s * 60 + p
    return s


def fetch(url, start, end, dst):
    if not shutil.which("yt-dlp"):
        raise SystemExit("yt-dlp not found:  pip install yt-dlp")
    cmd = ["yt-dlp", "-q", "-x", "--audio-format", "wav", "-o", str(dst.with_suffix(".%(ext)s")), url]
    if start is not None or end is not None:
        a, b = to_seconds(start) or 0, to_seconds(end)
        cmd[1:1] = ["--download-sections", f"*{a}-{b if b is not None else 'inf'}", "--force-keyframes-at-cuts"]
    subprocess.run(cmd, check=True)
    return dst.with_suffix(".wav")


def clean(src, dst, start=None, end=None):
    """Decode anything ffmpeg reads -> mono 24 kHz, rumble cut, loudness-normalised."""
    cmd = ["ffmpeg", "-y", "-v", "error"]
    if start is not None:
        cmd += ["-ss", str(to_seconds(start))]
    if end is not None:
        cmd += ["-to", str(to_seconds(end))]
    cmd += ["-i", str(src), "-ac", "1", "-ar", str(SR),
            "-af", "highpass=f=70,loudnorm=I=-20:TP=-2:LRA=11", str(dst)]
    run(cmd)


def demucs_vocals(src, workdir):
    try:
        subprocess.run([sys.executable, "-m", "demucs", "--two-stems", "vocals", "-o", str(workdir), str(src)],
                       check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        raise SystemExit("demucs failed - install it with  pip install demucs  (or drop --demucs)")
    return next(Path(workdir).rglob("vocals.wav"))


def read(path):
    with wave.open(str(path), "rb") as w:
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
        return x, w.getframerate()


def write(path, x, sr):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())


def speech_mask(x, sr):
    n = int(FRAME * sr)
    frames = x[: len(x) // n * n].reshape(-1, n)
    db = 20 * np.log10(np.sqrt((frames ** 2).mean(1)) + 1e-9)
    thr = max(np.percentile(db, 90) - 25, np.percentile(db, 10) + 6)
    m = db > thr
    # close tiny gaps (< 0.1 s) and drop tiny blips (< 0.1 s)
    k = int(0.1 / FRAME)
    for val in (True, False):
        runs = np.flatnonzero(np.diff(np.r_[~val, m == val, ~val].astype(int)))
        for a, b in zip(runs[::2], runs[1::2]):
            if b - a < k and 0 < a and b < len(m):
                m[a:b] = not val
    return m, n


def compact(x, mask, n, max_pause=0.25):
    """Shorten pauses longer than max_pause so 10 s holds as much speech as possible."""
    keep = np.ones(len(mask), bool)
    runs = np.flatnonzero(np.diff(np.r_[1, mask.astype(int), 1]))
    lim = int(max_pause / FRAME)
    for a, b in zip(runs[::2], runs[1::2]):  # silent runs
        if b - a > lim:
            keep[a + lim // 2: b - lim // 2] = False
    idx = np.repeat(keep, n)
    return x[: len(idx)][idx], mask[keep]


def dominant_speaker(x, sr, mask, win_s=1.5):
    """Keep speech from the speaker with the most talking time (interviews have 2+ voices).
    Embeds 1.5 s windows with Chatterbox's voice encoder (or MFCC statistics as a fallback),
    splits them into 2 groups and keeps the bigger one if the voices clearly differ."""
    import librosa
    from sklearn.cluster import KMeans

    step = int(win_s / FRAME)
    starts = [i for i in range(0, len(mask) - step, step // 2) if mask[i:i + step].mean() > 0.7]
    if len(starts) < 6:
        return mask
    n = int(FRAME * sr)
    segs = [x[i * n:(i + step) * n] for i in starts]
    try:
        from chatterbox.models.voice_encoder import VoiceEncoder
        from huggingface_hub import hf_hub_download
        import torch
        ve = VoiceEncoder()
        ve.load_state_dict(torch.load(hf_hub_download("ResembleAI/chatterbox", "ve.pt"),
                                      map_location="cpu", weights_only=True))
        ve.eval()
        segs16 = [librosa.resample(s, orig_sr=sr, target_sr=16000) for s in segs]
        emb = np.stack([ve.embeds_from_wavs([s], sample_rate=16000)[0] for s in segs16])
        how, min_sep = "voice encoder", 0.25
    except Exception as e:  # no chatterbox / weights: MFCC statistics
        feats = [librosa.feature.mfcc(y=s, sr=sr, n_mfcc=20) for s in segs]
        emb = np.stack([np.r_[f.mean(1), f.std(1)] for f in feats])
        emb = (emb - emb.mean(0)) / (emb.std(0) + 1e-9)
        how, min_sep = f"MFCC fallback ({e.__class__.__name__})", 0.5
    emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9)
    km = KMeans(2, n_init=10, random_state=0).fit(emb)
    c = km.cluster_centers_ / np.linalg.norm(km.cluster_centers_, axis=1, keepdims=True)
    sep = 1 - float(c[0] @ c[1])
    counts = np.bincount(km.labels_, minlength=2)
    if sep < min_sep or counts.min() < 3:
        print(f"  speaker filter ({how}): one voice only (separation {sep:.2f}) - keeping all speech")
        return mask
    keep = np.zeros_like(mask)
    for i, lab in zip(starts, km.labels_):
        if lab == np.argmax(counts):
            keep[i:i + step] = True
    print(f"  speaker filter ({how}): 2 voices (separation {sep:.2f}), keeping the main one "
          f"({counts.max()} of {counts.sum()} windows)")
    return mask & keep


def best_windows(mask, length_s=10.0, k=3):
    w = int(length_s / FRAME)
    if len(mask) <= w:
        return [0]
    score = np.convolve(mask.astype(float), np.ones(w), "valid")
    picks = []
    for i in np.argsort(-score):
        if not mask[i]:            # must start on speech
            continue
        if all(abs(i - p) >= w for p in picks):
            picks.append(int(i))
        if len(picks) == k:
            break
    return picks or [int(np.argmax(score))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--file")
    g.add_argument("--url")
    ap.add_argument("--start", help="e.g. 3:33")
    ap.add_argument("--end", help="e.g. 4:04")
    ap.add_argument("--demucs", action="store_true", help="remove music/effects first (pip install demucs)")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--speaker", choices=["all", "dominant"], default="all",
                    help="dominant = keep only the voice that talks most (interviews)")
    a = ap.parse_args()
    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg not found (macOS: brew install ffmpeg)")

    out = OUT_ROOT / a.name
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        if a.url:
            src = fetch(a.url, a.start, a.end, tmp / "download")
            cut = (None, None)  # already cut by yt-dlp
        else:
            src = Path(a.file).expanduser()
            cut = (a.start, a.end)
        if a.demucs:
            mid = tmp / "pre.wav"
            run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-ac", "2", "-ar", "44100", str(mid)])
            src = demucs_vocals(mid, tmp / "demucs")
        clean(src, out / "clean.wav", *cut)

    x, sr = read(out / "clean.wav")
    mask, n = speech_mask(x, sr)
    if a.speaker == "dominant":
        mask = dominant_speaker(x, sr, mask)
        x = x[: len(mask) * n] * np.repeat(mask, n)  # silence the other speakers
    xc, mc = compact(x, mask, n)
    print(f"{a.name}: {len(x) / sr:.1f} s recorded, {mask.mean() * len(x) / sr:.1f} s of speech")
    for j, i in enumerate(best_windows(mc, a.seconds)):
        seg = xc[i * n: i * n + int(a.seconds * sr)].copy()
        f = int(0.01 * sr)
        seg[-f:] *= np.linspace(1, 0, f)
        name = "ref.wav" if j == 0 else f"ref{j + 1}.wav"
        write(out / name, seg, sr)
        speech = mc[i: i + int(a.seconds / FRAME)].mean()
        print(f"  {name}: {len(seg) / sr:.1f} s, {speech:.0%} speech  (from ~{i * FRAME:.0f} s into the compacted audio)")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
