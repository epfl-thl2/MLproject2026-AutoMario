"""
Runtime obstacle classifier + non-blocking voice callout helper for
assist_play.py and camera/cam_predict.py.
"""
import shutil
import subprocess
import tempfile
import time
import wave
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from object_detection.augmentation import val_tf
from object_detection.load_arch import ObstacleMobileNet

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_OBSTACLE_MODEL = ROOT_DIR / "trained_models" / "obst_detection" / "obstacle_mobilenet.pt"
DEFAULT_GROUND_MODEL = ROOT_DIR / "trained_models" / "ground_detection" / "ground_mobilenet.pt"
DEFAULT_SOUNDS_DIR = ROOT_DIR / "sounds"
AUDIO_MODES = ("copilot", "voice-jump", "voice-only", "beep-only")
AUDIO_EXTENSIONS = (".wav", ".mp3", ".ogg", ".m4a")


class ObstacleDetector:
    """Wraps a trained ObstacleMobileNet checkpoint for single-frame RGB inference."""

    def __init__(self, ckpt_path=DEFAULT_OBSTACLE_MODEL, gpu_id=-1):
        self.ckpt_path = Path(ckpt_path)
        if not self.ckpt_path.exists():
            raise FileNotFoundError(f"Obstacle model not found: {self.ckpt_path}")

        self.device = torch.device(f"cuda:{gpu_id}" if gpu_id >= 0 and torch.cuda.is_available() else "cpu")
        ckpt = torch.load(self.ckpt_path, map_location="cpu")
        self.classes = list(ckpt["classes"])

        self.model = ObstacleMobileNet(num_classes=len(self.classes), pretrained=False)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.to(self.device)
        self.model.eval()
        print(f"Loaded obstacle model {self.ckpt_path.name}: classes={self.classes} (device={self.device})")

    @torch.no_grad()
    def predict(self, rgb_frame):
        """Predict obstacle from an HxWx3 uint8 RGB numpy array -> (label, confidence)."""
        x = val_tf(Image.fromarray(rgb_frame)).unsqueeze(0).to(self.device)
        probs = torch.softmax(self.model(x), dim=1)[0]
        idx = int(probs.argmax().item())
        return self.classes[idx], float(probs[idx].item())


class GroundDetector(ObstacleDetector):
    """Reuses ObstacleMobileNet to classify whether Mario is on_ground vs in_air."""

    def __init__(self, ckpt_path=DEFAULT_GROUND_MODEL, gpu_id=-1):
        super().__init__(ckpt_path=ckpt_path, gpu_id=gpu_id)
        if "on_ground" not in self.classes:
            raise ValueError(f"Expected 'on_ground' class in checkpoint, got {self.classes}")
        self.on_ground_idx = self.classes.index("on_ground")

    @torch.no_grad()
    def predict(self, rgb_frame, thresh=0.5):
        """Return (is_on_ground, prob_on_ground) from an HxWx3 uint8 RGB numpy array."""
        x = val_tf(Image.fromarray(rgb_frame)).unsqueeze(0).to(self.device)
        probs = torch.softmax(self.model(x), dim=1)[0]
        p_ground = float(probs[self.on_ground_idx].item())
        return p_ground >= thresh, p_ground


def _decode_audio_pcm(path, sample_rate=44100, channels=1):
    """Decode any audio file (including AAC-in-MP4 .mp3) to float32 PCM via ffmpeg."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg not found in PATH")
    proc = subprocess.run(
        [
            ffmpeg,
            "-v",
            "error",
            "-i",
            str(path),
            "-f",
            "f32le",
            "-ac",
            str(channels),
            "-ar",
            str(sample_rate),
            "pipe:1",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def _pcm_to_pygame_sound(samples, mix_ch, volume=1.0):
    """Convert float32 mono PCM in [-1, 1] to a pygame.mixer.Sound."""
    import pygame

    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    if mix_ch == 2:
        pcm = np.column_stack([pcm, pcm])
    snd = pygame.sndarray.make_sound(np.ascontiguousarray(pcm))
    snd.set_volume(max(0.0, min(1.0, float(volume))))
    return snd


def _write_temp_wav(samples, sample_rate=44100, volume=1.0, prefix="mario_cue_"):
    """Write float32 mono PCM to a stereo 16-bit temporary WAV file."""
    clipped = np.clip(samples * max(0.0, min(1.0, float(volume))), -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    stereo = np.column_stack([pcm, pcm])
    tmp = tempfile.NamedTemporaryFile(prefix=prefix, suffix=".wav", delete=False)
    tmp.close()
    with wave.open(tmp.name, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(np.ascontiguousarray(stereo).tobytes())
    return Path(tmp.name)


def _load_pygame_sound(path, volume=1.0):
    """Load an audio file into pygame.mixer.Sound, falling back to ffmpeg for AAC/M4A files."""
    import pygame

    vol = max(0.0, min(1.0, float(volume)))
    try:
        snd = pygame.mixer.Sound(str(path))
        snd.set_volume(vol)
        return snd
    except pygame.error:
        init = pygame.mixer.get_init()
        if init is None or shutil.which("ffmpeg") is None:
            raise
        mix_freq, _, mix_ch = init
        samples = _decode_audio_pcm(path, sample_rate=mix_freq, channels=1)
        if samples.size == 0:
            raise pygame.error(f"ffmpeg decoded 0 samples from {path}")
        return _pcm_to_pygame_sound(samples, mix_ch, volume=vol)


def make_rising_jump_pcm(seconds=2.5, sample_rate=44100, f_start=330.0, f_end=988.0, tau=0.55):
    """Synthesize a clean band-limited NES 25%-pulse rising pitch glide for jump holds.

    Glides smoothly from E4 (330 Hz) upward toward B5 (988 Hz) so holding A longer
    intuitively sounds higher and longer, with gentle vibrato on sustained holds.
    """
    n = max(int(sample_rate * seconds), 2)
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    frac = 1.0 - np.exp(-t / float(tau))
    freq = f_start * np.power(f_end / f_start, frac)

    # Add gentle vibrato once sustained past 250 ms
    vib_amt = np.clip((t - 0.25) / 0.30, 0.0, 1.0)
    freq = freq * (1.0 + 0.008 * vib_amt * np.sin(2.0 * np.pi * 6.5 * t))

    phase = np.cumsum(2.0 * np.pi * freq / float(sample_rate))

    # Band-limited 25% duty cycle NES pulse wave (first 5 harmonics) + warm fundamental
    pulse = np.zeros(n, dtype=np.float64)
    for k in range(1, 6):
        pulse += (2.0 / (k * np.pi)) * np.sin(k * np.pi * 0.25) * np.cos(k * phase)
    sig = 0.75 * pulse + 0.35 * np.sin(phase)

    # Equal-loudness taper as pitch climbs + click-free fades
    sig *= 1.0 - 0.25 * frac
    fade_in = min(int(0.005 * sample_rate), n // 2)
    fade_out = min(int(0.030 * sample_rate), n // 2)
    if fade_in > 0:
        sig[:fade_in] *= np.linspace(0.0, 1.0, fade_in)
    if fade_out > 0:
        sig[-fade_out:] *= np.linspace(1.0, 0.0, fade_out)

    # Normalize peak to ~0.95 so caller controls final gain via volume
    peak = float(np.max(np.abs(sig)))
    if peak > 1e-6:
        sig = sig * (0.95 / peak)
    return sig.astype(np.float32)


def make_release_pop_pcm(seconds=0.042, sample_rate=44100, f_start=880.0, f_end=420.0):
    """Synthesize a short, crisp descending pop played when the jump cue is released."""
    n = max(int(sample_rate * seconds), 2)
    frac = np.linspace(0.0, 1.0, n, dtype=np.float64)
    freq = f_start * np.power(f_end / f_start, frac)
    phase = np.cumsum(2.0 * np.pi * freq / float(sample_rate))
    env = np.exp(-5.5 * frac) * (1.0 - frac)
    fade_in = min(int(0.002 * sample_rate), n // 2)
    if fade_in > 0:
        env[:fade_in] *= np.linspace(0.0, 1.0, fade_in)
    sig = np.sin(phase) * env
    peak = float(np.max(np.abs(sig)))
    if peak > 1e-6:
        sig = sig * (0.85 / peak)
    return sig.astype(np.float32)


class RisingJumpCue:
    """Plays an NES rising pitch glide on ch_hold while A is held, and a crisp pop on release."""

    def __init__(self, glide_snd, pop_snd, ch_hold, ch_pop=None, temp_files=()):
        self.glide_snd = glide_snd
        self.pop_snd = pop_snd
        self.ch_hold = ch_hold
        self.ch_pop = ch_pop
        self._temp_files = [Path(p) for p in temp_files]

    def start(self):
        if self.ch_pop is not None and self.ch_pop is not self.ch_hold:
            self.ch_pop.stop()
        if self.ch_hold is not None and self.glide_snd is not None:
            self.ch_hold.play(self.glide_snd, loops=0)

    def release(self):
        if self.ch_hold is not None:
            self.ch_hold.fadeout(18)
        if self.ch_pop is not None and self.ch_pop is not self.ch_hold:
            if self.pop_snd is not None:
                self.ch_pop.play(self.pop_snd, loops=0)
        elif self.ch_hold is not None and self.pop_snd is not None:
            self.ch_hold.play(self.pop_snd, loops=0)

    def stop(self):
        if self.ch_hold is not None:
            self.ch_hold.fadeout(20)
        if self.ch_pop is not None and self.ch_pop is not self.ch_hold:
            self.ch_pop.stop()

    def close(self):
        self.stop()
        for path in self._temp_files:
            path.unlink(missing_ok=True)
        self._temp_files.clear()


def make_rising_jump_cue(ch_hold, ch_pop=None, seconds=2.5, volume=0.10, use_pygame=True):
    """Create a RisingJumpCue backed by pygame.mixer or temp WAV files."""
    # Scale slightly vs raw square wave so perceived loudness matches --volume
    glide_vol = max(0.0, min(1.0, float(volume) * 1.4))
    pop_vol = max(0.0, min(1.0, float(volume) * 1.15))

    if use_pygame:
        import pygame

        init = pygame.mixer.get_init()
        if not init:
            return None
        mix_freq, _, mix_ch = init
        glide_pcm = make_rising_jump_pcm(seconds=seconds, sample_rate=mix_freq)
        pop_pcm = make_release_pop_pcm(sample_rate=mix_freq)
        glide_snd = _pcm_to_pygame_sound(glide_pcm, mix_ch, volume=glide_vol)
        pop_snd = _pcm_to_pygame_sound(pop_pcm, mix_ch, volume=pop_vol)
        return RisingJumpCue(glide_snd, pop_snd, ch_hold=ch_hold, ch_pop=ch_pop)

    sr = 44100
    glide_pcm = make_rising_jump_pcm(seconds=seconds, sample_rate=sr)
    pop_pcm = make_release_pop_pcm(sample_rate=sr)
    glide_wav = _write_temp_wav(glide_pcm, sample_rate=sr, volume=glide_vol, prefix="mario_glide_")
    pop_wav = _write_temp_wav(pop_pcm, sample_rate=sr, volume=pop_vol, prefix="mario_pop_")
    return RisingJumpCue(glide_wav, pop_wav, ch_hold=ch_hold, ch_pop=ch_pop, temp_files=(glide_wav, pop_wav))


def find_obstacle_sound_files(sounds_dir, classes):
    """Map each non-'none' class to its matching audio file path in sounds_dir."""
    sounds_dir = Path(sounds_dir)
    paths = {}
    for cls in classes:
        if cls == "none":
            continue
        found = None
        for ext in AUDIO_EXTENSIONS:
            candidate = sounds_dir / f"{cls}{ext}"
            if candidate.exists():
                found = candidate
                break
        if found is None:
            print(f"WARNING: no audio clip found for obstacle '{cls}' in {sounds_dir}")
        else:
            paths[cls] = found
    return paths


def load_obstacle_sounds(sounds_dir, classes, volume=1.0):
    """Load <class>.wav / .mp3 / .ogg / .m4a clips from sounds_dir using pygame.mixer."""
    import pygame

    sounds = {}
    for cls, found in find_obstacle_sound_files(sounds_dir, classes).items():
        try:
            sounds[cls] = _load_pygame_sound(found, volume=volume)
            print(f"Loaded obstacle sound '{cls}' <- {found.name}")
        except (pygame.error, RuntimeError, subprocess.CalledProcessError) as e:
            print(f"WARNING: failed to load {found}: {e}")
    return sounds


def make_temp_beep_wav(seconds=2.0, hz=700, volume=0.10, sample_rate=44100):
    """Create a temporary 700 Hz square-wave WAV for the subprocess fallback player."""
    n = max(int(sample_rate * seconds), 2)
    wave_data = np.sign(np.sin(2 * np.pi * hz * np.arange(n) / sample_rate))
    pcm = (wave_data * volume * 32767).astype(np.int16)
    stereo = np.column_stack([pcm, pcm])
    tmp = tempfile.NamedTemporaryFile(prefix="mario_beep_", suffix=".wav", delete=False)
    tmp.close()
    with wave.open(tmp.name, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(np.ascontiguousarray(stereo).tobytes())
    return Path(tmp.name)


class SubprocessAudioChannel:
    """Non-blocking fallback channel using paplay / pw-play / aplay when pygame.mixer is unavailable."""

    def __init__(self):
        self.player = None
        for cmd in ("paplay", "pw-play", "aplay"):
            if shutil.which(cmd):
                self.player = cmd
                break
        self._proc = None

    def play(self, sound_path, loops=0):
        if self.player is None or sound_path is None:
            return
        self.stop()
        try:
            self._proc = subprocess.Popen(
                [self.player, str(sound_path)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError:
            self._proc = None

    def fadeout(self, _ms=0):
        self.stop()

    def stop(self):
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
        self._proc = None


class ObstacleAnnouncer:
    """Tracks recent obstacle detections (for voice-jump) and debounces early callouts (for copilot / voice-only)."""

    def __init__(self, sounds, channel, conf_thresh=0.75, confirm_steps=2, cooldown_s=1.5, memory_s=0.45):
        self.sounds = sounds
        self.channel = channel
        self.conf_thresh = float(conf_thresh)
        self.confirm_steps = max(1, int(confirm_steps))
        self.cooldown_s = float(cooldown_s)
        self.memory_s = float(memory_s)
        self.reset()

    def reset(self):
        self.streak_label = "none"
        self.streak_count = 0
        self.last_spoken_label = "none"
        self.last_spoken_time = 0.0
        self.last_seen_label = "none"
        self.last_seen_time = 0.0

    def observe(self, label, conf):
        """Record a confident obstacle sighting without playing audio (used by voice-jump)."""
        if label != "none" and conf >= self.conf_thresh:
            self.last_seen_label = label
            self.last_seen_time = time.monotonic()

    def recent_obstacle(self):
        """Return the most recent confident obstacle within memory_s, or 'none'."""
        if self.last_seen_label != "none" and (time.monotonic() - self.last_seen_time) <= self.memory_s:
            return self.last_seen_label
        return "none"

    def update(self, label, conf):
        """Feed one prediction in copilot / voice-only mode; returns True if an announcement clip was triggered."""
        self.observe(label, conf)
        if label == "none" or conf < self.conf_thresh:
            self.streak_label = "none"
            self.streak_count = 0
            return False

        if label == self.streak_label:
            self.streak_count += 1
        else:
            self.streak_label = label
            self.streak_count = 1

        now = time.monotonic()
        same_on_cooldown = (
            label == self.last_spoken_label
            and (now - self.last_spoken_time) < self.cooldown_s
        )

        if self.streak_count >= self.confirm_steps and not same_on_cooldown:
            snd = self.sounds.get(label)
            if snd is not None and self.channel is not None:
                self.channel.play(snd)
            self.last_spoken_label = label
            self.last_spoken_time = now
            return True
        return False
