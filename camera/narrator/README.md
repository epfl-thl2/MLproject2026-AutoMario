# Narrator

A commentator that talks about the game in one ear while the jump tone guides the player
in the other. It works from what a camera sees (the screen) plus the model's outputs,
so it uses **no RAM**: the same code runs in `camera/cam_predict.py` and `assist_play.py`.

```
frame + model output ─► signals.py ─► events.py ─► director.py ─► audio.py (voice ear)
                                                      ▲
                          lines.yaml ─► tools/render_lines.py ─► sounds/narrator/manifest.json
```

## Quick start

```bash
pip install pyyaml                       # only needed for rendering
python tools/render_lines.py             # macOS `say` placeholder voice -> sounds/narrator/
python assist_play.py --model trained_models/original.dat --log          # emulator
python camera/cam_predict.py --model trained_models/original.dat --level 1-1 --log   # camera
```

`sounds/` is in `.gitignore`, so everyone renders the clips once on their own machine.

**Camera:** start the script while the level start is on screen (the first frame becomes the
"level start" reference), or press **S** when it is. Pass `--level 1-1` so the narrator can
tell a level clear from a death. Without it, resets get neutral "here we go again" lines.

## Options (both scripts)

| Flag | Default | |
|---|---|---|
| `--narrator on/off` | on | voice on or off (events are still logged) |
| `--chatty quiet/normal/chatty` | normal | gap between lines and how often filler plays |
| `--guide-ear` / `--voice-ear` | left / right | `both` is also allowed |
| `--voice-volume`, `--voice-duck` | 0.9, 0.5 | voice is lowered to 50% while the jump tone plays |
| `--level` | from `--env` in assist_play | key into `levels.json` |
| `--log-csv [path]` | off | per-step signals, events and spoken lines |

## What it reacts to

* **Resets** (the screen cuts back to the level's start frame): level clear, quick death,
  near miss (died during or right after a cue), same spot again, attempt milestones, death.
* **Progress** (scroll distance in this attempt): new best, approaching a past death spot,
  past the trouble spot, halfway, almost there, ahead of the best run's pace.
* **Jumps:** streaks, big jumps (long cues), surviving a busy section.
* **Colour:** stuck, on a roll, underground or outside, points (score digits changed).
* **Filler** during calm moments: hype, encouragement, attempt count, trivia.

## When lines play (director.py)

* One line at a time, with a minimum gap (`--chatty`). Each event has priority, expiry,
  cooldown and chance, set in `lines.yaml`.
* A new line **never starts** while the jump tone is on, while a jump is building up,
  or within 0.5 s after a cue. Resets and level clears only need the tone to be off.
* A line that is already playing continues, ducked while the tone plays.
* Lines don't repeat until every variant of that event has been used.

## Tuning and checking

```bash
python assist_play.py --autoplay --delay 6 --fps 0 --log-csv run.csv   # fast, with deaths
python tools/eval_events.py run.csv      # events vs RAM truth + what was said
python tools/plot_signals.py run.csv     # signal plots
python tools/measure_levels.py           # re-measure levels.json (level lengths in scroll px)
```

Detector thresholds are in `events.py` (`DEFAULTS`). Emulator results at the time of writing:
every reset caught with 0 false resets on 1-1, 1-2 and 4-1, and level clear vs. death
correct every time. With a real camera, `start_diff` won't reach 0 at a reset (noise), so
check `reset_match` (3.0) against a camera log.

## Voices and languages

Lines are rendered offline into `sounds/narrator/<lang>/<voice>/`. Pick one at launch:

```bash
python assist_play.py --lang en --voice mario     # one voice
python assist_play.py --lang en --voice mix       # the whole cast takes turns
python assist_play.py --lang sv --voice zlatan
```

* `lines.yaml` is English and `lines_sv.yaml` is Swedish. The Swedish file only holds the
  texts; timing settings are inherited from `lines.yaml`.
* `voices.yaml` is the cast per language: reference clip, emotion (`exaggeration`), pacing
  (`cfg_weight`) and where the reference comes from.
* Cloning uses **Chatterbox Multilingual** (zero-shot, so no training; English, Swedish and
  ~20 more languages). Give it its own environment:

```bash
python -m venv .venv-voice && source .venv-voice/bin/activate
pip install chatterbox-tts pyyaml yt-dlp "setuptools<81"   # + brew install ffmpeg
python tools/prepare_voice.py --name mario --url "https://www.youtube.com/watch?v=zTSulr2cDvc" --start 3:33 --end 4:04
python tools/prepare_voice.py --name vader --url "https://www.youtube.com/watch?v=kTWS2Il8n2Q" --demucs   # pip install demucs
python tools/render_lines.py --backend chatterbox --lang en --voice all
```

`prepare_voice.py` writes three 10 s candidates (`ref.wav`, `ref2.wav`, `ref3.wav`, best
first) to `sounds/voices/<name>/`. Listen to them, and if another one sounds better,
rename it to `ref.wav`, then re-render that voice (`--voice <name>`). Clips of real people
or characters are for private fun only; `sounds/` is not in git.
