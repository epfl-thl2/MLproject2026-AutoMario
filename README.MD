# AutoMario: Super Mario Bros for blind players

AutoMario lets a blind or visually impaired player play **level 1-1 of Super Mario Bros** with
headphones:

- **Left ear: the guide.** A neural network trained with reinforcement learning looks at the game screen and decides, 15 times per second, what it would press. Whenever its choice includes jump, you hear a tone: tone on = hold jump, tone off = let go. The right arrow key to move must always be held. 
- **Right ear: the commentary.** Either a **narrator** that reacts to your run like a sports
  commentator or **obstacle callouts** that name the goomba,
  pipe or hole coming up, you pick whichever floats your boat! 

It works with the game running in an emulator on your computer, or with **any screen you already
play on**: point a camera at it and the agent watches through the camera. No access to the game's
memory is needed.

This is an EPFL Machine Learning (CS-433) project.

## Credits

The jump model and its training code (`jump_model/`) are built on
[**SuperMarioRL** by David Griffis (dgriff777)](https://github.com/dgriff777/SuperMarioRL). It trains one A3C agent ("A3G": each worker's network runs
on the GPU and updates a shared model on the CPU without locks) that plays all 32 levels. We used its
pretrained model as a starting point and simplified the action space, made sure the agent was able to output earlier decisions to take into account human reaction time and made it robust to camera noise.

## Install

**Python 3.9, 3.10 or 3.11.** Python 3.12 and newer do not work: the old `gym` version the game
environment needs uses `distutils`, which 3.12 removed. A virtual environment or conda environment is
recommended.

**A C++ compiler, once, before installing.** The NES emulator (`nes-py`) has no ready-made package so pip compiles it on your machine.

| System | Install first |
|---|---|
| macOS (Apple Silicon and Intel) | Xcode Command Line Tools: `xcode-select --install` |
| Linux (Debian/Ubuntu) | `sudo apt install build-essential` |
| Windows | [Microsoft C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/), workload "Desktop development with C++" |

Then:

```bash
git clone https://github.com/epfl-thl2/MLproject2026-AutoMario.git
cd MLproject2026-AutoMario
pip install -r requirements.txt
```

Notes:
- Keep `numpy<2`: the old `gym` and `nes-py` versions do not work with NumPy 2.
- On **macOS**, the first time you use a camera, allow your Terminal (or editor) to use it (see below).

## Run

```bash
python automario.py
```

One window opens. Choose who plays:

| Choice | What happens |
|---|---|
| **You play, with guidance** | You play, guided by the tone: **hold Right the whole time, and hold Jump only while the tone plays** (see below). You can play on the emulator or on your own screen via a camera |
| **The model simulates a human** | The reduced 3-action model plays in the emulator, and every button press happens **267 ms late**, like a human reacting to the tone. You hear exactly the cues a player would get and see what following them leads to. |
| **The model plays by itself** | The original SuperMarioRL model (all 10 actions, no delay) plays the **whole game**, showing what the agent can do |

> [!!! IMPORTANT !!!]
> **When playing with guidance:**
> - **Hold Right the whole time.** Never let go, never press Left, Down or Run (B).
> - **Press and hold Jump exactly while the tone plays, and let go when it stops.** 
>
> The guiding model was trained with only these actions (*nothing*, *right*, *right + jump*), and
> every cue assumes you are walking right and not running. The emulator still accepts every key
> (arrows, Z or Space = jump, X = run), but any other input moves Mario somewhere the model does
> not expect, and its cues stop making sense. In the emulator: hold the **Right arrow**, and use
> **Space** (or Z) for jumping.

**Connecting a camera.** Any camera your computer sees as a webcam works: a USB webcam, or a phone.
The app lists every camera it finds. The camera films the screen you play on, so make it face the screen, with the whole game clearly visible.

- **iPhone + Mac: Continuity Camera, nothing to install.** iOS 16+ on an iPhone XR or newer,
  macOS Ventura 13+, and both devices signed in to the same Apple Account with Wi-Fi and Bluetooth
  on. Mount the iPhone (locked, landscape, rear camera towards the screen) near the Mac. It then shows up
  as a camera, wirelessly or over USB.
- **Android:** install the **DroidCam** app on the phone and the DroidCam client on the computer.
  The client exists for **Windows and Linux**; connect over Wi-Fi or USB, and the phone appears as a
  webcam.
  Phones with **Android 14 or later** often need no app at all.
- **macOS:** the first time, allow the Terminal (or your editor) to use the camera, under System
  Settings > Privacy & Security > Camera.

**Camera setup** (first time only): pick your camera, show level 1-1 on your screen, press **Capture**,
then click the four corners of the game picture (top-left, top-right, bottom-right, bottom-left).
The calibration is saved and reused next time; use **Recalibrate** if the camera moved.

To use camera mode with the built-in emulator on the same computer (without a separate console, TV, or
external emulator), open **two windows** of `python automario.py` side by side: run the emulator in the
first window with **Jump cues** and **Narrator / Callouts** turned off, and run camera mode in the second
window pointing your camera at the first window. Once calibrated, click the emulator window to control
Mario while the camera window gives the audio guidance in the background.

**While playing**, the panel on the right changes everything live. Hover over a control to see what
it does:

- **Style**: *Beep + narrator* (commentator) or *Glide + obstacles* (obstacle callouts)
- **Jump cues** on/off and volume
- **Ground check**: a new cue may only start while Mario stands on the ground. In the emulator this
  comes from the game's memory; with a camera, from the ground detector
- **Narrator**: on/off, voice (Mario-inspired, Vader-inspired, Ola-inspired, or a mix)
- **Obstacle callouts**: on/off, minimum confidence, volume
- **Jump model**, the **level** (model plays like a human) and **denoise** (camera)

Settings are remembered in `settings.json`. **P** pauses, **Esc** goes back to the menu.

## How it works

```
 frame (emulator or camera) ─► jump model ─► "hold A?" ─► guide tone ──────────► left ear
                       │                └─► value, action probabilities ─┐
                       ├─► ground detector (camera) ─► may a cue start?  │
                       ├─► obstacle detector ─► "goomba!" ──────────────────────► right ear
                       └─► narrator signals ─► events ─► director ───────┴─────► right ear
```

### Jump model (`jump_model/`)

The agent is SuperMarioRL's network: 3 residual blocks, an LSTM, and actor and critic heads. It reads
the last 4 frames (80x80 grayscale) and decides 15 times per second. We changed two things so that a
human can follow it by ear:

1. **Reduced action space.** The original agent uses 10 button combinations, including sprinting (B)
   and pressing several buttons at once, which nobody can be told by sound in real time. Our models only
   choose between **NOOP, right, right+A**. The tone simply means "hold jump", and you hold right all the time.
2. **Reaction delay.** A human needs time to react to a tone. During training, every action is executed
   **4 steps (267 ms) late** (`--delay 4`), so the agent learns to ask for jumps early enough for
   a person to react.

Trained models in `trained_models/`:

| Folder | Actions | Trained on |
|---|---|---|
| `original_jump_model` | 10 (full) | all 32 levels, no delay (SuperMarioRL's pretrained model) |
| `latency_red_action` | 3 | 1-1, 4-step delay |
| `lat_red_act_noise_cam_jump_model` | 3 | as above, plus artificial camera noise on the frames |
| `latency_red_action_29` | 3 | 29 levels, 4-step delay (experiment, see below) |

**Why level 1-1 only.** We also trained the 3-action, delayed model on 29 of the 32 levels
(`latency_red_action_29`), leaving out the maze castles 4-4, 7-4 and 8-4.  It generalises much better than the 1-1 model but most levels are still not cleared, and some it never
gets past at all. These very likely need a running jump (B), which our action space leaves out. More
fundamentally, the later levels need long, precise sequences of jumps with very little time between
them: a blind player cannot follow that from a single tone in real time, however good the agent is.
Level 1-1 is where the guidance is actually followable, so guided play is limited to 1-1. 

### Camera (`camera/`, `app/sources.py`)

The calibration turns the four clicked corners into a perspective transform, so every camera frame is
flattened into a 256x240 NES picture. That picture then goes through exactly the same preprocessing
as in training: crop, 80x80 grayscale, 4-frame stack, normalisation with the training statistics in
`test_env_data/obs_rms.pkl`. Decisions are taken on a fixed 15 Hz clock, whatever the camera's frame
rate. `camera/model_loader.py` loads any of the jump models and works out its action list from the
number of outputs.

### Narrator (`camera/narrator/`)

The narrator only uses what a camera can see: the picture and the jump model's outputs.

- **`signals.py`** keeps track of game state
- **`events.py`** turns these signals/state into events which equate to some dialogue
- **`director.py`** picks which line to say and when:
- **`lines.yaml`** holds the ~150 lines.
- **`sounds/narrator/en/<voice>/`** holds the voices, pre-rendered

### Object detection (`object_detection/`)

Two small MobileNetV3 classifiers that run on the NES picture:

- **Ground detector** (`in_air` / `on_ground`)
- **Obstacle detector** (`none` / `goomba` / `hole` / `pipe`)


## Clone your own voice for the narrator (for fun)

The narrator voices are made with [Chatterbox](https://github.com/resemble-ai/chatterbox), an
open-source voice-cloning text-to-speech model. It copies a voice from a ~10-second recording, with no
training. Everything happens offline, once: the game then just plays the rendered clips.

1. **Set up a separate voice environment** (Python 3.11 and ffmpeg):
   ```bash
   python3.11 -m venv .venv-voice && source .venv-voice/bin/activate
   pip install -r requirements-voice.txt
   ```
2. **Record yourself** for 10 to 30 seconds: quiet room, no music, lively, like a sports commentator.
   Then clean it up and cut out the best 10 seconds:
   ```bash
   python tools/prepare_voice.py --name alex --file alex.m4a
   ```
   This writes `sounds/voices/alex/ref.wav` (and two alternatives, `ref2.wav` and `ref3.wav`; listen to
   them and rename the best one to `ref.wav`).
3. **Add yourself to `camera/narrator/voices.yaml`**:
   ```yaml
         alex:
           label: Alex
           ref: sounds/voices/alex/ref.wav
           exaggeration: 0.65   # 0.5 = calm, 0.8 = very excited
           cfg_weight: 0.4
   ```
4. **Render all the lines in your voice.** About an hour on a laptop CPU; the first run downloads the
   ~3 GB model.
   ```bash
   python tools/render_lines.py --backend chatterbox --voice alex
   ```
5. **Start `python automario.py`** and pick **Alex** in the Voice list.

You can change or add lines in `camera/narrator/lines.yaml`; re-running `render_lines.py` only renders
what changed.
