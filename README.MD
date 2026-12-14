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
| **I play, with guidance** | You play with the keyboard (arrows move, Z or Space jump, X run). Choose **on this computer** (emulator) or **on my own screen, through a camera** |
| **The model plays like a human** | The reduced 3-action model plays in the emulator, and every button press happens **267 ms late** (4 decisions), like a human reacting to the tone. You hear exactly the cues a player would get and see what following them leads to. Pick any level in the panel |
| **The model plays by itself** | The original SuperMarioRL model (all 10 actions, no delay) plays the **whole game**, level after level. This shows what the agent can do without a human in the loop |

**Connecting a camera.** Any camera your computer sees as a webcam works: a USB webcam, or a phone.
The app lists every camera it finds. The camera films the screen you play on, so put it on a stand or
tripod, facing the screen, with the whole game picture in view.

- **iPhone + Mac: Continuity Camera, nothing to install.** Needs iOS 16+ on an iPhone XR or newer,
  macOS Ventura 13+, and both devices signed in to the same Apple Account with Wi-Fi and Bluetooth
  on. Mount the iPhone (locked, landscape, rear camera towards the screen) near the Mac. It then shows up
  as a camera, wirelessly or over USB.
- **Android:** install the **DroidCam** app on the phone and the DroidCam client on the computer.
  The client exists for **Windows and Linux**; connect over Wi-Fi or USB, and the phone appears as a
  webcam. On a Mac, use a webcam app with a macOS client instead, such as Camo or Iriun.
  Phones with **Android 14 or later** often need no app at all.
- **macOS:** the first time, allow the Terminal (or your editor) to use the camera, under System
  Settings > Privacy & Security > Camera.

The app uses the camera image as your computer sees it. A phone camera app that only streams to a web
address is not enough: it has to appear as a webcam.

**Camera setup** (first time only): pick your camera, show level 1-1 on your screen, press **Capture**,
then click the four corners of the game picture (top-left, top-right, bottom-right, bottom-left).
The calibration is saved and reused next time; use **Recalibrate** if the camera moved. Press
**Set level start** while the start of 1-1 is on screen so the narrator can recognise each restart.

**While playing**, the panel on the right changes everything live:

- **Style**: *Beep + narrator* (steady tone, commentator) or *Glide + obstacles* (rising tone with a pop on
  release, obstacle callouts)
- **Jump cues** on/off and volume, **Swap ears**
- **Ground check**: a new cue may only start while Mario stands on the ground. In the emulator this
  comes from the game's memory; with a camera, from the ground detector
- **Narrator**: on/off, voice (Mario-inspired, Vader-inspired, Ola-inspired, or a mix), how much it
  talks, volume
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
   choose between **NOOP, right, right+A**. The tone simply means "hold A", and you hold right all the time.
2. **Reaction delay.** A human needs time to react to a tone. During training, every action is executed
   **4 steps (267 ms) late** (`--delay 4`), so the agent learns to ask for jumps early enough for
   a person to react.

Trained models in `trained_models/`:

| Folder | Actions | Trained on | Used for |
|---|---|---|---|
| `original_jump_model` | 10 (full) | all 32 levels, no delay (SuperMarioRL's pretrained model) | *the model plays by itself* |
| `latency_red_action` | 3 | 1-1 and 1-2, 4-step delay | emulator guidance, *the model plays like a human* |
| `lat_red_act_noise_cam_jump_model` | 3 | as above, plus artificial camera noise on the frames | camera guidance |
| `latency_red_action_29` | 3 | 29 levels, 4-step delay (experiment, see below) | not used by default |

**Why level 1-1 only.** We also trained the 3-action, delayed model on 29 of the 32 levels
(`latency_red_action_29`), leaving out the maze castles 4-4, 7-4 and 8-4: 58 workers on 2 GPUs,
starting from the 1-1 model, stopped automatically after 13.6 hours when the test reward stopped
improving. It generalises much better than the 1-1 model (about 3x the distance over all levels and
it clears 1-4, 3-2, 3-4, 4-1, 5-1 and 6-1), but most levels are still not cleared, and some it never
gets past at all, always at the same spot: 1-3 and 5-3 (long jumps between floating platforms) and
4-3 and 6-4. These very likely need a running jump (B), which our action space leaves out. More
fundamentally, the later levels need long, precise sequences of jumps with very little time between
them: a blind player cannot follow that from a single tone in real time, however good the agent is.
Level 1-1 is where the guidance is actually followable, so guided play is limited to 1-1. To see
how the models do elsewhere, *the model plays like a human* can be started on any level, and *the
model plays by itself* runs the whole game.

Training (from the repository root):

```bash
# 3-action model with a 4-step reaction delay on 1-1 and 1-2
python jump_model/main.py --env SuperMarioBros-v0 --action-set assist --delay 4 \
    --stages 1-1,1-2 --train_stages --workers 8 -lrs --amsgrad -smd trained_models/assist/ --gpu-ids 0
```

- **Continuing from an existing model:** `--load -lmd <folder>/`.
- **Stopping automatically:** `--max-hours 24 --plateau-hours 4` (the run stops when the test reward
  stops improving).
- **Per-test results** (level, reward, distance, flag reached) go to `test_episodes.csv` in the save folder.
- **Always save** to a different folder than the one you load from.

### Camera (`camera/`, `app/sources.py`)

The calibration turns the four clicked corners into a perspective transform, so every camera frame is
flattened into a 256x240 NES picture. That picture then goes through exactly the same preprocessing
as in training: crop, 80x80 grayscale, 4-frame stack, normalisation with the training statistics in
`test_env_data/obs_rms.pkl`. Decisions are taken on a fixed 15 Hz clock, whatever the camera's frame
rate. `camera/model_loader.py` loads any of the jump models and works out its action list from the
number of outputs.

### Narrator (`camera/narrator/`)

The narrator only uses what a camera can see: the picture and the jump model's outputs.

- **`signals.py`** measures, every step:
  - how far the screen scrolled (distance travelled)
  - how much the picture looks like the level's start screen, using edges so camera moiré does not
    matter (a sudden match means a restart)
  - score changes
  - underground or outside
  - the model's jump probability
- **`events.py`** turns these signals into events:
  - restarts, classified as death, quick death, near miss, same spot as last time, or level clear
  - new personal best, halfway, almost there, back at your danger spot
  - jump streaks, a long stretch of cues survived, stuck, on a roll, points
- **`director.py`** picks which line to say and when:
  - each event has a priority, a cooldown and a chance of being said
  - lines are spaced out according to how much the narrator talks
  - a line **never starts while the jump tone is on** or a jump is coming, so it never covers the guide
  - recent lines are not repeated
  - fillers come in when it has been quiet for a while
- **`lines.yaml`** holds the ~150 lines.
- **`sounds/narrator/en/<voice>/`** holds the voices, pre-rendered, so playing needs no AI voice model.

### Object detection (`object_detection/`)

Two small MobileNetV3 classifiers that run on the NES picture:

- **Ground detector** (`in_air` / `on_ground`): with a camera, the game's memory is not available,
  so this is what decides whether Mario is standing. A cue may only start on the ground, and it stops
  when he lands. Mario counts as standing from a probability of 0.3: the detector is a bit biased
  towards "in the air", and a blocked jump cue is worse for the player than an extra one.
- **Obstacle detector** (`none` / `goomba` / `hole` / `pipe`): triggers the voice callouts, after a
  few confirming frames and with a cooldown, so false alarms stay rare.

Both were trained on frames from 1-1 that were labelled automatically from the emulator's memory:

```bash
python object_detection/collect_data.py --task ground      # or --task obstacles
python object_detection/train.py --task ground
```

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
   ~3 GB model. On Apple Silicon, `--device mps` can be faster.
   ```bash
   python tools/render_lines.py --backend chatterbox --voice alex
   ```
5. **Start `python automario.py`** and pick **Alex** in the Voice list.

You can change or add lines in `camera/narrator/lines.yaml`; re-running `render_lines.py` only renders
what changed. Our voices are imitations and only resemble their inspirations; please only clone voices
of people who agree to it.

## Repository layout

```
automario.py             the app (python automario.py)
app/                     app: menus and panel (main.py, ui.py), shared assistant logic (assistant.py),
                         emulator and camera sources (sources.py), guide tones (audio.py)
jump_model/              A3C training code and environment (based on SuperMarioRL)
camera/                  model loading + the narrator (camera/narrator/)
object_detection/        ground and obstacle classifiers: data collection, training, inference
trained_models/          jump models and detectors
sounds/                  obstacle callouts; sounds/narrator/en/<voice>/ = rendered narrator voices
tools/                   voice cloning (prepare_voice.py, render_lines.py) and narrator analysis
                         (eval_events.py, plot_signals.py, measure_levels.py)
test_env_data/           frame normalisation statistics from training
```

To check the narrator against the emulator's ground truth, record a run with
`python automario.py --log-csv run.csv` and analyse it with `python tools/eval_events.py run.csv`
or `python tools/plot_signals.py run.csv`.
