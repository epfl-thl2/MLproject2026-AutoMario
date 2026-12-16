# AutoMario: Super Mario Bros for blind players

AutoMario lets a blind or visually impaired player play **level 1-1 of Super Mario Bros** with
headphones:

- **Left ear: the guide.** A neural network trained with reinforcement learning looks at the game screen and decides, 15 times per second, what it would press. Whenever its choice includes jump, you hear a tone: tone on = hold jump, tone off = let go. The move right key must always be held. 
- **Right ear: the commentary.** You pick between a **narrator** that reacts to your run like a sports
  commentator or **obstacle callouts** that name the goomba,
  pipe or hole coming up. 

It works with the game running in an emulator on your computer, or with **any screen you already
play on**: point a camera at it and the agent watches through the camera.

This is an EPFL Machine Learning (CS-433) project.

## Credits

The jump model and its training code (`jump_model/`) are built on
[**SuperMarioRL** by David Griffis (dgriff777)](https://github.com/dgriff777/SuperMarioRL). It trains one A3C agent ("A3G": each worker's network runs
on the GPU and updates a shared model on the CPU without locks) that plays all 32 levels. We used its
pretrained model as a starting point and simplified the action space, made sure the agent was able to output earlier decisions to take into account human reaction time and made it robust to camera noise.

## Install

**Python 3.9, 3.10 or 3.11.** A virtual environment or conda environment is recommended.

**A C++ compiler, once, before installing.** The NES emulator (`nes-py`) has no ready-made package so pip compiles it on your machine.

| System | Install first |
|---|---|
| macOS (Apple Silicon and Intel) | Xcode Command Line Tools: `xcode-select --install` |
| Linux (Debian/Ubuntu) | `sudo apt install build-essential` |
| Windows | [Microsoft C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/), workload "Desktop development with C++" |


```bash
git clone https://github.com/epfl-thl2/MLproject2026-AutoMario.git
cd MLproject2026-AutoMario
```

**Option A: conda** (easiest if you don't have Python 3.11 installed; it downloads it for you)

```bash
conda create -n automario python=3.11
conda activate automario
pip install -r requirements.txt
```

**Option B: venv** (built into Python; needs Python 3.9–3.11 already installed)

```bash
python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The environment has to be active whenever you run AutoMario: in a new terminal, run
`conda activate automario` or `source .venv/bin/activate` again from the project folder.

Notes:
- On **macOS**, the first time you use a camera, allow your Terminal (or editor) to use it (see below).

## Run

```bash
conda activate automario           # or: source .venv/bin/activate
python automario.py
```

One window opens. Choose who plays:

| Choice | What happens |
|---|---|
| **You play, with guidance** | You play, guided by the tone: **hold Right the whole time, and hold Jump only while the tone plays** (only these 2 buttons should be pressed!). You can play on the emulator or on your own screen via a camera |
| **The model simulates a human** | The reduced 3-action model plays in the emulator, and every button press happens **267 ms late**, like a human reacting to the tone. You hear exactly the cues a player would get and see what following them leads to. |
| **The model plays by itself** | The original SuperMarioRL model (all 10 actions, no delay) plays the **whole game**, showing what the agent can do |

**If you chose to play with a camera you must connect one.** Any camera your computer sees as a webcam works: a USB webcam, or a phone.
The app lists every camera it finds. The camera films the screen you play on, so make it face the screen, with the whole game clearly visible.

- **iPhone + Mac: Continuity Camera, nothing to install.** iOS 16+ on an iPhone XR or newer,
  macOS Ventura 13+, and both devices signed in to the same Apple Account with Wi-Fi and Bluetooth
  on. Mount the iPhone (locked, landscape, rear camera towards the screen) near the Mac. It then shows up
  as a camera, wirelessly or over USB.

  You might have to allow the terminal or your editor to use the camera:
  
  System Settings > Privacy & Security > Camera

- **Android:** install the **DroidCam** app on the phone and the DroidCam client on the computer.
  The client exists for **Windows and Linux**; connect over Wi-Fi or USB, and the phone appears as a
  webcam.
  More info here: https://droidcam.app 

  Phones with **Android 14 or later** often need no app at all.


**Camera setup** (first time only): pick your camera, press **Calibrate**, then press **Capture** once the game screen is clearly in view. You must then click the four corners of the game picture (top-left, top-right, bottom-right, bottom-left).
The calibration is saved and reused next time; use **Recalibrate** if the camera moved.

>**Note**:
To use camera mode with the built-in emulator on the same computer (without a separate console, TV, or
external emulator), open **two windows** of `python automario.py` side by side: run the emulator in the
first window with **Jump cues** and **Narrator / Callouts** turned off, and run camera mode in the second
window pointing your camera at the first window. Once calibrated, click the emulator window to control
Mario while the camera window gives the audio guidance in the background.

## How it works

```
 frame (emulator or camera) ─► jump model ─► "hold jump?" ─► guide tone ──────────► left ear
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
   choose between **NOOP, right, right+jump**. The tone simply means "hold jump", and you hold the move right button all the time.
2. **Reaction delay.** A human needs time to react to a tone. During training, every action is executed
   **4 steps (267 ms) late** (`--delay 4`), so the agent learns to ask for jumps early enough for
   a person to react.

Trained models in `trained_models/`:

| Folder | Actions | Trained on |
|---|---|---|
| `original_jump_model` | 10 (full) | all 32 levels, no delay (SuperMarioRL's pretrained model) |
| `latency_red_action` | 3 | level 1-1, 4-step delay |
| `lat_red_act_noise_cam_jump_model` | 3 | as above, plus artificial camera noise on the frames |
| `latency_red_action_29` | 3 | 29 levels, 4-step delay (experiment, see below) |

**Why level 1-1 only.** We also trained the 3-action, delayed model on 29 of the 32 levels
(`latency_red_action_29`), leaving out the maze castles 4-4, 7-4 and 8-4.  It generalises much better than the 1-1 model but most levels are still not cleared, and some it never
gets past at all. These levels need a running jump (B), which our action space leaves out. More
fundamentally, the later levels need long, precise sequences of jumps with very little time between
them: a blind player cannot follow that from a single tone in real time, however good the agent is.
Level 1-1 is already plenty hard, but followable with a bit of practice. We decided to limit guided play to this part level.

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
- **`director.py`** picks which line to say and when
- **`lines.yaml`** stores the ~150 lines
- **`sounds/narrator/`** stores the voices, pre-rendered

### Object detection (`object_detection/`)

Two small MobileNetV3 classifiers that run on the NES picture:

- **Ground detector** (`in_air` / `on_ground`)
- **Obstacle detector** (`none` / `goomba` / `hole` / `pipe`)


## Clone your own voice for the narrator (for fun)

The narrator voices are made with [Chatterbox](https://github.com/resemble-ai/chatterbox), an
open-source voice-cloning text-to-speech model. It copies a voice from a ~10-second recording, with no
training. Everything happens offline, once: the game then just plays the rendered clips.

1. **Set up a separate voice environment.** Keep it apart from the game environment: Chatterbox
   needs Python 3.11 and much newer packages than the game. Use **one** of the two options.

   **Option A: conda** (also installs ffmpeg for you)
   ```bash
   conda create -n automario-voice python=3.11
   conda activate automario-voice
   conda install -c conda-forge ffmpeg
   pip install -r requirements-voice.txt
   ```

   **Option B: venv** (install ffmpeg yourself: `brew install ffmpeg` on macOS,
   `sudo apt install ffmpeg` on Linux)
   ```bash
   python3.11 -m venv .venv-voice
   source .venv-voice/bin/activate     # Windows: .venv-voice\Scripts\activate
   pip install -r requirements-voice.txt
   ```

   Run steps 2 to 4 with this environment active, and switch back to the game environment
   (`conda activate automario` or `source .venv/bin/activate`) for step 5.
2. **Record yourself** for 10 to 30 seconds: quiet room, no music, lively, like a sports commentator.
   Then clean it up and cut out the best 10 seconds:
   ```bash
   python tools/prepare_voice.py --name alex --file alex.m4a
   ```
   This writes `sounds/voices/alex/ref.wav`
3. **Add yourself to `camera/narrator/voices.yaml`**:
   ```yaml
         alex:
           label: Alex
           ref: sounds/voices/alex/ref.wav
           exaggeration: 0.65   # 0.5 = calm, 0.8 = very excited
           cfg_weight: 0.4
   ```
4. **Render all the lines in your voice.** About an hour on a laptop CPU.
   ```bash
   python tools/render_lines.py --backend chatterbox --voice alex
   ```
5. **Start `python automario.py`** (in the game environment) and pick **Alex** in the Voice list.

You can change or add lines in `camera/narrator/lines.yaml`; re-running `render_lines.py` only renders
what changed.
