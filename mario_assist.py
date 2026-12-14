"""
Mario Assist - Super Mario Bros 1-1 with audio guidance for blind players.

    python mario_assist.py

One window: choose who plays (you with guidance, the model like a human, or the model alone)
and where (this computer's emulator, or your own screen filmed by a camera). Everything else
- cue style, narrator voice, obstacle callouts, ground check, volumes - is set live in the
panel on the right and remembered in settings.json.
"""
import argparse
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import pygame  # noqa: E402

from app.audio import init_mixer  # noqa: E402

DRIVER, ERR = init_mixer()  # before torch / cv2 / gym are imported (Linux audio quirk)

import gym  # noqa: E402

gym.logger.set_level(40)

from app.main import App  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--log-csv", default=None,
                   help="emulator: write per-step narrator signals + game truth to this CSV "
                        "(for tools/eval_events.py and tools/plot_signals.py)")
    # testing helpers (not needed to play)
    p.add_argument("--start", choices=["human", "model_human", "model_self"], help=argparse.SUPPRESS)
    p.add_argument("--max-steps", type=int, default=0, help=argparse.SUPPRESS)
    p.add_argument("--shots", default=None, help=argparse.SUPPRESS)
    p.add_argument("--menus-only", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--fast", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--camera-video", default=None, help=argparse.SUPPRESS)
    a = p.parse_args()
    if DRIVER is None:
        print(f"WARNING: no audio ({ERR}) - the game runs, but you will hear nothing", file=sys.stderr)
    pygame.init()
    test = {"max_steps": a.max_steps, "shots": a.shots, "menus_only": a.menus_only, "fast": a.fast,
            "log_csv": a.log_csv}
    if a.start:
        test["start"] = (a.start, "camera" if a.camera_video else "emulator")
        test["camera_video"] = a.camera_video
    app = App(test)
    app.run()
    if a.start and a.max_steps:
        print("stats:", test.get("stats"))
    pygame.quit()


if __name__ == "__main__":
    main()
