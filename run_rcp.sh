#!/bin/bash
# Training job for the EPFL RCP cluster (THL2), submitted with csub (see epfl-thl2/cluster-instructions).
# Trains the 3-action (no B) assist model with reaction delay on all levels (or a chosen subset).
#
# Stops by itself after 24 training hours, or earlier once the test reward stops improving (see jump_model/main.py
# --max-hours / --plateau-*). Hours are counted across restarts in $OUT/run_state.json.
#
# Resumes by itself: training jobs get preempted and restarted from the top of this script, so on start
# it loads the latest checkpoint from $OUT if there is one, otherwise the 1-1 model from the repo.
#
# One-time setup, inside an interactive job (so the venv matches the container's Python):
#   csub --name setup --gpus 1 --node-type v100 && runai bash setup
#   git clone https://github.com/epfl-thl2/MLproject2026-AutoMario ~/AutoMario
#   cd ~/AutoMario && git checkout feat/narrator
#   python3 -m venv ~/venvs/mario && source ~/venvs/mario/bin/activate
#   pip install torch "numpy<2" gym==0.23.1 gym-super-mario-bros==7.4.0 nes-py==8.2.1 \
#               opencv-python-headless setproctitle crayons tensorboard
#   bash run_rcp.sh            # let it run ~2 min to check it starts, then Ctrl-C
#   exit; runai delete job setup
#
# Submit (from the laptop):
#   csub --name mario-assist --train --gpus 2 --node-type v100 --cpus 62 --memory 96G \
#        --command "bash /<user>/AutoMario/run_rcp.sh"
#   runai logs mario-assist --tail 50
set -euo pipefail

U=$(basename "$HOME")                      # csub sets HOME=/<gaspar_username>
REPO=$HOME/AutoMario
OUT=${OUT:-/thl2/$U/mario/assist-all}      # checkpoints + logs on scratch, not in the 100 GiB home
WORKERS=${WORKERS:-58}             # 2 per level
DELAY=${DELAY:-4}
# Levels to train on (comma-separated): all except the maze castles 4-4, 7-4, 8-4. Keep WORKERS a multiple.
STAGES=${STAGES:-1-1,1-2,1-3,1-4,2-1,2-2,2-3,2-4,3-1,3-2,3-3,3-4,4-1,4-2,4-3,5-1,5-2,5-3,5-4,6-1,6-2,6-3,6-4,7-1,7-2,7-3,8-1,8-2,8-3}

source "$HOME/venvs/mario/bin/activate"
cd "$REPO"
mkdir -p "$OUT/logs"

if [ -s "$OUT/SuperMarioBros-v0.dat" ]; then
    LOAD=$OUT/
    cp "$OUT/SuperMarioBros-v0.dat" "$OUT/previous.dat"   # in case the job dies mid-save
    echo "Resuming from $OUT/SuperMarioBros-v0.dat"
else
    LOAD=trained_models/remove-b-latent-1-1/
    echo "Starting from the 1-1 model"
fi

echo "Host $(hostname), $(nproc) cores, $WORKERS workers, delay $DELAY, stages $STAGES"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv || true
df -h /dev/shm | tail -1   # torch shares the model through /dev/shm: if this is ~64M and the job crashes, that's why

NGPU=$(nvidia-smi -L 2>/dev/null | wc -l)
GPU_IDS=$(seq -s ' ' 0 $(( NGPU > 0 ? NGPU - 1 : 0 )))
[ "$NGPU" -eq 0 ] && GPU_IDS=-1

# --stages picks the levels for the workers; --train_stages also makes the test process rotate over them.
exec python jump_model/main.py --env SuperMarioBros-v0 --action-set assist --delay $DELAY \
    --workers "$WORKERS" --stages "$STAGES" --train_stages -lrs --amsgrad \
    --gpu-ids $GPU_IDS \
    --load -lmd "$LOAD" -smd "$OUT/" -lg "$OUT/logs/" \
    --max-hours 24 --plateau-hours 4 --min-hours 10 --plateau-window 150 --plateau-gain 0.05
