#!/bin/bash
# Submit training jobs to Delta, one GPU each.
#
#     bash delta/submit.sh smoke          # 1 epoch on 20 rounds (checks the setup, ~5 min)
#     bash delta/submit.sh smoke_moving   # 1 epoch of the movement-weighted model
#     bash delta/submit.sh transformer    # original full-round transformer
#     bash delta/submit.sh moving         # full-round transformer, moving players weighted 3x
#     bash delta/submit.sh tf_fullinfo    # original full-information ablation
#     bash delta/submit.sh gru            # per-player GRU baseline
#     bash delta/submit.sh baselines      # GRU, then baselines.ipynb (kNN etc.) once it has finished
#     bash delta/submit.sh all            # original + moving transformer + gru
set -euo pipefail
cd "$(dirname "$0")/.."
source delta/config.sh
[ -n "$ACCOUNT" ] || { echo "export ACCOUNT=<project>-delta-gpu in ~/.bashrc (\`accounts\` lists yours)"; exit 1; }
[ -f processed/manifest.json ] || { echo "processed/ is missing: copy it here first (see README, Delta)"; exit 1; }
[ -x "$VENV/bin/python" ] || { echo "no venv at $VENV: run bash delta/setup.sh first"; exit 1; }
mkdir -p logs checkpoints

run() {  # run <job name> <time> <command...>; prints the job id. AFTER=<job id> waits for that job to succeed.
    local name=$1 time=$2 id
    shift 2
    id=$(sbatch --parsable --account="$ACCOUNT" --partition="$PARTITION" --time="$time" --job-name="$name" \
         ${AFTER:+--dependency=afterok:$AFTER} delta/train.slurm "$@")
    echo "queued $name as job $id${AFTER:+ (after job $AFTER)}" >&2
    echo "$id"
}

transformer() { run tf_full "$TIME" python transformer.py --workers 8; }
moving() { run tf_moving "$TIME" python transformer_moving.py --workers 8; }
tf_fullinfo() { run tf_fullinfo "$TIME" python transformer.py --full-info --workers 8; }
gru() { run gru "$TIME" python gru.py --device cuda; }
# The notebook reuses checkpoints/per_player_gru.pt when it matches its samples, so it runs after the GRU job.
baselines() { AFTER=$(gru) run baselines "$TIME" python run_notebook.py baselines.ipynb; }

case "${1:-}" in
    smoke) run smoke 00:30:00 python transformer.py --max-rounds 20 --epochs 1 --workers 8 \
               --out checkpoints/smoke/transformer.pt --save-predictions ;;
    smoke_moving) run smoke_moving 00:30:00 python transformer_moving.py --max-rounds 20 --epochs 1 --workers 8 \
               --out checkpoints/smoke/transformer_moving.pt --save-predictions ;;
    transformer) transformer ;;
    moving) moving ;;
    tf_fullinfo) tf_fullinfo ;;
    gru) gru ;;
    baselines) baselines ;;
    all) transformer; moving; gru ;;
    *) sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
echo "queued; watch with: squeue -u \$USER   and   tail -f logs/slurm-<name>-<jobid>.out"
