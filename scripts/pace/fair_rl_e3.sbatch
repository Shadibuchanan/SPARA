#!/bin/bash
# Text-only RL from e3, the round 3 expert iteration model (docs/DETOUR_SCALING_SPEC.md,
# "Text-only RL from e3"). One job: the pilot on e3, then B′'s recipe from e3 and its evaluation.
# Needs SPARA_LIVR_CHECKPOINT, e3's final weights: $ROOT/results/detour-scaling-e3-7271268/stage2/final.
# Resources are given at submission (one 80 GB GPU). This script does not submit itself.
set -euo pipefail
ROOT="${SPARA_REMOTE_ROOT:-$HOME/scratch/SPARA}"
: "${SPARA_LIVR_CHECKPOINT:?set SPARA_LIVR_CHECKPOINT to the final weights of e3}"
[ -f "$ROOT/data/vsp/fresh/detour-pool-78k/maps.jsonl" ] || { echo "Missing fresh set: detour-pool-78k" >&2; exit 1; }
export SPARA_SETTINGS=configs/fair_rl_e3.json
export SPARA_RECIPE=configs/detour_scaling_78j.json  # e3 is this recipe's base: 2,148 optimizer steps
SPARA_STAGE=pilot bash "$ROOT/code/scripts/pace/fair_rl.sbatch"
SPARA_STAGE=train SPARA_ARM=b SPARA_SEED="${SPARA_SEED:-42}" SPARA_LOW_MEMORY=1 \
  SPARA_PILOT_RUN="$ROOT/results/fair-pilot-$SLURM_JOB_ID" bash "$ROOT/code/scripts/pace/fair_rl.sbatch"
