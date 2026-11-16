#!/usr/bin/env bash
# docs/11 open item 19: QMIX and VDN against CTDE under the study's own protocol, plus the learning curves A-60
# found the study never measured.
#
#   A  qmix_matched     QMIX, VDN and CTDE (experiment "exp3", PARADIGM_CYCLE=QMIX,VDN,CTDE set by run_study.py)
#                       for seeds 1-10 at 500,000 steps, 150 held-out greedy matches per replicate, the paradigm-to-slot
#                       rotation `seed % 3`, and total trainable parameters matched to CTDE at width 128
#                       (RL_PARAM_TARGET = that count). The QMIX loss masks dead agents as the VDN loss does.
#   B  qmix_width128    the same with every arm at hidden width 128, the study's own default for all six PPO arms,
#                       so the conclusion can be checked against the other way of calling two networks "equal".
#   C  jax_curves       the JAX replication (exp1 and exp2, both trees) again, now that the held-out curve points are
#                       played at the run's own rotation (A-60): the first valid learning curves of the six PPO arms.
#
# The hyper-parameters of the factorised arms (controllers/rl_controller.py FACTORISED_SETTINGS) were fixed before any
# of these ran and are not tuned between phases. Every phase skips itself when its output is complete, so the queue can
# be relaunched after an interruption. Width defaults to four concurrent replicates (docs/09 § 9.5).
#
# Usage:  bash scripts/run_item19_campaign.sh            (from the repository root)
#         ITEM19_JOBS=6 ITEM19_CURVES=0 bash scripts/run_item19_campaign.sh
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
source "$ROOT/scripts/_runtime.sh"
TMP="${TEMP:-/tmp}"
JOBS="${ITEM19_JOBS:-4}"
SEEDS=1,2,3,4,5,6,7,8,9,10

stamp() { echo "[$(date -Is)] $*"; }

missing_experiments() {  # <out dir> <experiments, space separated>: those with a seed still to train
  local out=$1; shift
  local missing=""
  for e in "$@"; do
    local tree="$ROOT"; [ "$e" = exp2 ] && tree="$ROOT/ctde_arena"
    for s in ${SEEDS//,/ }; do
      [ -f "$tree/$out/${e}_seed$s/evaluation/run_summary.json" ] || { missing="${missing:+$missing,}$e"; break; }
    done
  done
  echo "$missing"
}

study() {  # <name> <out> <results-dir> <experiments, comma separated> [env...]
  local name=$1 out=$2 results=$3 experiments=$4; shift 4
  local missing; missing="$(missing_experiments "$out" ${experiments//,/ })"
  if [ -z "$missing" ] && [ -s "$ROOT/$results/per_seed_metrics.csv" ]; then
    stamp "$name: already complete, skipping"; return 0
  fi
  local scope=(--experiments "$missing")
  [ -z "$missing" ] && scope=(--experiments "$experiments" --collect-only)
  stamp "$name: $([ -n "$missing" ] && echo "training $missing" || echo re-collecting) at seeds $SEEDS, $JOBS at a time"
  env "$@" "$PY" scripts/run_study.py --steps 500000 --seeds "$SEEDS" --jobs "$JOBS" --eval-matches 150 \
    "${scope[@]}" --out "$out" --results-dir "$results" > "$TMP/item19_$name.log" 2>&1
  tail -4 "$TMP/item19_$name.log"
  grep -q "failures: none" "$TMP/item19_$name.log" || { stamp "$name did not finish cleanly" >&2; exit 1; }
}

# The size every arm is matched to: CTDE's actor plus critic at the study's width 128.
TARGET="$("$PY" -c "
import sys; sys.path.insert(0, 'src')
from marl_arena.controllers.rl_controller import parameter_count
print(parameter_count('CTDE', 128))")"
stamp "matching every arm to $TARGET trainable parameters (CTDE at width 128)"

study qmix_matched data/runs_qmix_matched results/study_qmix_matched exp3 RL_PARAM_TARGET="$TARGET"
"$PY" scripts/report_study.py --results-dir results/study_qmix_matched \
  --label "QMIX / VDN / CTDE, total parameters matched to $TARGET" \
  --json-out results/study_qmix_matched/coupled_tests.json > results/study_qmix_matched/report.md

study qmix_width128 data/runs_qmix_width128 results/study_qmix_width128 exp3 RL_HIDDEN_DIM=128
"$PY" scripts/report_study.py --results-dir results/study_qmix_width128 \
  --label "QMIX / VDN / CTDE, every arm at width 128" --compare-to results/study_qmix_matched \
  --json-out results/study_qmix_width128/coupled_tests.json > results/study_qmix_width128/report.md

if [ "${ITEM19_CURVES:-1}" = 1 ]; then
  study jax_curves data/runs_jax_curves results/study_jax_curves exp1,exp2
  "$PY" scripts/report_study.py --results-dir results/study_jax_curves --label "JAX replication, valid curve points" \
    --compare-to results/study_jax --json-out results/study_jax_curves/coupled_tests.json \
    > results/study_jax_curves/report.md
  "$PY" scripts/plot_study.py --runs-dir data/runs_jax_curves --runs-dir ctde_arena/data/runs_jax_curves --out results/study_jax_curves
fi

"$PY" scripts/version_campaign_checkpoints.py --arms qmix_matched,qmix_width128 > "$TMP/item19_versioning.log" 2>&1 \
  || { tail "$TMP/item19_versioning.log"; exit 1; }
tail -3 "$TMP/item19_versioning.log"
stamp "item 19 campaign complete"
echo ITEM19_DONE > "$TMP/item19_campaign.flag"
