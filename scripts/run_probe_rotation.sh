#!/usr/bin/env bash
#
# Run one step of scripts/probe_rotation.py (address rotation, #143) on a
# Trainium box: each process runs under `timeout` (<= 1140 s) and is re-run
# in a fresh process while the probe exits 3 (more cases to do) or is killed
# by the timeout; the probe resumes from --out.
#
# Usage:
#   scripts/run_probe_rotation.sh [options] STEP [-- probe run args]
#
# STEP: preflight | gemm | lnc | syrk | energy | fp64gemm | fp64vec | oz2 | all | lnc1
#       | compile (every case, first calls and digests only) | summary
#       | any other `probe_rotation.py run --cases` spec (comma list of groups / ids)
# Options:
#   --out FILE      results JSONL (default ${PROBE_OUT:-probe_rotation.jsonl})
#   --tag T         pass label, part of the resume key (default run)
#   --core K        NEURON_RT_VISIBLE_CORES (logical core at LNC=2, physical at LNC=1;
#                   default 0); taskset CPUs K+2,K+8 unless --cpus
#   --cpus LIST     taskset CPU list
#   --lnc 1|2       NEURON_LOGICAL_NC_CONFIG (default 2)
#   --locks DIR     shared DIR/chip.lock + DIR/core<K>.lock (flock -o) around each
#                   process; no process starts while DIR/chip.want_x exists
#   --timeout S     per process, 60..1140 (default 1140)
#   --tries N       processes per step (default 8)
#   --stop-at TIME  start no process at or after this UTC time (default $PROBE_STOP_AT)
#   --python PY     interpreter (default ${PYTHON:-python3})
#   --dry-run       print the commands, run nothing
#
# Exit: 0 step done, 3 tries or time used up with cases left, 2 bad usage or
# the probe refused (no native neuron path).
set -u

if [ "${1:-}" = "--inner" ]; then
  # Under the locks: re-check the want_x flag, then exec (no shell functions).
  shift
  WX=$1 T=$2 CPUS=$3
  shift 3
  if [ -n "$WX" ] && [ -e "$WX" ]; then exit 75; fi
  exec timeout -k 30 "$T" taskset -c "$CPUS" "$@"
fi

SELF=$(cd "$(dirname "$0")" && pwd)/$(basename "$0")
PROBE=$(dirname "$SELF")/probe_rotation.py
OUT=${PROBE_OUT:-probe_rotation.jsonl}
TAG=run CORE=0 CPUS="" LNC=2 LOCKS="" T=1140 TRIES=8 STOP_AT=${PROBE_STOP_AT:-}
PY=${PYTHON:-python3} DRY=0 STEP=""
EXTRA=()
while [ $# -gt 0 ]; do
  case "$1" in
    --out) OUT=$2; shift 2 ;;
    --tag) TAG=$2; shift 2 ;;
    --core) CORE=$2; shift 2 ;;
    --cpus) CPUS=$2; shift 2 ;;
    --lnc) LNC=$2; shift 2 ;;
    --locks) LOCKS=$2; shift 2 ;;
    --timeout) T=$2; shift 2 ;;
    --tries) TRIES=$2; shift 2 ;;
    --stop-at) STOP_AT=$2; shift 2 ;;
    --python) PY=$2; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    --) shift; EXTRA=("$@"); break ;;
    -*) echo "run_probe_rotation: unknown option $1" >&2; exit 2 ;;
    *) [ -n "$STEP" ] && { echo "run_probe_rotation: one STEP only" >&2; exit 2; }
       STEP=$1; shift ;;
  esac
done
[ -n "$STEP" ] || { echo "run_probe_rotation: no STEP (see the header)" >&2; exit 2; }
case "$LNC" in 1|2) ;; *) echo "run_probe_rotation: --lnc must be 1 or 2" >&2; exit 2 ;; esac
case "$CORE" in ''|*[!0-9]*) echo "run_probe_rotation: --core must be a number" >&2; exit 2 ;; esac
[ "$T" -gt 1140 ] 2>/dev/null && T=1140
[ "$T" -ge 60 ] 2>/dev/null || { echo "run_probe_rotation: --timeout must be 60..1140" >&2; exit 2; }
[ -n "$CPUS" ] || CPUS="$((CORE + 2)),$((CORE + 8))"
stamp() { date -u +%FT%TZ; }

if [ "$STEP" = summary ]; then
  cmd=("$PY" -P "$PROBE" summary "$OUT" ${EXTRA[@]+"${EXTRA[@]}"})
  if [ $DRY = 1 ]; then printf '%q ' "${cmd[@]}"; echo; exit 0; fi
  exec "${cmd[@]}"
fi

CASES=$STEP
if [ "$STEP" = compile ]; then CASES=preflight,all,oz2; EXTRA=(--compile-only ${EXTRA[@]+"${EXTRA[@]}"}); fi
probe=(env NEURON_LOGICAL_NC_CONFIG="$LNC" NEURON_RT_VISIBLE_CORES="$CORE"
  "$PY" -P "$PROBE" run --cases "$CASES" --out "$OUT" --tag "$TAG"
  --deadline $((T > 240 ? T - 60 : T * 3 / 4)) ${EXTRA[@]+"${EXTRA[@]}"})
if [ -n "$LOCKS" ]; then
  run=(flock -s -o "$LOCKS/chip.lock" flock -o "$LOCKS/core$CORE.lock"
    "$SELF" --inner "$LOCKS/chip.want_x" "$T" "$CPUS" "${probe[@]}")
else
  run=("$SELF" --inner "" "$T" "$CPUS" "${probe[@]}")
fi

if [ $DRY = 1 ]; then
  echo "# step $STEP: up to $TRIES processes, each:"
  printf '%q ' "${run[@]}"; echo
  "${probe[@]}" --dry-run < /dev/null  # the plan (no device, no locks)
  exit $?
fi

n=0 rc=3
while [ $n -lt "$TRIES" ]; do
  if [ -n "$STOP_AT" ] && [ "$(date -u +%s)" -ge "$(date -u -d "$STOP_AT" +%s)" ]; then
    echo "$(stamp) run_probe_rotation: past --stop-at $STOP_AT, step $STEP not finished"
    exit 3
  fi
  if [ -n "$LOCKS" ]; then
    while [ -e "$LOCKS/chip.want_x" ]; do sleep 20; done
  fi
  n=$((n + 1))
  echo "$(stamp) run_probe_rotation: step $STEP process $n (LNC $LNC, core $CORE, CPUs $CPUS)"
  "${run[@]}" < /dev/null
  rc=$?
  echo "$(stamp) run_probe_rotation: step $STEP process $n rc=$rc"
  case $rc in
    0) exit 0 ;;
    2) exit 2 ;;
    75) n=$((n - 1)); sleep 20 ;;  # want_x appeared while waiting for the locks
    *) ;;  # 3: more to do; 124/137: timeout (resumes); other: crash (the probe gives up a case started twice)
  esac
done
echo "$(stamp) run_probe_rotation: step $STEP stopped after $TRIES processes (rc=$rc)"
exit 3
