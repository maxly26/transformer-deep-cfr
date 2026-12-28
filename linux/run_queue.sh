#!/bin/bash
cd "$(dirname "$0")/.."
PY="${PY:-$HOME/cs230-env/bin/python}"
LIST="${1:-linux/smoke_runs.txt}"
AT_ONCE="${2:-2}"
OUT="${3:-results/practice}"
LOGS="${4:-logs/practice}"
mkdir -p "$LOGS" "$OUT"

if [ ! -f "$LIST" ]; then
  echo "usage: bash linux/run_queue.sh <run list> [runs at once] [results folder] [log folder]"
  exit 1
fi

run_one() {
  name="$1"
  shift
  for f in $($PY run.py "$@" --results-dir "$OUT" --dry-run 2>/dev/null); do
    if [ -e "$f" ]; then
      echo "$(date '+%F %T') skip $name: $f already exists"
      return
    fi
  done
  echo "$(date '+%F %T') start $name"
  CUDA_VISIBLE_DEVICES= TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=1 OMP_NUM_THREADS=2 \
    $PY -u run.py "$@" --results-dir "$OUT" > "$LOGS/$name.log" 2>&1
  echo "$(date '+%F %T') end $name (exit code $?)"
}
export -f run_one
export PY OUT LOGS

grep -v '^#' "$LIST" | tr -d '\r' | grep -v '^ *$' | xargs -P "$AT_ONCE" -L 1 bash -c 'run_one "$@"' _ \
  | tee -a "$LOGS/queue.log"
