#!/bin/zsh
# Build and preview layers in parallel: run.sh <scratch dir> <script>:<key> [...]
# Shared machine: never more than 3 busy threads in total, and always at low priority.
S=$1; shift
T=${0:A:h}; R=$S/raw/materials
J=$(( $# < 3 ? $# : 3 )); export NUMBA_NUM_THREADS=$(( 3 / J )) OMP_NUM_THREADS=$(( 3 / J )) MAT_THREADS=$(( 3 / J )) NUMBA_CACHE_DIR=$R/numba_cache
printf '%s\n' "$@" | nice -n 10 xargs -P $J -I{} zsh -c '
  s=${1%%:*}; k=${1##*:}; l=$2/work/log_$k.txt
  if $3 -I $4/$s.py $2 $k > $l 2>&1 && $3 -I $4/preview.py $2 $2/work/pv $k >> $l 2>&1; then grep -E "quilt mix|size .* relief .*s\]" $l; else echo "FAILED $k"; tail -n 12 $l; fi' _ {} $R $S/env/materials/bin/python $T
