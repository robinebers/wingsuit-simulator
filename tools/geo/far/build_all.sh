#!/bin/sh
# Rebuild the far terrain from the downloads (a few minutes, 3 threads, niced). What to fetch first: docs/assets/far.md.
# Finished steps are kept in <raw/far>/work; delete a file there to redo its step.
# usage: build_all.sh <python> <raw/far dir> <dtm_L1_2m.npy> <public/world> [all|heights|color]
# "color" is enough after color_L1 changed, "heights" after dtm_L1_2m.npy changed.
set -e
PY="$1"; RAW="$2"; DTM="$3"; OUT="$4"; WHAT="${5:-all}"
HERE=$(cd "$(dirname "$0")" && pwd)
run() { s="$1"; shift; nice -n 10 "$PY" -I "$HERE/$s" "$@"; }
if [ "$WHAT" != color ]; then
  [ -f "$RAW/vec/peaks.json" ] || run fetch_static.py "$RAW" peaks
  [ -f "$RAW/work/votes_L3.npy" ] || run landcover.py "$RAW"
  run build_height.py "$RAW" "$DTM"
  run build_water.py "$RAW"
fi
if [ "$WHAT" != heights ]; then
  if [ ! -f "$RAW/work/refl_L3.npy" ]; then
    # each round shows what is still under cloud, the next fetch brings exactly that (nothing if it is cached already)
    run s2mosaic.py "$RAW" L3; run fetch_s2.py "$RAW" fill
    run s2mosaic.py "$RAW" L3; run fetch_s2.py "$RAW" patch
    run s2mosaic.py "$RAW" L3
  fi
  [ -f "$RAW/work/refl_L2.npy" ] || run s2mosaic.py "$RAW" L2
  run build_color.py "$RAW" L2 "$OUT"
  run build_color.py "$RAW" L3
fi
run build_surf.py "$RAW"
run pack.py "$RAW" "$OUT"
run verify.py "$OUT" "$RAW"
