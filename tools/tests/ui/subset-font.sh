#!/bin/sh
# Builds the shipped font from the upstream variable font. Needs fonttools and brotli.
# usage: subset-font.sh <SpecialGothic[wdth,wght].ttf> <OFL.txt> <public/fonts dir>
set -e
PY=${PYTHON:-python3}
"$PY" -I -m fontTools.subset "$1" --flavor=woff2 --output-file="$3/special-gothic.woff2" \
  --unicodes="U+0020-007E,U+00A0,U+00A9,U+00B0,U+00B7,U+00C0-00FF,U+0131,U+0152,U+0153,U+2009,U+2013,U+2014,U+2018,U+2019,U+201C,U+201D,U+2022,U+2026,U+2032,U+2190-2193,U+2212" \
  --layout-features="kern,mark,mkmk,ccmp,locl,rvrn,tnum,pnum,case" --no-hinting --desubroutinize --name-IDs="0,1,2,3,4,5,6,8,9,11,13,14" --notdef-outline
cp "$2" "$3/OFL.txt"
ls -l "$3"
