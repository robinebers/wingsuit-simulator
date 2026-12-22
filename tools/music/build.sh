#!/bin/sh
# Builds the offline renderer. Usage: build.sh <output-binary>
set -e
cd "$(dirname "$0")"
clang++ -std=c++20 -O3 -mcpu=native -ffast-math -fno-finite-math-only -Wall -Wextra -Wno-unused-parameter main.cpp -framework Accelerate -o "$1"
