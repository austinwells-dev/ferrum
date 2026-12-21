#!/bin/sh
# Build tools/llama_dump/dump.cpp against a llama.cpp checkout that has a
# CMake build in LLAMA/build. Writes LLAMA/build/bin/ferrum-llama-dump.
set -eu
LLAMA=${1:?usage: build.sh LLAMA_CPP_DIR}
HERE=$(cd "$(dirname "$0")" && pwd)
OUT="$LLAMA/build/bin/ferrum-llama-dump"
c++ -std=c++17 -O2 "$HERE/dump.cpp" -o "$OUT" \
    -I"$LLAMA/include" -I"$LLAMA/ggml/include" \
    -L"$LLAMA/build/bin" -lllama -lggml -lggml-base \
    -Wl,-rpath,"$LLAMA/build/bin"
echo "$OUT"
