#!/bin/sh
set -eu
out=${1:?expected output directory}
src=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$out"
tmp=$(mktemp -d "$out/.mivfp4-build.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
xcrun -sdk macosx metal -O3 -fno-fast-math -mmacosx-version-min=15.0 -c "$src/gauss.metal" -o "$tmp/gauss.air"
xcrun -sdk macosx metallib "$tmp/gauss.air" -o "$tmp/mivfp4_encoder.metallib"
xcrun -sdk macosx clang++ -std=c++20 -O3 -ffp-contract=off -fobjc-arc -dynamiclib -framework Foundation -framework Metal "$src/bridge.mm" -o "$tmp/libmivfp4_encoder.dylib"
mv "$tmp/mivfp4_encoder.metallib" "$tmp/libmivfp4_encoder.dylib" "$out/"
