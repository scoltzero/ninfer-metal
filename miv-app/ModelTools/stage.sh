#!/bin/bash
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$src/../.." && pwd)
out=${1:?expected MIV ModelTools resource directory}
mkdir -p "$out" "$out/miv_tools"
ditto "$src/Snapshot/omlx" "$out/omlx"
# The helper imports private snapshot modules, never the host's oMLX package.
touch "$out/omlx/__init__.py" "$out/omlx/admin/__init__.py" "$out/omlx/api/__init__.py"
cp "$src"/worker.py "$src"/bridge.py "$src"/launch.py "$src"/aux_service.py "$out/"
cp "$src"/settings.py "$out/omlx/"
cp "$repo/packer/m5_artifact.py" "$repo/packer/m5_host_scheduler.py" "$repo/encoder/m5_mivfp4_quantize.py" "$repo/encoder/m5_mivfp4_metal.py" "$repo/encoder/m5_mivt_quantize.py" "$repo/encoder/m5_mivt_metal.py" "$repo/encoder/export_dsv41_engram_hash_table.py" "$out/miv_tools/"
if [[ -n "${MIV_METAL_ENCODER_BUILD_DIR:-}" && -f "$MIV_METAL_ENCODER_BUILD_DIR/libmivfp4_encoder.dylib" && -f "$MIV_METAL_ENCODER_BUILD_DIR/mivfp4_encoder.metallib" ]]; then
    install -m 755 "$MIV_METAL_ENCODER_BUILD_DIR/libmivfp4_encoder.dylib" "$out/miv_tools/"
    cp "$MIV_METAL_ENCODER_BUILD_DIR/mivfp4_encoder.metallib" "$out/miv_tools/"
    if [[ -f "$MIV_METAL_ENCODER_BUILD_DIR/libmivt_trellis_encoder.dylib" && -f "$MIV_METAL_ENCODER_BUILD_DIR/mivt_trellis_encoder.metallib" ]]; then
        install -m 755 "$MIV_METAL_ENCODER_BUILD_DIR/libmivt_trellis_encoder.dylib" "$out/miv_tools/"
        cp "$MIV_METAL_ENCODER_BUILD_DIR/mivt_trellis_encoder.metallib" "$out/miv_tools/"
    fi
else
    "$repo/encoder/metal/build.sh" "$out/miv_tools"
fi
install -m 755 "$src/miv-launch" "$out/"
ditto "$src/Icons" "$out/Icons"
