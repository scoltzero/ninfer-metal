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
cp "$repo/packer/m5_artifact.py" "$repo/encoder/m5_mivfp4_quantize.py" "$repo/encoder/m5_mivfp4_metal.py" "$out/miv_tools/"
install -m 755 "$src/miv-launch" "$out/"
ditto "$src/Icons" "$out/Icons"
