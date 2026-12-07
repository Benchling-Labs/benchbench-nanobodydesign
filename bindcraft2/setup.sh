#!/usr/bin/env bash
# One-time setup for the bindcraft2 method. Run from anywhere; needs git and an authenticated `modal`.
#   1. clone BindCraft2 v1.0.4 into ./BindCraft2 and apply the benchmark's patch
#   2. build the Modal image and download the AlphaFold2 weights into the weights volume
# Safe to re-run: an existing checkout is kept, and the weights download is skipped once complete.
set -euo pipefail
cd "$(dirname "$0")"
BC2_COMMIT=d502f19a187a1bc8c05e833ca9cbab7bc1934fe7      # tag v1.0.4
PATCH_DIR="$(pwd)/patch"

if [ -d BindCraft2 ]; then
    echo "BindCraft2/ already exists; leaving it as it is"
else
    # prepare in a temporary folder, so a failed clone or patch never leaves a BindCraft2/ behind
    rm -rf BindCraft2.partial
    git clone https://github.com/PacesaLab/BindCraft2.git BindCraft2.partial
    git -C BindCraft2.partial checkout --quiet "$BC2_COMMIT"
    git -C BindCraft2.partial apply "$PATCH_DIR/BindCraft2.patch"
    mv BindCraft2.partial BindCraft2
    echo "BindCraft2 v1.0.4 + patch ready in $(pwd)/BindCraft2"
fi

modal run scripts/02_design.py::setup_weights
