#!/usr/bin/env bash
# One-time setup for the rfd4 method. Run from anywhere; needs git and an authenticated `modal`.
#   1. clone RFD4-Proteina v0.0.3 into ./RFD4-Proteina (used unmodified; it is the image's build context)
#   2. build the Modal image and download the RFD4-Proteina checkpoints (about 11.5 GB)
#   3. build the OpenFold3 cofold image and download the OpenBind-0 checkpoint (about 2.3 GB)
# Safe to re-run: an existing checkout is kept, and downloads already complete are skipped.
set -euo pipefail
cd "$(dirname "$0")"
RFD4_COMMIT=bc004fe61811225b83ef5a815963dfed47dd3639      # tag v0.0.3

if [ -d RFD4-Proteina ]; then
    echo "RFD4-Proteina/ already exists; leaving it as it is"
else
    rm -rf RFD4-Proteina.partial
    git clone https://github.com/RosettaCommons/RFD4-Proteina.git RFD4-Proteina.partial
    git -C RFD4-Proteina.partial checkout --quiet "$RFD4_COMMIT"
    mv RFD4-Proteina.partial RFD4-Proteina
fi

modal run scripts/02_design.py::setup_weights
modal run scripts/of3_cofold.py::setup
