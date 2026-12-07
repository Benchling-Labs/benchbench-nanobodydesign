#!/usr/bin/env bash
# One-time setup for the germinal method. Run from anywhere; needs git and an authenticated `modal`.
#   1. clone Germinal at commit 1e1c1a5 into ./germinal-upstream (used unmodified)
#   2. build the Modal image and download the Protenix 1.0.0 checkpoint into the weights volume
# Safe to re-run: an existing checkout is kept, and downloads already complete are skipped.
set -euo pipefail
cd "$(dirname "$0")"
GERMINAL_COMMIT=1e1c1a5b79884ae45abae030c9df90d9423a990a

if [ -d germinal-upstream ]; then
    echo "germinal-upstream/ already exists; leaving it as it is"
else
    rm -rf germinal-upstream.partial
    git clone https://github.com/SantiagoMille/germinal.git germinal-upstream.partial
    git -C germinal-upstream.partial checkout --quiet "$GERMINAL_COMMIT"
    mv germinal-upstream.partial germinal-upstream
fi

modal run scripts/02_design.py::setup_weights
