#!/usr/bin/env bash
# One-time setup for the esmfold2 method. Run from anywhere; needs an authenticated `modal`.
# Builds the Modal images and downloads the public ESMFold2 and ESMC weights from Hugging Face into
# the weights volume. Safe to re-run: files already downloaded are skipped.
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -f vendor/esm_cookbook/binder_design.py ]; then
    echo "vendor/esm_cookbook/binder_design.py is missing; check out the repository in full" >&2
    exit 1
fi

modal run scripts/02_design.py::setup_weights
