#!/usr/bin/env bash
# One-time setup for the mber method. Run from anywhere; needs an authenticated `modal`.
# Builds the Modal image (mber-open at commit 5cc8e05) and downloads the AF2-Multimer parameters, the
# NanoBodyBuilder2 models and ESM2 650M into the weights volume. Safe to re-run: weights already
# downloaded are skipped.
set -euo pipefail
cd "$(dirname "$0")"

modal run scripts/02_design.py::setup_weights
