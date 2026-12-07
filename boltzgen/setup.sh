#!/usr/bin/env bash
# One-time setup for the boltzgen method. Run from anywhere; needs an authenticated `modal`.
# Builds the Modal image (pip install boltzgen==0.3.2) and downloads the BoltzGen model and inference
# data from Hugging Face into the weights volume. Safe to re-run: files already downloaded are skipped.
set -euo pipefail
cd "$(dirname "$0")"

modal run scripts/02_design.py::setup_weights
