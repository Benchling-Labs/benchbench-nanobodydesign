#!/usr/bin/env bash
# Launch the germinal run for every benchmark target, one target after another.
#   ./launch_all.sh <run-id>
# Each launch waits for its target to finish; a target that fails does not stop the rest.
# Stopping a launch (Ctrl-C, or kill on its 01_launch.py) ends the script.
set -uo pipefail
cd "$(dirname "$0")"
RUN_ID=${1:?usage: ./launch_all.sh <run-id>}

launch() {   # launch <target> [--lowered-gate]
    python scripts/01_launch.py --target "../common/targets/$1.json" --run-id "$RUN_ID" --gpu-hours-per-target 192 --n-workers 16 "${@:2}"
    rc=$?
    if [ "$rc" -eq 130 ]; then exit 130; fi      # the launcher was stopped
    if [ "$rc" -ne 0 ]; then echo "$1: 01_launch.py exited with an error" >&2; fi
}

for T in CSF2 IFNA2 IGF1 IL13 IL18 IL1B IL20 IL6 TGFA; do
    launch "$T"
done

# These targets were run with the lowered gate.
for T in CD33 CSF1R DLL4 FGF1 ICAM1 IL1RL1 IL7R LAG3 MSLN NTRK1 PDL1; do
    launch "$T" --lowered-gate
done
