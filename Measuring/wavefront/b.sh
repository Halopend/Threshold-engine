#!/bin/zsh
# b.sh <time|check> <scene>…  : waits for the GPU lock, runs, lets go and leaves a gap for whoever waits
until mkdir /tmp/threshold-gpu.lock 2>/dev/null; do sleep 0.2; done; echo wavefront > /tmp/threshold-gpu.lock/name
trap 'rm -r /tmp/threshold-gpu.lock; sleep 5' EXIT
cd ~/Documents/Threshold-DEV/wavefront; bench/.build/release/bench repo ${OUT:--} "$@" 2>&1
