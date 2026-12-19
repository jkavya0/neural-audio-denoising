#!/usr/bin/env bash
# Runs the classical Wiener-filter noise reducer from realtime-audio-dsp over the test set,
# so evaluate.py can compare the neural model against a DSP baseline.
#
#   scripts/run_wiener_baseline.sh /path/to/rtdsp_denoise data/voicebank/test/noisy results/wiener
set -euo pipefail

if [ $# -ne 3 ]; then
    echo "usage: $0 <rtdsp_denoise binary> <noisy dir> <output dir>" >&2
    exit 1
fi
bin=$1; in_dir=$2; out_dir=$3
mkdir -p "$out_dir"
count=0
for f in "$in_dir"/*.wav; do
    "$bin" "$f" "$out_dir/$(basename "$f")" > /dev/null
    count=$((count + 1))
done
echo "processed $count files into $out_dir"
