#!/bin/bash
# SVIn2, both versions, on the simulator run, as for the report.
#
#     ./run_svin2.sh <run folder> <settings: tuned | realtime> <out folder>
#
# Needs the built SVIn2 workspace (build_svin2.sh) sourced, so that rosrun finds okvis_ros.
# The bag holds the stereo images, the IMU of seed 0, the profiling sonar and the depth (svin_bag.py).
set -u
RUN=$1; SET=$2; OUT=$3
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT"; cd "$OUT"
[ -f net.bag ] || python3 "$HERE/svin_bag.py" "$RUN" net.bag > bag.log 2>&1
for v in vi vs; do                       # vi: stereo + IMU, vs: stereo + IMU + profiling sonar
  mkdir -p $v; ln -sf "$OUT/net.bag" $v/net.bag
  cp "$HERE/configs/$SET/svin_$v.yaml" $v/
  roscore > $v/roscore.log 2>&1 & RC=$!; sleep 5
  (cd $v && rosrun okvis_ros okvis_node_synchronous svin_$v.yaml net.bag > run.log 2>&1)
  kill $RC; sleep 2
  python3 "$HERE/eval_svin.py" $v/okvis_estimator_output_stereorig2.csv "$RUN/ground_truth_at_pressure.csv" \
      "$OUT/svin2_${v}_eval" --label "SVIn2 $v $SET"
done
