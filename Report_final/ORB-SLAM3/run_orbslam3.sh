#!/bin/bash
# ORB-SLAM3 (stereo-inertial, loop closing off) on one seed of the simulator run, as for the report.
#
#     ./run_orbslam3.sh <ORB_SLAM3 folder> <run folder> <seed> <out folder>
#
# Seed 0 uses <run>/imu.csv, seed k uses <run>/seeds/imu_s<k>.csv. ORB-SLAM3 sometimes crashes right after it
# starts a new map. A crashed run is started again, up to 8 tries, until one reaches the end of the route
# (1430 s). The longest try is kept as <out>/orbslam3_seed<k>.csv, which is the input of MMCN (--orbslam3).
set -u
ORB=$1; RUN=$2; K=$3; OUT=$4
HERE=$(cd "$(dirname "$0")" && pwd)
export CAVERN_MIN_INIT=100      # keypoints needed to start a stereo-inertial map (ORB-SLAM3: 500)
export CAVERN_FASTINIT=1        # no 0.5 m/s^2 change in acceleration needed to start a map
if [ "$K" = 0 ]; then IMU=$RUN/imu.csv; else IMU=$RUN/seeds/imu_s$K.csv; fi
mkdir -p "$OUT"
last() { tail -1 "$1" 2>/dev/null | cut -d, -f1; }
best=0; bestf=""
for n in 1 2 3 4 5 6 7 8; do
  f=$OUT/seed${K}_try$n.csv
  CAVERN_IMU=$IMU "$ORB/build/cavern_orb" "$ORB/Vocabulary/ORBvoc.txt" "$HERE/cave_stereo.yaml" "$RUN" stereo "$f" \
      > "$OUT/seed${K}_try$n.log" 2>&1
  v=$(last "$f"); echo "seed $K try $n reached ${v:-0} s"
  if python3 -c "import sys; sys.exit(0 if float('${v:-0}') > float('$best') else 1)"; then best=$v; bestf=$f; fi
  python3 -c "import sys; sys.exit(0 if float('$best') >= 1430 else 1)" && break
done
cp "$bestf" "$OUT/orbslam3_seed$K.csv"
echo "kept $bestf ($best s)"
