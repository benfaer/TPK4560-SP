#!/bin/bash
# Builds SVIn2 with catkin_make.
#   SVIN_ENV=<script that activates the ROS Noetic environment> SVIN_WS=<catkin workspace with SVIn2> ./build_svin2.sh
# Extra arguments are passed on to catkin_make.
set -e
: "${SVIN_ENV:?Set SVIN_ENV to the script that activates the ROS Noetic environment}"
: "${SVIN_WS:?Set SVIN_WS to the catkin workspace that holds SVIn2}"
source "$SVIN_ENV"
cd "$SVIN_WS"
catkin_make -DCMAKE_BUILD_TYPE=Release -DUSE_SYSTEM_BRISK=ON -DUSE_SYSTEM_CERES=ON -DSUITESPARSE_INCLUDE_DIR_HINTS=$CONDA_PREFIX/include/suitesparse -DCMAKE_CXX_FLAGS="-DGLOG_USE_GLOG_EXPORT" -DPYTHON_EXECUTABLE=$CONDA_PREFIX/bin/python -j1 "$@"
