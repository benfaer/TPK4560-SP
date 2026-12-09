#!/bin/bash
source /home/claude/svin_build/env.sh
cd /home/claude/svin_ws
catkin_make -DCMAKE_BUILD_TYPE=Release -DUSE_SYSTEM_BRISK=ON -DUSE_SYSTEM_CERES=ON -DSUITESPARSE_INCLUDE_DIR_HINTS=$CONDA_PREFIX/include/suitesparse -DCMAKE_CXX_FLAGS="-DGLOG_USE_GLOG_EXPORT" -DPYTHON_EXECUTABLE=$CONDA_PREFIX/bin/python -j1 "$@"
