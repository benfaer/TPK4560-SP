# SVIn2

SVIn2 is the camera-centred visual-acoustic SLAM system that MMCN is compared with. This folder holds the changes to SVIn2, the build files, the settings of both versions and the scripts that run and evaluate it. SVIn2 itself is not included. It is [AutonomousFieldRoboticsLab/SVIn](https://github.com/AutonomousFieldRoboticsLab/SVIn), branch `ros1`, the only branch where the sonar works.

## Versions and settings

Two versions were run, each once, on the IMU data of seed 0 (`imu.csv` of the run).

| Version | Sensors | Config |
|---|---|---|
| VI | stereo camera and IMU | `svin_vi.yaml` |
| VI + sonar | stereo camera, IMU and profiling sonar | `svin_vs.yaml` |

Both were run with two settings.

| Settings | Folder | Differences |
|---|---|---|
| Tuned, the main result | `configs/tuned/` | no time limit per frame, CLAHE contrast enhancement (clip limit 2.0), keypoint threshold 30 |
| The authors' real-time settings | `configs/realtime/` | time limit 0.035 s per frame, no contrast enhancement, keypoint threshold 40 |

In all four the depth sensor is off (`isDepthUsed: false`), loop closing is off, and the `health` and `global_map` options are off. The pose graph node, where loop closing runs, is not started. The IMU noise in the configs is five times the noise of the simulated IMU, the same inflation as in SVIn2's own configurations. SVIn2's own handling of the sonar is kept. It takes the strongest echo of each ping and only uses it within 4.5 m.

## Files

| File | What it is |
|---|---|
| `svin_ros1_tpk4560.patch` | The changes to SVIn2 (below) |
| `build_fix/okvis_CMakeLists.txt` | The CMake file of OKVIS inside SVIn2, changed so that it finds a BRISK built from source |
| `depth_node_py/` | A stub package for the depth message type that the node includes |
| `build_cloud.sh` | The `catkin_make` call used for the build |
| `svin_bag.py` | Writes the ROS bag of a simulator run: stereo images, IMU, profiling sonar and depth |
| `configs/` | The settings of both versions, for both settings (above) |
| `run_svin2.sh` | Runs both versions with one of the settings and evaluates them |
| `eval_svin.py` | Compares the result with the ground truth |

## Changes to SVIn2

Only the offline node and the build were changed. The method is untouched.

- The depth input of `okvis_node_synchronous` was commented out on the ros1 branch and is enabled again. It is not used in the report.
- The node writes the optimised state of every frame to the csv file. The callback for this was not set.
- Sonar and depth are only fed in when they are enabled in the config. Without this the node waits forever.
- Reading past the end of the sonar or depth messages is guarded, and the end of those messages no longer ends the run.
- `okvis_node_synchronous` is enabled in CMake, and `-DGLOG_USE_GLOG_EXPORT` is added for glog 0.7.

## Build

ROS Noetic from robostack in a micromamba environment, with BRISK (github.com/smartroboticslab/brisk) and opengv built from source. Copy `build_fix/okvis_CMakeLists.txt` over `okvis_ros/okvis/CMakeLists.txt`, apply the patch and run `build_cloud.sh` in the catkin workspace. The paths at the top of `build_cloud.sh` are those of the machine it was built on.

## Repeatability

With the real-time settings the result depends on how fast the computer is, since frames that take too long are cut short. A rerun on the same bag gives a different track. The tracks in the report are from the first run.

## Evaluation

`eval_svin.py` places the start of SVIn2 on the true position and turns it to the true initial heading, since the world frame of SVIn2 has an arbitrary heading. The estimate is moved to the pressure sensor, where the ground truth is logged. The error is the horizontal distance to the truth, as for MMCN. The tracks used in the report are in `../Results/data/svin2/`.
