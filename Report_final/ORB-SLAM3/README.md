# ORB-SLAM3

ORB-SLAM3 is the visual front end of the camera manager of MMCN, and it is also run alone as a comparison. This folder holds the changes to ORB-SLAM3, the program that runs it on a simulator run, the settings and the run script. ORB-SLAM3 itself is not included. It is [UZ-SLAMLab/ORB_SLAM3](https://github.com/UZ-SLAMLab/ORB_SLAM3), commit 4452a3c.

## Files

| File | What it is |
|---|---|
| `orb_slam3_tpk4560.patch` | The changes to ORB-SLAM3 (below) |
| `cavern_orb.cc` | Runs ORB-SLAM3 offline, frame by frame, on the stereo images and the IMU of a run. Writes one line per image (format below) |
| `cave_stereo.yaml` | The settings used for all runs in the report |
| `run_orbslam3.sh` | Runs one seed, with the retries described below |

The runner and the environment variables carry the earlier working name of MMCN (`cavern_orb`, `CAVERN_*`). They are kept as they were built and run for the report.

## Changes to ORB-SLAM3

The method of ORB-SLAM3 is unchanged.

- Two thresholds for starting a stereo-inertial map can be set from the environment. ORB-SLAM3 normally needs more than 500 keypoints and a change in acceleration of at least 0.5 m/s² between two images. A slow ROV in a dark cave rarely meets either.
  - `CAVERN_MIN_INIT=100` sets the keypoints needed to 100.
  - `CAVERN_FASTINIT=1` removes the requirement on the acceleration.
- `System::CavernMapId()` returns the id of the active map, for the log.
- The patch can also log the places that ORB-SLAM3 recognises (`CAVERN_LOOP_LOG`). With `loopClosing: 0`, as in all runs of the report, place recognition is off and nothing is logged.
- C++17, needed for Pangolin 0.8. `mnFullBAIdx` changed from `bool` to `int`, since `bool++` is not allowed in C++17. Only the `cavern_orb` target is built.

## Settings (`cave_stereo.yaml`)

- Camera from the simulator scene: focal length 286 px, 20 Hz, stereo baseline 0.12 m.
- 1200 ORB features per image.
- IMU noise five times the datasheet values of a VN-100 class IMU, as in the configurations shipped with SVIn2.
- `loopClosing: 0`. This turns off place recognition, loop correction and the merging of maps. It holds both when ORB-SLAM3 feeds MMCN and when it is run alone.

## Build (Ubuntu 24.04)

1. Install `libopencv-dev libeigen3-dev libglew-dev libboost-serialization-dev libssl-dev libepoxy-dev`.
2. Build Pangolin v0.8 with `-DCMAKE_CXX_FLAGS="-include cstdint"`.
3. Apply the patch to ORB-SLAM3 at commit 4452a3c, copy `cavern_orb.cc` to `Examples/cavern/`, and build with `-include cstdint` for DBoW2, g2o and ORB-SLAM3.

## Running

```
./run_orbslam3.sh <ORB_SLAM3 folder> <run folder> <seed> <out folder>
```

ORB-SLAM3 is run once for each of the ten seeds, on the IMU data of that seed. It is not deterministic, so two runs on the same seed differ. It sometimes crashed right after starting a new map. Such a run was started again, up to eight times, until one reached the end of the route, and that run was kept. In the report one seed needed nine tries, the last one run alone.

## Output

One line per image:

```
t,state,n_tracked,map_id,tx,ty,tz,qx,qy,qz,qw
```

`t` is the time in seconds. `state` is the tracking state (0 no images yet, 1 not initialised, 2 OK, 3 recently lost, 4 lost). `n_tracked` is the number of map points tracked in the image. `map_id` changes when ORB-SLAM3 starts a new map. The pose is that of the left camera in the current map of ORB-SLAM3, as a translation and a quaternion.

The track of ORB-SLAM3 alone in the report is built from this log in `../Results/common.py` (`orbslam3_alone`). It chains the relative motion between consecutive tracked images from the true start pose. At a new map it holds its last pose and continues from there.
