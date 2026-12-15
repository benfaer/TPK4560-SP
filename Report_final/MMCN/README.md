# MMCN

MMCN is the estimator of the report. It is built in the MIMOSA structure. A backbone of IMU, AHRS and depth always runs. A camera manager and an FLS manager add relative factors when their sensor is healthy. All factors go into one fixed-lag smoother.

This folder holds the code that produced the results in the report. It was rewritten from the code used during the project into this package. The output of the package was checked against the results in the report for seed 0. All four variants give the same numbers to the last bit.

## Structure

| File | What it does | Report section |
|---|---|---|
| `run_mmcn.py` | Runs the variants on one seed and writes the output | |
| `mmcn/config.py` | Every parameter, in one place | Appendix |
| `mmcn/estimator.py` | The main loop. Builds one state every 0.5 s, adds the factors and updates the smoother | Method, architecture |
| `mmcn/backbone.py` | IMU preintegration, AHRS attitude, the navigation track and the depth factor | Method, backbone |
| `mmcn/factors.py` | The GTSAM factors: IMU, depth, heading offset and its drift, and relative pose | Method, factor graph |
| `mmcn/smoother.py` | The incremental fixed-lag smoother (GTSAM) with a 20 s window | Method, factor graph |
| `mmcn/health.py` | The health monitor that both managers use | Method, managers |
| `mmcn/camera_manager.py` | Picks keyframes from the ORB-SLAM3 log, checks them and adds camera factors | Method, camera manager |
| `mmcn/fls_detector.py` | CFAR detection on the FLS images | Method, FLS manager |
| `mmcn/registration.py` | Point-to-plane ICP and the information of a registration | Method, FLS manager |
| `mmcn/fls_manager.py` | Local map, registration, checks and FLS factors | Method, FLS manager |
| `mmcn/geometry.py` | Rotations and angle wrapping | |
| `mmcn/data.py` | Reads the simulator run and makes the simulated AHRS | Method, simulator |

## Install

Tested with Python 3.13.

    pip install -r requirements.txt

The results were made with GTSAM 4.3a1 from pip.

## Inputs

| Input | Where it comes from |
|---|---|
| Simulator run folder | `../Simulator`. MMCN reads `ground_truth_at_pressure.csv`, `pressure.csv`, `imu.csv` and the folder `FLS images` |
| IMU log of a seed | Seed 0 is `imu.csv` in the run folder. Seeds 1 to 9 are `seeds/imu_s<k>.csv`, made by `synth_imu.py` in `../Simulator` |
| ORB-SLAM3 log of a seed | `../ORB-SLAM3`. The logs used in the report are in `../Results/data/orbslam3/` |

The simulated AHRS is made from the ground truth inside `data.make_ahrs`, with the seed as given.

## Run

One seed, all four variants:

    python3 run_mmcn.py <run folder> --seed 0 --orbslam3 ../Results/data/orbslam3/seed0.csv --out out/seed0

All ten seeds, as in the report:

    for k in 0 1 2 3 4 5 6 7 8 9; do
      imu=<run folder>/seeds/imu_s$k.csv; [ $k = 0 ] && imu=<run folder>/imu.csv
      python3 run_mmcn.py <run folder> --seed $k --imu $imu \
          --orbslam3 ../Results/data/orbslam3/seed$k.csv --out out/seed$k
    done

The FLS points are found once from the images and kept in `fls_points.npz` next to the output. They do not depend on the seed, so the same file can be passed to every seed with `--fls-points`. One seed with all four variants takes about 15 minutes on one core.

The output was checked against the results in the report. Seed 0 was run again with this package, and every array of all four variants is equal to the file in `../Results/data/estimator_runs/seed0.npz`.

## Variants

| Name | Report name | Camera manager | FLS manager | Health checks |
|---|---|---|---|---|
| `mmcn` | MMCN | yes | yes | yes |
| `mmcn_no_checks` | MMCN, no health checks | yes | yes | no |
| `sonar_only` | Sonar only | no | yes | yes |
| `imu_orbslam3` | IMU + ORB-SLAM3 | yes | no | yes |

Without health checks every keyframe from ORB-SLAM3 is used, and every FLS registration is added with a fixed covariance of 5 cm and 0.5°. The FLS manager still skips a registration when the depth has changed by more than 1 m, in every variant.

## Output

`<out>.npz` holds these arrays for each variant `v`.

| Key | Content |
|---|---|
| `v/t` | state times in s |
| `v/x_online` | the real-time estimate. The newest state right after its update, x y z in m |
| `v/x_smoothed` | the value of each state when it left the 20 s window |
| `v/psi` | estimated heading offset in rad |
| `v/yaw_ahrs` | AHRS heading at each state in rad. The heading in the world is `yaw_ahrs + psi` |
| `v/cam_t`, `v/cam_ok`, `v/cam_why` | camera keyframes, whether they were used, and why not. 0 used, 1 bad by the data of ORB-SLAM3, 2 bad by the gyro check, 3 recovering |
| `v/fls_rec` | FLS registrations. Each row is t_a, t_b, accepted (1) or rejected (0), degenerate (1) or not (0) |

`<out>.json` holds the RMS, end and maximum horizontal error of the real-time estimate, and the number of factors of each kind. `<out>_args.json` holds the arguments of the run.

The files in `../Results/data/estimator_runs/` have the same content. The figure scripts there read them.

## Parameters

All parameters are in `mmcn/config.py` and match the appendix of the report.

| Dict | Content |
|---|---|
| `GRAPH` | smoother window, keyframe interval and relinearisation |
| `BACKBONE` | IMU noise and bias, depth noise, heading offset and drift |
| `AHRS` | errors of the simulated AHRS |
| `CAMERA` | keyframes, gyro check, health monitor and camera factor noise |
| `FLS`, `CFAR` | FLS image geometry and the CFAR detector |
| `FLS_MANAGER`, `ICP` | local map, registration checks, information and the health monitor |
