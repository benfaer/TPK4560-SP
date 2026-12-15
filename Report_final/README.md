# MMCN, TPK4560: code and results of the report

Everything used for the results of the report, in one place.

| Folder | Content |
|---|---|
| `MMCN/` | The estimator of the report and the script that runs its four variants |
| `ORB-SLAM3/` | The changes to ORB-SLAM3, its settings and the script that runs it on each seed |
| `SVIn2/` | The changes to SVIn2, the settings of both versions and the scripts that run and evaluate it |
| `Simulator/` | The cave scene, the changes to the simulator and the scripts that made the run and the IMU logs |
| `Results/` | The logs of all runs and the code that makes every table, figure and number of the results chapter |

Each folder has its own README.

## Order

1. `Simulator/` makes the run folder: images, FLS images, pressure, ground truth and one IMU log per seed.
2. `ORB-SLAM3/` runs ORB-SLAM3 on the stereo images and the IMU of each seed.
3. `MMCN/` runs the four variants on each seed with the ORB-SLAM3 log of that seed.
4. `SVIn2/` runs both versions of SVIn2 on seed 0.
5. `Results/` makes the tables, figures and numbers from the logs. Only this step is needed to check the results, since the logs are included.

The output of `MMCN/` was checked against the logs in `Results/`. Seed 0 gives the same values in every array of all four variants. The IMU commands in `Simulator/` give the same IMU logs as those used.
