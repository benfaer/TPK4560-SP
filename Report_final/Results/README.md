# MMCN results: logs and code

This folder holds the logs of the simulated two-lap cave run in the TPK4560 report, and the Python code that computes the results chapter from them. Every table, every figure and the numbers in the text of the results chapter can be made again from these files alone. The simulator, the sensor data and ORB-SLAM3 are not needed.

## Running it

The code needs Python 3.9 or newer with numpy and matplotlib.

```
pip install -r requirements.txt
python make_all.py
```

This takes about 40 s and writes everything to `output/`. Each script can also be run on its own.

| Script | Output | In the report |
|---|---|---|
| `make_tables.py` | `tables.md` | The RMS table (`tab:res-rms`), the health table (`tab:res-health`) and the error added per passage |
| `numbers_in_text.py` | `numbers.md` | The other numbers in the text of the results chapter, in the order of the chapter |
| `fig_box_rms_per_lap.py` | `fig_res_box` | `fig:res-box`, RMS error per lap over the ten seeds |
| `fig_mean_error.py` | `fig_res_mean` | `fig:res-mean`, mean error over time for all estimators |
| `fig_mean_error_linear.py` | `fig_res_mean_lin` | `fig:res-mean-lin`, mean error of MMCN, sonar only and IMU + ORB-SLAM3 |
| `fig_error_10_seeds.py` | `fig_res_10_seeds` | `fig:res-10-seeds`, error of MMCN for all ten seeds |
| `fig_tracks_lap1.py` | `fig_res_overlay` | `fig:res-overlay`, trajectories in lap 1 for seed 5 |
| `fig_tracks_both_laps.py` | `fig_res_tracks` | `fig:res-tracks`, trajectories of both laps for seed 5 |
| `fig_map_best_seed.py` | `fig_res_map` | `fig:res-map`, FLS map and trajectory of MMCN for the best seed |
| `fig_manager_health.py` | `fig_res_health` | `fig:res-health`, health of each manager along the route |
| `fig_error_added.py` | `fig_res_growth` | `fig:res-growth`, error added where one sensor degrades |
| `fig_seed7_no_health_checks.py` | `fig_seed7_no_health_checks` | Seed 7, MMCN with and without health checks, the track and the error over time |

## Replay of a run

`replay_run.py` plays one run back as the vehicle drove it, for a reader who wants to see more than the figures. It shows the camera image, the FLS image with the cells that SOCA-CFAR kept, the real-time estimate on a top view of the cave, and the error and the health of both managers over the whole run. A box under each image says, at each moment, whether the manager uses its sensor, and if not, why: ORB-SLAM3 is not tracking, the gyro check rejected the camera, or the FLS registration is degenerate.

```
python replay_run.py                                      # MMCN in seed 5, in a window
python replay_run.py --seed 7 --variant mmcn_no_checks    # seed 7 without health checks, where it fails
python replay_run.py --start 280 --speed 5                # from the second turbid zone, at 5 times real time
python replay_run.py --save output/replay.mp4 --speed 20  # the whole run as a video (needs ffmpeg)
python replay_run.py --frames 100 205 310                 # pictures at these times, into output/
```

In the window, space pauses, the arrow keys jump 10 s or change the speed, `z` follows the vehicle on the map, `c` shows or hides the CFAR cells, and a click in the timeline jumps there.

The images come from `data/replay_frames.npz` (about 30 MB): the left camera and the FLS at two frames per second, made smaller. `make_replay_frames.py` makes this file from the run folder of the simulator, which is 2.3 GB and not included. The replay also needs Pillow, which comes with matplotlib. It is not part of `make_all.py`, since it makes no figure of the report.

The figures are named after their labels in the report, so the names do not change when the figures are renumbered. They are saved as PDF, as in the report, and as PNG. The figures in the report use the font Latin Modern Roman. The scripts use it if it is installed, and otherwise DejaVu Serif, which comes with matplotlib, so only the font changes.

## What the results are

The run is repeated with ten seeds. Each seed has its own noise on the IMU and the AHRS and its own run of ORB-SLAM3. The camera images, the sonar images and the route are the same in every seed.

All errors are the horizontal distance between an estimate and the ground truth at the same time. MMCN and its variants are evaluated on the real-time estimate, which is the newest state right after its own update. This is what the vehicle would know at that time. In the logs it is called `x_online`. The smoothed estimate, `x_smoothed`, is only used for the map.

The laps are split as in the report. Lap 1 runs from 0 s to 709.4 s. The vehicle then turns in chamber A for 17.2 s, and lap 2 runs from 726.6 s to the end. The whole run includes the turn. The turbid zones and the two passes along the smooth stretch are given in `data/route.json`. The clear-water passages are the stretches between them and are computed in `common.passages`.

## Files

`common.py` loads the logs and holds every computation that the tables, numbers and figures share. It computes the real-time error, the RMS over a lap, the track of ORB-SLAM3 alone, the health of the managers, the passages and the error added in each, the heading error and the FLS map. `style.py` sets the look of the figures.

`data/` holds the logs.

| File | Content |
|---|---|
| `estimator_runs/seed0.npz` to `seed9.npz` | One file per seed with the four MMCN variants. For each variant `t`, `x_online` and `x_smoothed` (x, y, z in metres), `yaw_ahrs` (the AHRS heading at each state) and `psi` (the estimated heading offset), both in radians. MMCN and its variant without health checks also hold the camera and FLS manager logs (`cam_t`, `cam_ok`, `cam_why`, `fls_rec`) |
| `orbslam3/seed0.csv` to `seed9.csv` | The pose log of ORB-SLAM3 for each seed: time, tracking state, number of tracked points, map id and the camera pose. ORB-SLAM3 was run without loop closing, so the map id only changes when ORB-SLAM3 starts a new map |
| `svin2/svin2_vi.npz`, `svin2_vi_sonar.npz` | SVIn2, one run of each version, with the settings given in `common.svin2`. The track `x` is rotated and shifted to start at the true pose. `truth` is the position of the pressure sensor, where SVIn2 is evaluated |
| `svin2/realtime_settings/` | The same two versions run with the authors' real-time settings, which the text compares with |
| `fls_detections.npz` | The FLS detections of every second frame: the frame times, the number of points per frame and the row and column of each cell that SOCA-CFAR kept. `common.fls_scans` turns them into points with the equations of the method chapter |
| `ground_truth.npz` | Time, position and heading of the vehicle |
| `route.json` | Lap starts, turbid zones and the passes along the smooth stretch |
| `replay_frames.npz` | The camera and FLS images at two frames per second, for `replay_run.py` only |

The cave walls drawn in grey in the top views are the FLS scans placed at the true pose (`common.cave_walls`).

The four variants of MMCN are named as follows.

| In this package | In the report |
|---|---|
| `mmcn` | MMCN |
| `mmcn_no_checks` | MMCN, no health checks |
| `sonar_only` | Sonar only |
| `imu_orbslam3` | IMU + ORB-SLAM3 |

## Where the logs come from

The estimator files are the output of `../MMCN/run_mmcn.py`, one file per seed, in the same format. The ORB-SLAM3 logs are the output of `../ORB-SLAM3/run_orbslam3.sh`, with a line cut off at the end of the run left out, and the SVIn2 tracks come from `eval_svin.py` in `../SVIn2`. The simulator run itself is made with `../Simulator`.
