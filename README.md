# Localization of UUVs in Underwater Caves with Degrading Acoustic and Vision Sensors

Code and results of the specialization project in TPK4560 Robotics and Automation at NTNU, autumn 2026, by Benjamin Færestrand. Supervisor Eleni Kelasidi, co-supervisor Marco Job.

## The project

The project asks whether a small ROV without a DVL or external positioning can localize itself in an underwater cave, also when one of its sensors degrades. A camera goes blind in turbid water, and a forward-looking sonar (FLS) cannot fix its position along a smooth, self-similar passage. The two fail in different places, so one can cover for the other if the estimator can tell from its own data which sensor to trust.

The method is called MMCN (Multi-Modal Cave Navigation). An inertial backbone of IMU, AHRS and depth links the states of a factor graph, solved with a fixed-lag smoother. A camera manager (ORB-SLAM3, stereo-inertial) and an FLS manager (SOCA-CFAR and ICP) each check the health of their own sensor and add relative-motion factors only when the sensor can be trusted. The FLS manager leaves out the directions the walls cannot fix.

MMCN is tested in a cave built for the Godot UUV simulator, with four turbid zones and a smooth stretch on a two-lap route of 490 m, repeated with ten noise seeds. It is compared with MMCN without health checks, sonar only, IMU with ORB-SLAM3, and SVIn2.

## Contents

Everything used for the report is in [`Report_final/`](Report_final/). Its [README](Report_final/README.md) describes each folder and the order in which they were run. The logs of all runs are included, so the tables and figures of the results chapter can be made again without the simulator, ORB-SLAM3 or SVIn2.

## Watch a run through the cave

`replay_run.py` plays a run back as the vehicle drove it. It shows the camera image, the FLS image with its detections, the estimate on a map of the cave, and when each manager judges its sensor unhealthy. It needs Python 3.9 or newer.

```
cd Report_final/Results
python3 -m venv .venv
source .venv/bin/activate          # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
python replay_run.py
```

This opens a window with MMCN in seed 5. Space pauses, the arrow keys jump 10 s or change the speed, `z` follows the vehicle on the map, `c` shows or hides the sonar detections, and a click in the timeline jumps there. Some other runs:

```
python replay_run.py --seed 7 --variant mmcn_no_checks    # seed 7 without health checks, where it fails
python replay_run.py --start 280 --speed 5                # from the second turbid zone, slower
python replay_run.py --save output/replay.mp4 --speed 20  # the whole run as a video (needs ffmpeg)
```

To make every table, number and figure of the results chapter, run `python make_all.py` in the same folder. It takes about 40 s and writes to `Report_final/Results/output/`.
