#!/usr/bin/env python3
"""
Simulator run -> ROS1 bag for SVIn2 (okvis_node_synchronous, ros1 branch), topics as in the
AFRL stereo-rig bags the synchronous node reads:

    /slave1/image_raw/compressed   sensor_msgs/CompressedImage   left camera  (JPEG from the logger)
    /slave2/image_raw/compressed   sensor_msgs/CompressedImage   right camera (0.12 m to the right)
    /imu/imu                       sensor_msgs/Imu               IMU in body FRD (synth_imu.py, imu.csv)
    /imagenex831l/range            imagenex831l/ProcessedRange   profiling sonar (msis_profiling.csv)
    /bar30/depth                   depth_node_py/Depth           depth from pressure, m

Frames: the IMU frame S is the body FRD frame at the vehicle origin (synth_imu.py, lever 0). The
yaml written next to the bag (svin_config.yaml) has the camera and sonar extrinsics in S from the
simulator scene, intrinsics from the camera's vertical fov (Godot Camera3D keeps the
height: f = (h/2) / tan(fov/2)).

Sonar intensities: the logged bin values (float, arbitrary units) are mapped to uint8 with one
global scale for the whole run (255 / the 99.9th percentile of the non-zero bins), clipped. SVIn2
takes the strongest bin and needs it above 10 (of 255).

    python svin_bag.py <run folder> <out.bag> [--t0 0] [--t1 1e9]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

P_ATM, RHO, G = 101325.0, 1025.0, 9.807          # as sim/godot_log.py (EnvironmentManager defaults)

# --- scene geometry (Godot vehicle axes x fwd, y up, z right -> FRD: (x, z, -y)) -----------------
CAM_L_GODOT = (0.159, 0.0, 0.0447)
CAM_R_GODOT = (0.159, 0.0, 0.1647)
SONAR_GODOT = (0.30, 0.0, 0.0)
IMG_W, IMG_H, FOV_V_DEG = 640, 480, 80.0


def frd(p):
    return np.array([p[0], p[2], -p[1]])


def T(R, t):
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = R, t
    return M


# camera: OKVIS camera frame x right, y down, z forward -> in FRD columns (0,1,0), (0,0,1), (1,0,0)
R_SC = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float)
# sonar So: x = left, y = up (head angle 0 = left, 90 = up; checked against the mesh), z = forward
R_SSO = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)


def config(out_yaml, use_sonar=True, use_depth=True, loop=False, imu_noise=None, n_cams=2):
    f = (IMG_H / 2) / np.tan(np.radians(FOV_V_DEG / 2))
    cams = []
    for p in (CAM_L_GODOT, CAM_R_GODOT)[:n_cams]:
        M = T(R_SC, frd(p))
        cams.append(dict(T_SC=[float(x) for x in M.ravel()], image_dimension=[IMG_W, IMG_H],
                         distortion_coefficients=[0.0, 0.0, 0.0, 0.0], distortion_type="radialtangential",
                         focal_length=[float(f), float(f)], principal_point=[(IMG_W - 1) / 2, (IMG_H - 1) / 2]))
    Mso = T(R_SSO, frd(SONAR_GODOT))
    n = imu_noise or {}
    txt = "%YAML:1.0\ncameras:\n"
    for c in cams:
        txt += ("    - {T_SC:\n       [" + ",\n        ".join(", ".join(f"{v:.6f}" for v in c["T_SC"][4 * i:4 * i + 4]) for i in range(4)) + "],\n"
                f"       image_dimension: [{IMG_W}, {IMG_H}],\n       distortion_coefficients: [0.0, 0.0, 0.0, 0.0],\n"
                f"       distortion_type: radialtangential,\n       focal_length: [{f:.4f}, {f:.4f}],\n"
                f"       principal_point: [{(IMG_W - 1) / 2:.1f}, {(IMG_H - 1) / 2:.1f}]}}\n\n")
    so = ",\n         ".join(", ".join(f"{v:.6f}" for v in Mso.ravel()[4 * i:4 * i + 4]) for i in range(4))
    txt += f"""
camera_params:
    camera_rate: 20
    sigma_absolute_translation: 0.0
    sigma_absolute_orientation: 0.0
    sigma_c_relative_translation: 0.0
    sigma_c_relative_orientation: 0.0

imu_params:
    a_max: 176.0
    g_max: 7.8
    sigma_g_c: {n.get('sigma_g_c', 6.1e-5 * 5):.3e}   # gyro noise density [rad/s/sqrt(Hz)]: synth_imu's 6.1e-5 x5, the inflation in SVIn2's own configs
    sigma_a_c: {n.get('sigma_a_c', 1.4e-3 * 5):.3e}   # accel noise density [m/s^2/sqrt(Hz)]: 1.4e-3 x5
    sigma_bg: 0.03
    sigma_ba: 0.1
    sigma_gw_c: {n.get('sigma_gw_c', 2e-6 * 5):.3e}
    sigma_aw_c: {n.get('sigma_aw_c', 3e-5 * 5):.3e}
    tau: 3600.0
    g: 9.807
    a0: [ 0.0, 0.0, 0.0 ]
    imu_rate: 200
    T_BS:
        [1.0, 0.0, 0.0, 0.0,
         0.0, 1.0, 0.0, 0.0,
         0.0, 0.0, 1.0, 0.0,
         0.0, 0.0, 0.0, 1.0]

sonar_params:
    T_SSo:
        [{so}]

numKeyframes: 5
numImuFrames: 3

ceres_options:
    minIterations: 3
    maxIterations: 10
    timeLimit: -1.0

detection_options:
    threshold: 40.0
    octaves: 0
    maxNoKeypoints: 400

imageDelay: 0.0
displayImages: false
publishDebugImages: false
useDriver: false

publishing_options:
    publish_rate: 200
    publishLandmarks: false
    landmarkQualityThreshold: 1.0e-2
    maximumLandmarkQuality: 0.05
    maxPathLength: 20
    publishImuPropagatedState: false
    T_Wc_W:
        [1.0000, 0.0000, 0.0000, 0.0000,
         0.0000, 1.0000, 0.0000, 0.0000,
         0.0000, 0.0000, 1.0000, 0.0000,
         0.0000, 0.0000, 0.0000, 1.0000]
    trackedBodyFrame: B
    velocitiesFrame: Wc

isSonarUsed: {'true' if use_sonar else 'false'}
isDepthUsed: {'true' if use_depth else 'false'}
histogramMethod: "NONE"
claheClipLimit: 1.0
claheTilesGridSize: 4
resizeFactor: 1.0

loop_closure_params:
    enable: {1 if loop else 0}
    min_correspondences: 25
    pnp_reprojection_threshold: 20.0
    pnp_ransac_iterations: 100
    keyframe_queue: -1
    max_yaw_diff: 25.0
    max_position_diff: 5.0

health:
    enable: 0
    min_keypoints: 15
    consecutive_keyframes: 3
    keyframe_wait_time: 2.0
    kps_per_quadrant: 1

global_map_params:
    enable: 0
    min_landmark_quality: 0.01

output_params:
    debug: 0
    output_dir: /tmp/
"""
    Path(out_yaml).write_text(txt)


def stamp(msg, t):
    import rospy
    msg.header.stamp = rospy.Time.from_sec(float(t))
    return msg


def images(folder, sub, prefix):
    d = Path(folder) / sub
    a = np.genfromtxt(d / f"{prefix}_timestamps.csv", delimiter=",", names=True)
    out = []
    for fr, t in zip(np.atleast_1d(a["frame"]), np.atleast_1d(a["t_s"])):
        for ext in ("jpg", "png"):
            f = d / f"{prefix}_{int(fr):06d}.{ext}"
            if f.exists():
                out.append((float(t), f, ext))
                break
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("bag")
    ap.add_argument("--t0", type=float, default=0.0)
    ap.add_argument("--t1", type=float, default=1e9)
    a = ap.parse_args()

    import rosbag
    import cv2
    from sensor_msgs.msg import CompressedImage, Imu
    from imagenex831l.msg import ProcessedRange
    from depth_node_py.msg import Depth

    run = Path(a.run)
    keep = lambda t: a.t0 <= t <= a.t1
    L = images(run, "camera", "camera_sensor")
    stereo = (run / "camera_right").exists()
    R = images(run, "camera_right", "camera_right") if stereo else L
    # stereo pairs: the synchronous node steps both cameras together, keep frames with a partner within 1 ms
    tr = np.array([t for t, _, _ in R])
    pairs = []
    for t, f, e in L:
        j = int(np.argmin(np.abs(tr - t)))
        if abs(tr[j] - t) < 1e-3 and keep(t):
            pairs.append((t, f, e, R[j][1], R[j][2]))
    imu = np.genfromtxt(run / "imu.csv", delimiter=",", names=True)
    pres = np.genfromtxt(run / "pressure.csv", delimiter=",", names=True)
    have_sonar = (run / "msis_profiling.csv").exists()
    son = np.loadtxt(run / "msis_profiling.csv", delimiter=",", skiprows=1) if have_sonar else np.zeros((1, 502))
    bins = son[:, 2:]
    nz = bins[bins > 0]
    scale = 255.0 / (np.percentile(nz, 99.9) if nz.size else 1.0)
    stats = dict(pairs=len(pairs), imu=int(len(imu)), depth=int(len(pres)), sonar=int(len(son)),
                 sonar_scale=float(scale), n_bins=int(bins.shape[1]))

    with rosbag.Bag(a.bag, "w") as bag:
        for t, fl, el, fr, er in pairs:
            for top, f, e in (("/slave1/image_raw/compressed", fl, el), ("/slave2/image_raw/compressed", fr, er))[:2 if stereo else 1]:
                m = CompressedImage()
                m.format = "jpeg" if e == "jpg" else "png"
                if e == "jpg":
                    m.data = f.read_bytes()
                else:  # png from an older run: re-encode as jpeg (the node decodes any format)
                    m.data = cv2.imencode(".jpg", cv2.imread(str(f)), [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
                bag.write(top, stamp(m, t), t=m.header.stamp)
        for r in imu:
            t = float(r["t_s"])
            if not keep(t):
                continue
            m = Imu()
            m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z = r["accel_x"], r["accel_y"], r["accel_z"]
            m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z = r["gyro_x"], r["gyro_y"], r["gyro_z"]
            m.orientation.w = 1.0
            m.orientation_covariance[0] = -1.0
            bag.write("/imu/imu", stamp(m, t), t=m.header.stamp)
        for t, p in zip(pres["t_s"], pres["pressure_pa"]):
            if not keep(t):
                continue
            m = Depth()
            m.depth = float((p - P_ATM) / (RHO * G))
            bag.write("/bar30/depth", stamp(m, t), t=m.header.stamp)
        if not have_sonar:  # the synchronous node needs the topic: one all-zero ping (dropped by SVIn2's max > 10)
            son[0, 0] = pairs[0][0]
        for row in son:
            t = float(row[0])
            if not keep(t):
                continue
            m = ProcessedRange()
            m.intensity = np.clip(row[2:] * scale, 0, 255).astype(np.uint8).tobytes()
            m.head_position = float(row[1])
            m.max_range = 6.0
            m.step_direction = False
            bag.write("/imagenex831l/range", stamp(m, t), t=m.header.stamp)
    stats.update(stereo=stereo, sonar_logged=have_sonar)
    Path(a.bag).with_suffix(".json").write_text(json.dumps(stats, indent=1))
    nc = 2 if stereo else 1
    d = Path(a.bag).parent
    config(d / "svin_full.yaml", True and have_sonar, True, n_cams=nc)          # SVIn2: cameras + IMU + sonar + depth
    config(d / "svin_vid.yaml", False, True, n_cams=nc)                         # without sonar
    config(d / "svin_vi.yaml", False, False, n_cams=nc)                         # visual-inertial only (OKVIS)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
