#!/usr/bin/env python3
"""
An underwater cave for the Godot simulator, after Scenario 1 of the MIMOSA paper (Nissov et al.):
a long, narrow, geometrically self-similar tunnel that the robot drives through and back again,
plus a side branch perpendicular to it and the clutter of a real cave (stalactites,
stalagmites, boulders, rubble, wall ledges). Geometry: cave_geometry.py (implicit surface,
marching cubes).

                                 chamber C
                                     |   side branch, 16 m
    chamber A ======================+===== main tunnel 34 m =====[clean stretch]===== chamber B
    (start/end)                  junction                    (self-similar, no objects)

Route: A -> junction -> side branch -> turn in C -> back to the junction -> main tunnel ->
turn in B -> back through the whole main tunnel -> stop near the start in A.

World frame (as in the rest of the code): x, y horizontal, z down. Godot: X = x, Y = -z, Z = y.
The tunnel runs along +x at 8 m depth.

Writes (default --out = <TPK4560-SP>/SimEnvGoDot/Tests/Cave Tunnel):
    data/rock.bin, data/tunnel.bin, data/objects.bin    meshes, read by the scene at start-up
    data/rock.png, data/mud.png                         textures
    keypoints_cave.txt                                  trajectory (PoseSplineFollower)
    cave_tunnel.tscn                                    the scene
    cave_meta.json                                      geometry and trajectory parameters
    cave_preview.png                                    top and side view with the trajectory

mesh .bin: int32 n_vertices, int32 n_indices, float32 positions (n,3), float32 normals (n,3),
float32 uv (n,2) (unused: the materials are triplanar), int32 indices, all in Godot
coordinates, normals pointing into the cave (out of the objects).

    python3 make_cave.py
    python3 make_cave.py --tunnel-variation 0.03 --speed 0.3 --objects 1.5
Needs numpy, scipy, opencv-python, matplotlib and scikit-image.
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np

import cave_geometry as CG
import godot_spline as G

HERE = Path(__file__).resolve().parent


# ---------------------------------------------------------------- mesh output
def normals(V, F, inward_ref=None):
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, F[:, k], fn)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    if inward_ref is not None:
        flip = np.sum(N * (inward_ref - V), 1) < 0
        N[flip] *= -1
    return N


def write_bin(path, V_w, N_w, UV, F):
    """World coordinates in, Godot coordinates out. Godot draws clockwise triangles as front
    faces (and flips the normal of back faces when both sides are drawn), so every triangle is
    wound to be front-facing seen from the side its normal points to."""
    F = F.copy()
    gn = np.cross(V_w[F[:, 1]] - V_w[F[:, 0]], V_w[F[:, 2]] - V_w[F[:, 0]])
    want = N_w[F[:, 0]] + N_w[F[:, 1]] + N_w[F[:, 2]]
    flip = np.sum(gn * want, 1) > 0
    F[flip] = F[flip][:, [0, 2, 1]]
    Vg = V_w @ G.M_WG.T
    Ng = N_w @ G.M_WG.T
    with open(path, "wb") as f:
        f.write(struct.pack("<ii", len(Vg), F.size))
        f.write(Vg.astype("<f4").tobytes())
        f.write(Ng.astype("<f4").tobytes())
        f.write(UV.astype("<f4").tobytes())
        f.write(F.astype("<i4").tobytes())



# ---------------------------------------------------------------- textures
def texture(path, size, seed, kind):
    import cv2
    rng = np.random.default_rng(seed)

    def octave_noise(n_oct, base):
        img = np.zeros((size, size), np.float32)
        for o in range(n_oct):
            r = max(2, int(base * 2 ** o))
            small = rng.normal(size=(r, r)).astype(np.float32)
            small = np.pad(small, 1, mode="wrap")
            big = cv2.resize(small, (size + 2 * size // r, size + 2 * size // r), interpolation=cv2.INTER_CUBIC)
            o0 = size // r
            img += big[o0:o0 + size, o0:o0 + size] * 0.6 ** o
        return (img - img.mean()) / (img.std() + 1e-9)

    if kind == "rock":
        n = octave_noise(7, 4)
        speck = (rng.random((size, size)) < 0.004).astype(np.float32)
        speck = cv2.GaussianBlur(speck, (0, 0), 1.5) * 25
        cracks = np.abs(octave_noise(4, 6))
        cracks = np.clip(1 - cracks * 4, 0, 1) ** 3
        g = 0.45 + 0.13 * n + 0.15 * speck - 0.25 * cracks
        col = np.stack([g * 0.85, g * 0.95, g * 1.0], -1)          # BGR, slightly brown-grey
    else:                                                           # mud: low contrast, few details
        n = octave_noise(5, 3)
        speck = (rng.random((size, size)) < 0.0008).astype(np.float32)
        speck = cv2.GaussianBlur(speck, (0, 0), 1.2) * 12
        g = 0.42 + 0.04 * n + 0.08 * speck
        col = np.stack([g * 0.75, g * 0.9, g * 0.95], -1)
    cv2.imwrite(str(path), np.clip(col * 255, 0, 255).astype(np.uint8))



# ---------------------------------------------------------------- trajectory
def waypoints():
    """A -> junction -> side branch -> C (turn) -> junction -> main tunnel -> B (turn) -> A."""
    JX, Z0 = CG.JX, CG.Z0
    wp = [(-1.6, 0.8, 7.9), (-0.6, 1.0, 7.8), (0.9, 0.6, 7.9), (2.5, 0.1, 8.0), (4.0, -0.2, 8.0),
          (5.5, -0.35, 8.05), (7.0, -0.45, 8.0), (8.5, -0.45, 7.95)]
    wp += [(9.7, -0.2, 7.9), (10.6, 0.5, 7.85), (11.1, 1.6, 7.8)]                  # turn into the branch
    for y in np.arange(3.0, 14.6, 1.4):                                         # branch, outbound (x > JX)
        zc = Z0 - 0.3 * CG.smoothstep(0, CG.BRANCH["y1"], y)
        wp.append((JX + 0.3 + 0.15 * np.sin(2 * np.pi * y / 9), y, zc + 0.1 * np.sin(2 * np.pi * y / 6)))
    c = CG.CHAMBERS["C"]["c"]
    wp += [(JX + 0.7, 16.2, c[2]), (JX + 1.1, 17.8, c[2] - 0.1), (JX + 0.5, 19.3, c[2] - 0.1),        # turn in C
           (JX - 0.6, 19.4, c[2]), (JX - 1.2, 18.2, c[2] + 0.05), (JX - 0.8, 16.4, c[2] + 0.05)]
    for y in np.arange(14.6, 2.9, -1.4):                                        # branch, return (x < JX)
        zc = Z0 - 0.3 * CG.smoothstep(0, CG.BRANCH["y1"], y)
        wp.append((JX - 0.3 + 0.12 * np.sin(2 * np.pi * y / 7), y, zc + 0.08 * np.sin(2 * np.pi * y / 5)))
    wp += [(JX - 0.2, 1.7, 7.95), (JX + 0.4, 0.6, 8.0), (JX + 1.5, 0.1, 8.0)]   # turn into the main tunnel
    for x in np.arange(13.5, 31.0, 1.5):                                        # main tunnel, outbound
        wp.append((x, 0.25 + 0.22 * np.sin(2 * np.pi * x / 13), 7.95 + 0.06 * np.sin(2 * np.pi * x / 9)))
    wp += [(32.0, 0.6, 7.95), (33.2, 1.1, 7.9), (34.4, 1.05, 7.85), (35.1, 0.25, 7.9),      # turn in chamber B
           (34.85, -0.65, 8.0), (33.8, -1.1, 8.05), (32.6, -0.95, 8.05), (31.6, -0.4, 8.0)]
    for x in np.arange(30.5, 3.0, -1.5):                                        # main tunnel, return
        wp.append((x, -0.35 + 0.15 * np.sin(2 * np.pi * x / 11 + 1.0), 7.95 + 0.06 * np.sin(2 * np.pi * x / 7)))
    wp += [(2.0, -0.3, 8.0), (0.4, -0.55, 7.9), (-0.9, -0.2, 7.85), (-1.4, 0.5, 7.85)]
    return np.array(wp)


def trajectory(speed, dwell=4.0, dt=0.2, seed=2):
    """Smooth trajectory through the waypoints, starting and ending at rest. Returns keypoint rows
    (Godot), the world trajectory (t, x, y, z, roll, pitch, yaw) and a summary."""
    from scipy.interpolate import CubicSpline
    wp = waypoints()
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(wp, axis=0), axis=1))]
    cs = CubicSpline(seg, wp, bc_type="natural")
    Ltot = seg[-1]
    # arc length of the spline, then a speed profile with ramps (start and end at rest)
    u = np.linspace(0, Ltot, 20001)
    d = cs(u, 1)
    arc = np.r_[0, np.cumsum(0.5 * (np.linalg.norm(d[1:], axis=1) + np.linalg.norm(d[:-1], axis=1)) * np.diff(u))]
    L = arc[-1]
    ramp = 2.0                                                          # s to reach the cruise speed
    T_move = L / speed + ramp
    t = np.arange(0, T_move + 2 * dwell + 1e-9, dt)
    tm = np.clip(t - dwell, 0, T_move)
    # distance travelled with smooth accel/decel (cosine ramps)
    def dist(tt):
        a = np.where(tt < ramp, speed * (tt - ramp / np.pi * np.sin(np.pi * tt / ramp)) / 2, 0.0)
        mid = speed * ramp / 2 + speed * (tt - ramp)
        te = T_move - tt
        e = L - np.where(te < ramp, speed * (te - ramp / np.pi * np.sin(np.pi * te / ramp)) / 2, 0.0)
        return np.where(tt < ramp, a, np.where(te < ramp, e, mid))
    sd = np.clip(dist(tm), 0, L)
    uu = np.interp(sd, arc, u)
    pos = cs(uu)
    vel = cs(uu, 1)
    yaw = np.unwrap(np.arctan2(vel[:, 1], vel[:, 0]))
    yaw[t <= dwell] = yaw[np.argmax(t > dwell)]
    yaw[t >= dwell + T_move] = yaw[np.nonzero(t < dwell + T_move)[0][-1]]
    # smooth the heading a little (the spline's heading changes fast in the turn)
    k = int(1.0 / dt)
    yaw = np.convolve(np.pad(yaw, k, mode="edge"), np.ones(2 * k + 1) / (2 * k + 1), mode="same")[k:-k]
    rng = np.random.default_rng(seed)
    ph = rng.uniform(0, 2 * np.pi, 4)
    moving = np.clip(np.minimum(tm, T_move - tm) / ramp, 0, 1)
    roll = np.radians(2.0) * np.sin(2 * np.pi * t / 6.5 + ph[0]) * moving
    pitch = np.radians(1.5) * np.sin(2 * np.pi * t / 9.0 + ph[1]) * moving
    rows, world = [], []
    for ti, p, r_, p_, y_ in zip(t, pos, roll, pitch, yaw):
        R = G.rz(y_) @ G.ry(p_) @ G.rx(r_)
        B = G.R_wb_to_godot_basis(R)
        e = G.euler_yxz(B)
        g = G.M_WG @ p
        rows.append([ti, *g, *e])
        world.append([ti, *p, r_, p_, y_])
    return np.array(rows), np.array(world), dict(length_m=float(L), duration_s=float(t[-1]), dwell_s=dwell,
                                                  speed=speed)




# ---------------------------------------------------------------- Godot scene
BUILDER = """extends Node3D

## Builds the cave from the meshes written by sim/cave/make_cave.py (no import step needed).
## The materials are triplanar in world space (no UVs needed).
@export var data_dir: String = 'res://Tests/Cave Tunnel/data'
@export var rov_parent: NodePath

func _ready() -> void:
\tvar parts = [['rock', 'rock.png', 0.95, 0.33], ['tunnel', 'mud.png', 0.9, 0.5], ['objects', 'rock.png', 0.95, 0.5]]
\tfor p in parts:
\t\tvar mesh := _load_mesh(data_dir + '/' + p[0] + '.bin')
\t\tif mesh == null:
\t\t\tpush_error('cave: cannot read ' + p[0])
\t\t\tcontinue
\t\tvar mat := StandardMaterial3D.new()
\t\tvar img := Image.load_from_file(data_dir + '/' + p[1])
\t\tif img != null:
\t\t\timg.generate_mipmaps()
\t\t\tmat.albedo_texture = ImageTexture.create_from_image(img)
\t\tmat.roughness = p[2]
\t\tmat.uv1_triplanar = true
\t\tmat.uv1_world_triplanar = true
\t\tmat.uv1_scale = Vector3(p[3], p[3], p[3])
\t\tmat.cull_mode = BaseMaterial3D.CULL_BACK   # not DISABLED: then the sonars read flipped normals (no echo)
\t\tmat.texture_filter = BaseMaterial3D.TEXTURE_FILTER_LINEAR_WITH_MIPMAPS_ANISOTROPIC
\t\tvar mi := MeshInstance3D.new()
\t\tmi.name = p[0]
\t\tmi.mesh = mesh
\t\tmi.material_override = mat
\t\tadd_child(mi)
\t# the BlueROV2 model, if it is in the project (only for the free camera view)
\tvar rov_path := 'res://BlueRov2/assets/blue_rov_2_obj_with_uv.obj'
\tif not rov_parent.is_empty() and ResourceLoader.exists(rov_path):
\t\tvar rov := MeshInstance3D.new()
\t\trov.mesh = load(rov_path)
\t\trov.transform = Transform3D(Basis.IDENTITY.scaled(Vector3(0.1, 0.1, 0.1)), Vector3(-0.0437, 0, 0.0421))
\t\tvar tex_path := 'res://BlueRov2/assets/blue_rov_uv.png'
\t\tif ResourceLoader.exists(tex_path):
\t\t\tvar m2 := StandardMaterial3D.new()
\t\t\tm2.albedo_texture = load(tex_path)
\t\t\trov.material_override = m2
\t\tget_node(rov_parent).add_child.call_deferred(rov)

func _load_mesh(path: String) -> ArrayMesh:
\tvar f := FileAccess.open(path, FileAccess.READ)
\tif f == null:
\t\treturn null
\tvar nv := f.get_32()
\tvar ni := f.get_32()
\tvar pos := f.get_buffer(nv * 12).to_float32_array()
\tvar nrm := f.get_buffer(nv * 12).to_float32_array()
\tvar uvf := f.get_buffer(nv * 8).to_float32_array()
\tvar idx := f.get_buffer(ni * 4).to_int32_array()
\tvar v := PackedVector3Array()
\tvar n := PackedVector3Array()
\tvar uv := PackedVector2Array()
\tv.resize(nv)
\tn.resize(nv)
\tuv.resize(nv)
\tfor i in nv:
\t\tv[i] = Vector3(pos[3 * i], pos[3 * i + 1], pos[3 * i + 2])
\t\tn[i] = Vector3(nrm[3 * i], nrm[3 * i + 1], nrm[3 * i + 2])
\t\tuv[i] = Vector2(uvf[2 * i], uvf[2 * i + 1])
\tvar arrays := []
\tarrays.resize(Mesh.ARRAY_MAX)
\tarrays[Mesh.ARRAY_VERTEX] = v
\tarrays[Mesh.ARRAY_NORMAL] = n
\tarrays[Mesh.ARRAY_TEX_UV] = uv
\tarrays[Mesh.ARRAY_INDEX] = idx
\tvar m := ArrayMesh.new()
\tm.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays)
\treturn m
"""


def tscn_string(src):
    """Escape GDScript source for a quoted string in a .tscn file."""
    return src.replace("\\", "\\\\").replace('"', '\\"')


def write_scene(out, kp, tinfo, a):
    """cave_tunnel.tscn: the Sim2Real sensor set (same scripts and uids) with the DVL looking down,
    lights on the vehicle, the MSIS logged, and the cave built at start-up."""
    start = kp[0]
    rel = "res://Tests/Cave Tunnel"
    frames = int((tinfo["duration_s"] + 3.0) * 60)
    T = lambda rows, o: "Transform3D(" + ", ".join(f"{v:.8g}" for v in list(np.asarray(rows).ravel()) + list(o)) + ")"  # noqa: E731
    fwd = [[0, 0, -1], [0, 1, 0], [1, 0, 0]]           # rows: local -Z -> +X (forward), as the camera in Sim2Real
    c10, s10 = np.cos(np.radians(10)), np.sin(np.radians(10))
    fls = [[0, s10, -c10], [0, c10, s10], [1, 0, 0]]    # forward, 10 deg down (as Sim2Real)
    cam_pos = G.M_WG @ np.array([-3.2, 0.0, 7.6])
    txt = f"""[gd_scene format=3]

[ext_resource type="PackedScene" uid="uid://bdiud7qb1miil" path="res://Environments/Environment.scn" id="env"]
[ext_resource type="Script" uid="uid://dl3vqwntgpd" path="res://addons/uuv_simulator/Tools and dataclasses/Spline/pose_spline_follower.gd" id="spline"]
[ext_resource type="Script" uid="uid://cesytn422fws" path="res://addons/uuv_simulator/Sensors/Sonar/FLS/fls_sensor.gd" id="fls"]
[ext_resource type="Script" uid="uid://dj2qtyimrwq0v" path="res://addons/uuv_simulator/Tools and dataclasses/axis_frame.gd" id="frame"]
[ext_resource type="Script" uid="uid://dep6q341h5iag" path="res://addons/uuv_simulator/Sensors/Sonar/FLS/fls_image_logger.gd" id="fls_log"]
[ext_resource type="Script" uid="uid://c81r2ar4pamvy" path="res://addons/uuv_simulator/Sensors/Pressure/pressure_sensor.gd" id="pres"]
[ext_resource type="Script" uid="uid://b7h7uhqsp8tcy" path="res://addons/uuv_simulator/Sensors/Pressure/pressure_to_csv.gd" id="pres_log"]
[ext_resource type="Script" uid="uid://dm0ew8hvv4xqm" path="res://addons/uuv_simulator/Sensors/Camera/FreeCam.gd" id="freecam"]
[ext_resource type="Script" uid="uid://b8quniv3hmjwl" path="res://addons/uuv_simulator/Sensors/DVL/dvl.gd" id="dvl"]
[ext_resource type="Script" uid="uid://djgwt684w5fff" path="res://addons/uuv_simulator/Sensors/DVL/dvl_to_csv.gd" id="dvl_log"]
[ext_resource type="Script" uid="uid://h4v8n08q46ty" path="res://addons/uuv_simulator/Sensors/Camera/camera_sensor.gd" id="cam"]
[ext_resource type="Script" uid="uid://ddmye0p22y0by" path="res://addons/uuv_simulator/Sensors/Camera/camera_image_logger.gd" id="cam_log"]
[ext_resource type="Script" uid="uid://3erwhv1gigqr" path="res://addons/uuv_simulator/Sensors/Sonar/MSIS/msis_sensor.gd" id="msis"]
[ext_resource type="Script" uid="uid://bk3tpjt2ycdi6" path="res://addons/uuv_simulator/Sensors/Sonar/MSIS/msis_to_csv.gd" id="msis_log"]
[ext_resource type="Script" uid="uid://ke128xsdhhl0" path="res://addons/uuv_simulator/Sensors/Ground Truth/ground_truth.gd" id="gt"]
[ext_resource type="Script" uid="uid://lxmgv8ffg0k2" path="res://addons/uuv_simulator/Sensors/Ground Truth/ground_truth_to_csv.gd" id="gt_log"]

[sub_resource type="GDScript" id="root_script"]
script/source = "extends Node3D

## Cave Tunnel: written by sim/cave/make_cave.py. Run:
##   Godot --path SimEnvGoDot 'res://Tests/Cave Tunnel/cave_tunnel.tscn' --fixed-fps 60 --quit-after {frames}

func _process(delta: float) -> void:
\\t$\\"FPS\\".text = \\"FPS: \\" + str(Engine.get_frames_per_second()) + \\"  sim time: \\" + \\"%.1f\\" % SimulationClock.sim_time + \\" / {tinfo['duration_s']:.0f} s\\"
"

[sub_resource type="GDScript" id="builder"]
script/source = "{tscn_string(BUILDER)}"

[sub_resource type="Resource" id="f_gt"]
script = ExtResource("frame")
[sub_resource type="Resource" id="f_fls"]
script = ExtResource("frame")
[sub_resource type="Resource" id="f_pres"]
script = ExtResource("frame")
[sub_resource type="Resource" id="f_cam"]
script = ExtResource("frame")
[sub_resource type="Resource" id="f_msis"]
script = ExtResource("frame")
[sub_resource type="Resource" id="f_dvl"]
script = ExtResource("frame")

[sub_resource type="GDScript" id="fls_view"]
resource_name = "fls_view"
script/source = "extends TextureViewer

@export var sensor: FLS

func _get_texture() -> Texture2D:
\\treturn sensor.get_sonar_sector_texture()
"

[sub_resource type="GDScript" id="cam_view"]
resource_name = "camera view"
script/source = "extends TextureViewer

@export var sensor: CameraSensor

func _get_texture() -> Texture2D:
\\treturn sensor.get_output_texture()
"

[node name="Cave_Tunnel" type="Node3D"]
script = SubResource("root_script")

[node name="Environment" parent="." instance=ExtResource("env")]
water_condition = {a.water}

[node name="Cave" type="Node3D" parent="."]
script = SubResource("builder")
data_dir = "{rel}/data"
rov_parent = NodePath("../PoseSplineFollower")

[node name="PoseSplineFollower" type="Node3D" parent="."]
transform = {T(G.from_euler_yxz(start[4:7]), start[1:4])}
script = ExtResource("spline")
keypoints_path = "{rel}/keypoints_cave.txt"
override_start_pose = false

[node name="LampLeft" type="SpotLight3D" parent="PoseSplineFollower"]
transform = {T(fwd, (0.22, 0.02, -0.16))}
light_energy = {a.light}
spot_range = 12.0
spot_angle = 38.0
shadow_enabled = true

[node name="LampRight" type="SpotLight3D" parent="PoseSplineFollower"]
transform = {T(fwd, (0.22, 0.02, 0.16))}
light_energy = {a.light}
spot_range = 12.0
spot_angle = 38.0
shadow_enabled = true

[node name="FLS" type="Node3D" parent="PoseSplineFollower"]
transform = {T(fls, (0.09, 0.11, 0.04))}
script = ExtResource("fls")
max_range_m = 10.0
source_gain = 20.0
tvg_exponent = 2.0
gaussian_filter = 0
add_noise_intensity_sigma = 0.0
mul_noise_range_sigma = 0.0
echo_decay_length_m = 0.02
sample_rate = {a.fls_hz}
output_frame = SubResource("f_fls")

[node name="PressureSensor" type="Node3D" parent="PoseSplineFollower"]
transform = Transform3D(1, 0, 0, 0, 1, 0, 0, 0, 1, -0.21, 0, 0)
script = ExtResource("pres")
noise_std = 23.0
sample_rate = 16.0
output_frame = SubResource("f_pres")

[node name="GroundTruth" type="Node3D" parent="PoseSplineFollower/PressureSensor"]
script = ExtResource("gt")
sample_rate = {a.gt_hz}
output_frame = SubResource("f_gt")

[node name="CameraSensor" type="Node3D" parent="PoseSplineFollower"]
transform = {T(fwd, (0.159, 0, 0.0447))}
script = ExtResource("cam")
resolution = Vector2i({a.cam_w}, {a.cam_h})
fov_deg = 80.0
brightness = 0.1
contrast = 1.3
saturation = 1.5
noise_amount = 0.015
sample_rate = {a.cam_hz}
output_frame = SubResource("f_cam")

[node name="MSIS" type="Node3D" parent="PoseSplineFollower"]
transform = Transform3D(1, 0, 0, 0, 1, 0, 0, 0, 1, 0.07, 0.16, -0.08)
script = ExtResource("msis")
deg_per_sec = 45.0
scan_direction = 1
angle_start = 90.0
max_range_m = 5.0
vertical_beam_angle = 25.0
n_bins = 1024
source_gain = 10.0
mul_noise_intensity_sigma = 0.5
sample_rate = 45.0
output_frame = SubResource("f_msis")

[node name="DVL" type="Node3D" parent="PoseSplineFollower"]
transform = Transform3D(1, 0, 0, 0, 1, 0, 0, 0, 1, 0.05, -0.12, 0.0)
script = ExtResource("dvl")
beam_orientation_offset = 45.0
beam_seperation_angle = 22.5
beam_angle = 3.4
add_velocity_sigma_bt = Vector3(0.01, 0.01, 0.01)
mul_velocity_sigma_bt = Vector3(0.005, 0.005, 0.005)
add_velocity_sigma_wt = Vector3(0.01, 0.01, 0.01)
mul_velocity_sigma_wt = Vector3(0.005, 0.005, 0.005)
add_range_sigma = 0.01
boundary_far = 30.0
sample_rate = 8.0
output_frame = SubResource("f_dvl")

[node name="CanvasLayer" type="CanvasLayer" parent="."]

[node name="FLS texture" type="TextureRect" parent="CanvasLayer" node_paths=PackedStringArray("sensor")]
script = SubResource("fls_view")
sensor = NodePath("../../PoseSplineFollower/FLS")
initial_size = Vector2(200, 250)
initial_offset = Vector2(50, 300)

[node name="Camera texture" type="TextureRect" parent="CanvasLayer" node_paths=PackedStringArray("sensor")]
offset_right = 40.0
offset_bottom = 40.0
script = SubResource("cam_view")
sensor = NodePath("../../PoseSplineFollower/CameraSensor")
initial_size = Vector2(100, 200)
initial_offset = Vector2(50, 50)

[node name="FreeCam" type="Camera3D" parent="."]
transform = {T(fwd, cam_pos)}
script = ExtResource("freecam")

[node name="FPS" type="Label" parent="."]
offset_right = 40.0
offset_bottom = 23.0

[node name="Loggers" type="Node" parent="."]

[node name="FLSImageLogger" type="Node" parent="Loggers" node_paths=PackedStringArray("sensor")]
script = ExtResource("fls_log")
sensor = NodePath("../../PoseSplineFollower/FLS")
filename = "Fls"
create_timestamped_name = false
subdirectory = "FLS images"

[node name="PressureToCSV" type="Node" parent="Loggers" node_paths=PackedStringArray("sensor")]
script = ExtResource("pres_log")
sensor = NodePath("../../PoseSplineFollower/PressureSensor")
filename = "pressure"
create_timestamped_name = false

[node name="GroundTruthToCSV" type="Node" parent="Loggers" node_paths=PackedStringArray("ground_truth")]
script = ExtResource("gt_log")
ground_truth = NodePath("../../PoseSplineFollower/PressureSensor/GroundTruth")
filename = "ground_truth_at_pressure"
create_timestamped_name = false

[node name="CameraImageLogger" type="Node" parent="Loggers" node_paths=PackedStringArray("sensor")]
script = ExtResource("cam_log")
sensor = NodePath("../../PoseSplineFollower/CameraSensor")
filename = "camera_sensor"
create_timestamped_name = false
subdirectory = "camera"

[node name="MSISToCSV" type="Node" parent="Loggers" node_paths=PackedStringArray("msis")]
script = ExtResource("msis_log")
msis = NodePath("../../PoseSplineFollower/MSIS")
write_header = true
filename = "msis"
create_timestamped_name = false

[node name="DVLToCSV" type="Node" parent="Loggers" node_paths=PackedStringArray("dvl")]
script = ExtResource("dvl_log")
dvl = NodePath("../../PoseSplineFollower/DVL")
filename = "dvl"
create_timestamped_name = false
"""
    (out / "cave_tunnel.tscn").write_text(txt)
    return frames



def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(HERE.parents[1] / "SimEnvGoDot" / "Tests" / "Cave Tunnel"))
    ap.add_argument("--speed", type=float, default=0.35, help="m/s cruise speed")
    ap.add_argument("--tunnel-variation", type=float, default=0.0,
                    help="wall variation along the clean stretch of the main tunnel (0 = perfectly self-similar)")
    ap.add_argument("--objects", type=float, default=1.0, help="density of stalactites, boulders etc. (0 = none)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--clearance", type=float, default=0.85, help="m of free water kept around the trajectory")
    ap.add_argument("--cam-hz", type=float, default=20.0)
    ap.add_argument("--cam-w", type=int, default=640)
    ap.add_argument("--cam-h", type=int, default=480)
    ap.add_argument("--fls-hz", type=float, default=10.0)
    ap.add_argument("--gt-hz", type=float, default=50.0)
    ap.add_argument("--light", type=float, default=16.0, help="energy of each of the two lamps")
    ap.add_argument("--water", type=float, default=0.3, help="water_condition (turbidity) 0..1")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "data").mkdir(parents=True, exist_ok=True)
    for old in ("boulders.bin",):                       # from the first version of the scene
        if (out / "data" / old).exists():
            (out / "data" / old).unlink()

    kp, world, tinfo = trajectory(a.speed)
    np.savetxt(out / "keypoints_cave.txt", kp, delimiter=",", fmt="%.4f")
    dense = world[:, 1:4][::1]
    V, F, N, n_comp = CG.mesh_cave(CG.Field(a.seed, a.tunnel_variation, corridor=dense, clearance=a.clearance))
    parts = CG.split_material(V, F)
    for name, (used, Fp) in parts.items():
        write_bin(out / "data" / f"{name}.bin", V[used], N[used], np.zeros((len(used), 2)), Fp)
    traj = world[:, 1:4]
    if a.objects > 0:
        Vo, Fo, No, info = CG.place_objects(V, N, traj, seed=a.seed + 4, density=a.objects)
    else:
        Vo, Fo, No, info = np.zeros((0, 3)), np.zeros((0, 3), int), np.zeros((0, 3)), []
    write_bin(out / "data" / "objects.bin", Vo, No, np.zeros((len(Vo), 2)), Fo)
    texture(out / "data" / "rock.png", 2048, 10, "rock")
    texture(out / "data" / "mud.png", 1024, 11, "mud")

    from scipy.spatial import cKDTree
    tree = cKDTree(np.vstack([V, Vo]) if len(Vo) else V)
    dmin, _ = tree.query(traj)
    counts = {}
    for kind, _, _ in info:
        counts[kind] = counts.get(kind, 0) + 1
    meta = dict(world="x, y horizontal, z down; Godot X = x, Y = -z, Z = y", depth_axis=CG.Z0,
                main_tunnel=CG.MAIN, junction_x=CG.JX, branch=CG.BRANCH,
                chambers={k: dict(centre=list(v["c"]), radii=list(v["r"])) for k, v in CG.CHAMBERS.items()},
                clean_stretch_x=list(CG.CLEAN), tunnel_variation=a.tunnel_variation, voxel_m=CG.H,
                objects=counts, trajectory=tinfo, clearance_min_m=float(dmin.min()),
                clearance_p5_m=float(np.percentile(dmin, 5)), n_vertices_cave=int(len(V)),
                n_vertices_objects=int(len(Vo)), surface_components=int(n_comp))
    preview(V, F, Vo, info, world, dmin, out / "cave_preview.png")
    meta["godot_frames"] = write_scene(out, kp, tinfo, a)
    (out / "cave_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({k: meta[k] for k in ("trajectory", "objects", "clearance_min_m", "clearance_p5_m",
                                           "n_vertices_cave", "n_vertices_objects", "godot_frames")}, indent=1))


def preview(V, F, Vo, info, world, dmin, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(14, 12))
    ax0 = fig.add_axes([0.05, 0.42, 0.9, 0.55])
    ax1 = fig.add_axes([0.05, 0.22, 0.9, 0.15])
    ax2 = fig.add_axes([0.05, 0.04, 0.9, 0.13])
    sel = V[::6]
    ax0.scatter(sel[:, 0], sel[:, 1], s=0.15, c=sel[:, 2], cmap="viridis", alpha=0.35)
    cols = dict(stalactite="tab:cyan", stalagmite="tab:orange", boulder="0.25", rubble="0.55", ledge="tab:brown")
    for kind, col in cols.items():
        c = np.array([p for k, p, _ in info if k == kind])
        if len(c):
            ax0.scatter(c[:, 0], c[:, 1], s=6, c=col, label=f"{kind} ({len(c)})")
    ax0.plot(world[:, 1], world[:, 2], "r-", lw=1.2, label="trajectory")
    ax0.plot(world[0, 1], world[0, 2], "go", ms=8, label="start")
    ax0.plot(world[-1, 1], world[-1, 2], "kx", ms=10, label="end")
    ax0.axvspan(*CG.CLEAN, ymin=0.02, ymax=0.25, color="tab:green", alpha=0.08)
    ax0.text(np.mean(CG.CLEAN), -3.6, "clean, self-similar stretch (no objects)", ha="center", fontsize=8, color="tab:green")
    ax0.set_aspect("equal"); ax0.set_title("top view (walls coloured by depth)"); ax0.legend(fontsize=7, loc="upper right")
    ax0.set_xlabel("x [m]"); ax0.set_ylabel("y [m]")
    mid = np.abs(V[:, 1]) < 0.12
    ax1.scatter(V[mid, 0], V[mid, 2], s=0.3, c="0.4")
    ax1.plot(world[:, 1], world[:, 3], "r-", lw=0.8)
    ax1.invert_yaxis(); ax1.set_aspect("equal"); ax1.set_title("side view along the main tunnel (y = 0), depth down")
    ax2.plot(world[:, 0], dmin, "k-", lw=1)
    ax2.set_xlabel("time [s]"); ax2.set_ylabel("m"); ax2.set_title("distance from the vehicle centre to the nearest wall or object")
    fig.savefig(path, dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    main()
