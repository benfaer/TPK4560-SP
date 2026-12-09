#!/usr/bin/env python3
"""
The larger cave (network_geometry.py) as a Godot scene: two levels 6 m apart, a loop of
interconnected passages, an inclined passage down and a vertical shaft up. Same sensors, lamps,
materials and mesh format as the Cave Tunnel scene (make_cave.py, whose functions are reused).

Route: A -> J -> side branch -> C -> corridor -> D -> inclined passage down to 14 m -> E -> lower
tunnel -> F -> straight up the shaft to 8 m -> east tunnel -> B -> main tunnel (clean stretch) ->
J -> A, with a full turn on the spot in A at the start and at the end (--spin; for the camera's
loop closure). One big loop, closed where it started; the vehicle keeps level (roll/pitch +-2 deg) and turns
only while it moves horizontally (in the shaft it heaves straight up).

Writes (default --out = <TPK4560-SP>/SimEnvGoDot/Tests/Cave Network):
    data/rock.bin, data/tunnel.bin, data/objects.bin, data/rock.png, data/mud.png
    data/map_slice.npy        wall and object points at the vehicle's depth (world x, y, kind), for
                              cave_live.py and the map error in sonar_cave.py
    keypoints_cave.txt        trajectory (PoseSplineFollower)
    cave_network.tscn         the scene (root node Cave_Network: Godot writes to SimulationOutput/Cave_Network)
    cave_meta.json            geometry, regions, clean stretch, trajectory
    cave_preview.png          top view, depth profile, clearance

    python3 sim/cave/make_network.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import cave_geometry as CG
import godot_spline as G
import make_cave as MC
import network_geometry as NG

HERE = Path(__file__).resolve().parent


def waypoints():
    Z1, Z2, SX = NG.Z1, NG.Z2, NG.SX
    wp = [(-1.6, 0.8, 7.9), (-0.6, 1.0, 7.8), (0.9, 0.6, 7.9), (2.5, 0.1, 8.0), (4.0, -0.2, 8.0),
          (5.5, -0.35, 8.05), (7.0, -0.45, 8.0), (8.5, -0.45, 7.95)]
    wp += [(9.7, -0.2, 7.9), (10.6, 0.5, 7.85), (11.1, 1.6, 7.8)]                  # into the side branch
    for y in np.arange(3.0, 14.6, 1.4):                                         # branch, north
        zc = Z1 - 0.3 * CG.smoothstep(0, 16.0, y)
        wp.append((11.3 + 0.15 * np.sin(2 * np.pi * y / 9), y, zc + 0.1 * np.sin(2 * np.pi * y / 6)))
    wp += [(11.3, 16.2, 7.7), (11.6, 17.6, 7.65), (12.6, 18.7, 7.65)]           # chamber C, turn east
    cor = np.array(NG.PASSAGES["corridor"]["pts"])
    for s in np.linspace(0.08, 0.97, 11):                                       # corridor east
        p = _along(cor, s)
        wp.append((p[0], p[1] - 0.15, p[2] - 0.05))
    inc = np.array(NG.PASSAGES["incline"]["pts"])
    wp += [(31.4, 19.2, 7.95), (32.4, 19.7, 8.1)]                               # chamber D, into the incline
    for s in np.linspace(0.12, 0.84, 8):                                        # inclined passage down
        p = _along(inc, s)
        wp.append((p[0], p[1], p[2] - 0.1))
    wp += [(43.2, 25.55, 13.88), (44.3, 25.3, 13.92), (44.75, 24.1, 13.95)]     # chamber E, turn south
    low = np.array(NG.PASSAGES["lower"]["pts"])
    for s in np.linspace(0.1, 0.84, 9):                                         # lower tunnel south
        p = _along(low, s)
        wp.append((p[0], p[1], p[2] - 0.05))
    wp += [(44.05, 2.6, 13.9), (44.02, 1.4, 13.85), (44.0, 0.6, 13.72),         # into chamber F, round the corner
           (44.0, 0.2, 13.4)]                                                   # under the shaft
    for z in np.arange(12.8, 8.9, -0.8):                                        # straight up the shaft
        wp.append((44.0, 0.0, z))
    wp += [(44.0, 0.05, 8.5), (43.85, 0.08, 8.15), (43.3, 0.1, 8.0), (42.3, 0.1, 8.0)]   # top of the shaft, round the corner west
    for x in np.arange(40.8, 36.5, -1.5):                                       # east tunnel, west
        wp.append((x, 0.15 * np.sin(2 * np.pi * x / 7), 8.0))
    wp += [(35.4, 0.2, 7.95), (34.0, 0.15, 7.95), (32.6, -0.05, 8.0)]           # through chamber B
    for x in np.arange(31.0, 3.0, -1.5):                                        # main tunnel (clean stretch) west
        wp.append((x, -0.25 + 0.18 * np.sin(2 * np.pi * x / 11 + 1.0), 7.95 + 0.06 * np.sin(2 * np.pi * x / 7)))
    wp += [(2.0, -0.3, 8.0), (0.4, -0.55, 7.9), (-0.9, -0.2, 7.85), (-1.4, 0.5, 7.85)]
    return np.array(wp)


def _along(pts, s):
    """Point at fraction s of the arc length of a polyline."""
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.r_[0, np.cumsum(seg)]
    d = s * cum[-1]
    i = int(np.clip(np.searchsorted(cum, d) - 1, 0, len(seg) - 1))
    w = (d - cum[i]) / seg[i]
    return pts[i] + w * (pts[i + 1] - pts[i])


def add_spins(t, pos, roll, pitch, yaw, t_go, t_stop, T, dt):
    """A full turn on the spot (look-around) in chamber A before leaving and after coming back: the
    forward camera then has seen the start from every direction, so it can recognise it when the
    vehicle comes home from the other side (it drives back into A facing west, it left facing east).
    Smooth yaw profile s(u) = u - sin(2 pi u) / 2 pi: peak rate 2 * 360 / T deg/s (20 deg/s at T = 36 s)."""
    n = int(round(T / dt))
    u = np.arange(1, n + 1) / n
    s = 2 * np.pi * (u - np.sin(2 * np.pi * u) / (2 * np.pi))
    i0 = int(np.searchsorted(t, t_go - 1e-9))         # first sample of the move
    i1 = int(np.searchsorted(t, t_stop + 1e-9))       # first sample after the move
    parts = []
    for a, b, spin_at in ((0, i0, i0), (i0, i1, i1), (i1, len(t), None)):
        parts.append([pos[a:b], roll[a:b], pitch[a:b], yaw[a:b]])
        if spin_at is not None:
            k = min(spin_at, len(t) - 1)
            parts.append([np.repeat(pos[k - 1:k], n, 0), np.zeros(n), np.zeros(n), yaw[k - 1] + s])
    # each segment continues the heading of the previous one (+ the full turns, so no jump)
    out = [np.vstack([p[0] for p in parts])]
    off, ys = 0.0, []
    for j, p in enumerate(parts):
        ys.append(p[3] + off)
        if j % 2 == 1:
            off += 2 * np.pi
    out += [np.concatenate([p[1] for p in parts]), np.concatenate([p[2] for p in parts]), np.concatenate(ys)]
    tt = np.arange(len(out[0])) * dt
    return tt, out[0], out[1], out[2], out[3]


def trajectory(speed, dwell=4.0, dt=0.2, seed=2, spin_T=36.0):
    """As make_cave.trajectory, but the heading is held while the vehicle moves (almost) vertically,
    and (spin_T > 0) with a look-around turn in chamber A at the start and at the end (add_spins)."""
    from scipy.interpolate import CubicSpline
    wp = waypoints()
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(wp, axis=0), axis=1))]
    cs = CubicSpline(seg, wp, bc_type="natural")
    u = np.linspace(0, seg[-1], 40001)
    d = cs(u, 1)
    arc = np.r_[0, np.cumsum(0.5 * (np.linalg.norm(d[1:], axis=1) + np.linalg.norm(d[:-1], axis=1)) * np.diff(u))]
    L = arc[-1]
    ramp = 2.0
    T_move = L / speed + ramp
    t = np.arange(0, T_move + 2 * dwell + 1e-9, dt)
    tm = np.clip(t - dwell, 0, T_move)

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
    hfrac = np.linalg.norm(vel[:, :2], axis=1) / np.maximum(np.linalg.norm(vel, axis=1), 1e-9)
    ok = (hfrac > 0.35) & (t > dwell) & (t < dwell + T_move)
    yaw_raw = np.arctan2(vel[:, 1], vel[:, 0])
    idx = np.nonzero(ok)[0]
    yaw = np.interp(np.arange(len(t)), idx, np.unwrap(yaw_raw[idx]))        # held where it moves vertically
    # rate limit (a BlueROV2 turns ~20 deg/s; it is holonomic, so the heading may lag the course),
    # forward and backward and averaged so the turn is centred, then smoothed
    rmax = np.radians(20.0) * dt
    f, bk = yaw.copy(), yaw.copy()
    for i in range(1, len(yaw)):
        f[i] = f[i - 1] + np.clip(yaw[i] - f[i - 1], -rmax, rmax)
    for i in range(len(yaw) - 2, -1, -1):
        bk[i] = bk[i + 1] + np.clip(yaw[i] - bk[i + 1], -rmax, rmax)
    yaw = 0.5 * (f + bk)
    k = int(1.0 / dt)
    yaw = np.convolve(np.pad(yaw, k, mode="edge"), np.ones(2 * k + 1) / (2 * k + 1), mode="same")[k:-k]
    rng = np.random.default_rng(seed)
    ph = rng.uniform(0, 2 * np.pi, 4)
    moving = np.clip(np.minimum(tm, T_move - tm) / ramp, 0, 1)
    roll = np.radians(2.0) * np.sin(2 * np.pi * t / 6.5 + ph[0]) * moving
    pitch = np.radians(1.5) * np.sin(2 * np.pi * t / 9.0 + ph[1]) * moving
    if spin_T > 0:
        t, pos, roll, pitch, yaw = add_spins(t, pos, roll, pitch, yaw, dwell, dwell + T_move, spin_T, dt)
    rows, world = [], []
    for ti, p, r_, p_, y_ in zip(t, pos, roll, pitch, yaw):
        R = G.rz(y_) @ G.ry(p_) @ G.rx(r_)
        e = G.euler_yxz(G.R_wb_to_godot_basis(R))
        rows.append([ti, *(G.M_WG @ p), *e])
        world.append([ti, *p, r_, p_, y_])
    return np.array(rows), np.array(world), dict(length_m=float(L), duration_s=float(t[-1]), dwell_s=dwell, spin_s=spin_T,
                                                  speed=speed, depth_range_m=[float(pos[:, 2].min()), float(pos[:, 2].max())])


def outage_windows(world, dwell=4.0):
    """DVL outages (s from the start of the log, as rovio_cave.OUTAGES): 20 s in the middle of the clean
    stretch, of the rock corridor and of the climb up the shaft; and two 5 s ones in the clean stretch
    for run_cave.py."""
    t, x, y, z = world[:, 0], world[:, 1], world[:, 2], world[:, 3]
    reg = np.array([NG.region(p) for p in world[:, 1:4]])

    def mid(name, half):
        m = np.nonzero(reg == name)[0]
        c = 0.5 * (t[m[0]] + t[m[-1]])
        return [round(float(c - half), 1), round(float(c + half), 1)], (float(t[m[0]]), float(t[m[-1]]))
    clean, (c0, c1) = mid("CLEAN STRETCH (self-similar)", 10.0)
    clutter, _ = mid("corridor (rock)", 10.0)
    sh, (s0, s1) = mid("shaft (vertical, 14 -> 8 m)", 10.0)
    sh = [round(max(sh[0], s0), 1), round(min(sh[1], s1 + 2.0), 1)]
    q = (c1 - c0) / 4
    short = [[round(c0 + q, 1), round(c0 + q + 5, 1)], [round(c0 + 2.5 * q, 1), round(c0 + 2.5 * q + 5, 1)]]
    return dict(none=[], clean=[clean], clutter=[clutter], shaft=[sh]), short


def add_stereo(txt, baseline):
    """A second camera `baseline` m to the right of the first (same intrinsics, parallel axes: a
    rectified stereo pair, as a ZED2's 0.12 m), logged to camera_right/camera_right_*.png."""
    import re
    m = re.search(r'\[node name="CameraSensor" type="Node3D" parent="PoseSplineFollower"\]\n(.*?)\n\n', txt, re.S)
    if m is None:
        raise RuntimeError("no CameraSensor node in the scene")
    block = m.group(0)
    tm = re.search(r"transform = Transform3D\(([^)]*)\)", block)
    v = [float(x) for x in tm.group(1).split(",")]
    v[11] += baseline                                  # origin z (Godot local +Z = the vehicle's right)
    right = block.replace('[node name="CameraSensor"', '[node name="CameraSensorRight"', 1)
    right = right.replace(tm.group(0), "transform = Transform3D(" + ", ".join(f"{x:g}" for x in v) + ")")
    right = right.replace('output_frame = SubResource("f_cam")', 'output_frame = SubResource("f_cam_r")')
    txt = txt.replace(block, block + right, 1)
    txt = txt.replace('[sub_resource type="Resource" id="f_cam"]\nscript = ExtResource("frame")\n',
                      '[sub_resource type="Resource" id="f_cam"]\nscript = ExtResource("frame")\n\n'
                      '[sub_resource type="Resource" id="f_cam_r"]\nscript = ExtResource("frame")\n', 1)
    lm = re.search(r'\[node name="CameraImageLogger" type="Node" parent="Loggers"[^\n]*\n(.*?)\n\n', txt, re.S)
    lb = lm.group(0)
    lr = (lb.replace('[node name="CameraImageLogger"', '[node name="CameraImageLoggerRight"', 1)
            .replace("PoseSplineFollower/CameraSensor\"", "PoseSplineFollower/CameraSensorRight\"")
            .replace('filename = "camera_sensor"', 'filename = "camera_right"')
            .replace('subdirectory = "camera"', 'subdirectory = "camera_right"'))
    return txt.replace(lb, lb + lr, 1)


def map_slice(V, kind, traj, band=0.4):
    """Mesh points within `band` of the vehicle's depth at the nearest trajectory point (top-view map)."""
    from scipy.spatial import cKDTree
    tr = cKDTree(traj[:, :2])
    d, i = tr.query(V[:, :2])
    m = (np.abs(V[:, 2] - traj[i, 2]) < band) & (d < 6.0)
    return np.column_stack([V[m, :2], np.full(m.sum(), kind)]).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(HERE.parents[1] / "SimEnvGoDot" / "Tests" / "Cave Network"))
    ap.add_argument("--speed", type=float, default=0.35)
    ap.add_argument("--spin", type=float, default=36.0,
                    help="s for the full look-around turn in chamber A at the start and at the end (0: none, the first run)")
    ap.add_argument("--objects", type=float, default=2.2, help="density of stalactites, boulders etc. (the cave is ~2x larger)")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--clearance", type=float, default=0.85)
    ap.add_argument("--cam-hz", type=float, default=20.0)
    ap.add_argument("--stereo", type=float, default=0.12, help="m, baseline of a second camera to the right (0: mono)")
    ap.add_argument("--profiler", type=int, default=1, help="1: add the 831L-like profiling sonar and log the cameras as JPEG (scene_patch.py)")
    ap.add_argument("--cam-w", type=int, default=640)
    ap.add_argument("--cam-h", type=int, default=480)
    ap.add_argument("--fls-hz", type=float, default=10.0)
    ap.add_argument("--gt-hz", type=float, default=50.0)
    ap.add_argument("--light", type=float, default=16.0)
    ap.add_argument("--water", type=float, default=0.3)
    a = ap.parse_args()
    out = Path(a.out)
    (out / "data").mkdir(parents=True, exist_ok=True)

    kp, world, tinfo = trajectory(a.speed, spin_T=a.spin)
    np.savetxt(out / "keypoints_cave.txt", kp, delimiter=",", fmt="%.4f")
    traj = world[:, 1:4]
    V, F, N, n_comp = NG.mesh_cave(NG.Field(a.seed, corridor=traj, clearance=a.clearance))
    parts = NG.split_material(V, F)
    for name, (used, Fp) in parts.items():
        MC.write_bin(out / "data" / f"{name}.bin", V[used], N[used], np.zeros((len(used), 2)), Fp)
    CG.rock_weight, old_rw = NG.rock_weight, CG.rock_weight        # objects: this cave's clean stretch
    try:
        Vo, Fo, No, info = CG.place_objects(V, N, traj, seed=a.seed + 4, density=a.objects)
    finally:
        CG.rock_weight = old_rw
    MC.write_bin(out / "data" / "objects.bin", Vo, No, np.zeros((len(Vo), 2)), Fo)
    MC.texture(out / "data" / "rock.png", 2048, 10, "rock")
    MC.texture(out / "data" / "mud.png", 1024, 11, "mud")
    np.save(out / "data" / "map_slice.npy", np.vstack([map_slice(V, 0, traj), map_slice(Vo, 1, traj)]))

    from scipy.spatial import cKDTree
    dmin, _ = cKDTree(np.vstack([V, Vo])).query(traj)
    counts = {}
    for kind, _, _ in info:
        counts[kind] = counts.get(kind, 0) + 1
    # the scene: make_cave's, moved to this folder and renamed (root node -> SimulationOutput/Cave_Network)
    frames = MC.write_scene(out, kp, tinfo, a)
    txt = (out / "cave_tunnel.tscn").read_text()
    (out / "cave_tunnel.tscn").unlink()
    txt = txt.replace("res://Tests/Cave Tunnel", "res://Tests/Cave Network")
    txt = txt.replace('[node name="Cave_Tunnel"', '[node name="Cave_Network"')
    txt = txt.replace("cave_tunnel.tscn", "cave_network.tscn").replace("## Cave Tunnel:", "## Cave Network:")
    txt = txt.replace("written by sim/cave/make_cave.py", "written by sim/cave/make_network.py")
    if a.stereo > 0:
        txt = add_stereo(txt, a.stereo)
    if a.profiler:                                     # SVIn2 comparison (scene_patch.py): profiling sonar, JPEG camera images
        import scene_patch as SP
        txt = SP.set_no_sunlight(SP.set_camera_ext(SP.add_profiling_sonar(txt)))
    (out / "cave_network.tscn").write_text(txt)
    meta = dict(scene="Cave Network", world="x, y horizontal, z down; Godot X = x, Y = -z, Z = y",
                levels_depth_m=[NG.Z1, NG.Z2],
                chambers={k: dict(centre=list(v["c"]), radii=list(v["r"])) for k, v in NG.CHAMBERS.items()},
                passages={k: dict(axis=[list(map(float, p)) for p in v["pts"]], half_width=v["a"], half_height=v["b"])
                          for k, v in NG.PASSAGES.items()},
                shaft=NG.SHAFT, regions=[list(r) for r in NG.REGIONS],
                clean=[[NG.CLEAN[0], NG.CLEAN[1], -2.0, 2.0, NG.Z1 - 3, NG.Z1 + 3]],
                voxel_m=NG.H, objects=counts, stereo_baseline_m=a.stereo, outages=outage_windows(world)[0], dvl_out_short=outage_windows(world)[1], trajectory=tinfo, clearance_min_m=float(dmin.min()),
                clearance_p5_m=float(np.percentile(dmin, 5)), n_vertices_cave=int(len(V)),
                n_vertices_objects=int(len(Vo)), surface_components=int(n_comp), godot_frames=frames)
    (out / "cave_meta.json").write_text(json.dumps(meta, indent=2))
    preview(V, Vo, info, world, dmin, out / "cave_preview.png")
    print(json.dumps({k: meta[k] for k in ("trajectory", "objects", "clearance_min_m", "clearance_p5_m",
                                           "n_vertices_cave", "n_vertices_objects", "godot_frames")}, indent=1))


def preview(V, Vo, info, world, dmin, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(14, 13))
    ax0 = fig.add_axes([0.06, 0.40, 0.88, 0.57])
    ax1 = fig.add_axes([0.06, 0.21, 0.88, 0.14])
    ax2 = fig.add_axes([0.06, 0.04, 0.88, 0.12])
    sel = V[::7]
    sc = ax0.scatter(sel[:, 0], sel[:, 1], s=0.12, c=sel[:, 2], cmap="viridis_r", alpha=0.35)
    fig.colorbar(sc, ax=ax0, fraction=0.02, pad=0.01, label="depth of the wall [m]")
    cols = dict(stalactite="tab:cyan", stalagmite="tab:orange", boulder="0.25", rubble="0.55", ledge="tab:brown")
    for kind, col in cols.items():
        c = np.array([p for k, p, _ in info if k == kind])
        if len(c):
            ax0.scatter(c[:, 0], c[:, 1], s=4, c=col, label=f"{kind} ({len(c)})")
    ax0.plot(world[:, 1], world[:, 2], "r-", lw=1.2, label="trajectory")
    ax0.plot(world[0, 1], world[0, 2], "go", ms=8, label="start/end")
    for k, v in NG.CHAMBERS.items():
        ax0.text(v["c"][0], v["c"][1] + v["r"][1] + 0.6, k, ha="center", fontsize=12, weight="bold")
    ax0.axvspan(*NG.CLEAN, ymin=0.08, ymax=0.2, color="tab:green", alpha=0.08)
    ax0.set_aspect("equal"); ax0.legend(fontsize=7, loc="upper left", ncol=2)
    ax0.set_title("Cave Network, top view (walls coloured by depth)"); ax0.set_xlabel("x [m]"); ax0.set_ylabel("y [m]")
    ax1.plot(world[:, 0], world[:, 3], "r-")
    ax1.invert_yaxis(); ax1.set_ylabel("depth [m]"); ax1.set_title("vehicle depth over time (incline down, shaft up)")
    ax2.plot(world[:, 0], dmin, "k-", lw=1)
    ax2.set_xlabel("time [s]"); ax2.set_ylabel("m"); ax2.set_title("distance from the vehicle centre to the nearest wall or object")
    fig.savefig(path, dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    main()
