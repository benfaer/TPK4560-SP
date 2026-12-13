#!/usr/bin/env python3
"""
Cave Hall (hall_geometry.py) as a Godot scene, from the author's sketch (06.11.2026): Cave Tunnel's start (chamber A,
side branch to C, main tunnel with the clean, self-similar stretch), a curved lower tunnel under the clean
stretch, and a large open hall with a south wing at the east end. Same sensors, lamps, materials and mesh
format as the other cave scenes (make_cave.py / make_network.py, whose functions are reused), with the
stereo camera, the profiling sonar for SVIn2, JPEG images and no sunlight (lamps only) as Cave_Network_turbid.

Route: A -> side branch -> C (turn) -> main tunnel east (clean stretch) -> vestibule -> loop round the hall ->
south wing -> vestibule -> curved lower tunnel west -> main tunnel -> A. No turns on the spot.

Turbid zones (Petzold turbid harbour water + lamp backscatter, turbidity_zones.gd), 20 s each with 2 s ramps,
in the middle of the first pass of each region:
    clutter  side branch, outbound (narrow rock passage: the FLS sees plenty)
    clean    clean stretch, eastbound (camera blind AND FLS degenerate along the passage: the worst case)
    curve    curved lower tunnel, westbound (a turning rock passage)
The hall itself is clear water: there the camera and the FLS are tested on far walls and open space.

Writes (default --out = <TPK4560-SP>/SimEnvGoDot/Tests/Cave Hall):
    data/rock.bin, data/tunnel.bin, data/objects.bin, data/rock.png, data/mud.png, data/map_slice.npy
    keypoints_cave.txt, cave_hall.tscn (root Cave_Hall), cave_hall_turbid.tscn (root Cave_Hall_turbid),
    turbidity_zones.gd, cave_meta.json, cave_preview.png

    python3 sim/cave/make_hall.py
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

import numpy as np

import cave_geometry as CG
import hall_geometry as HG
import make_cave as MC
import make_network as MN

HERE = Path(__file__).resolve().parent
Z1 = HG.Z1


def waypoints():
    JX = HG.JX
    # Cave Tunnel's start: A -> branch -> C (turn) -> back down the branch -> main tunnel (make_cave.waypoints)
    wp = [(-1.6, 0.8, 7.9), (-0.6, 1.0, 7.8), (0.9, 0.6, 7.9), (2.5, 0.1, 8.0), (4.0, -0.2, 8.0),
          (5.5, -0.35, 8.05), (7.0, -0.45, 8.0), (8.5, -0.45, 7.95)]
    wp += [(9.7, -0.2, 7.9), (10.6, 0.5, 7.85), (11.1, 1.6, 7.8)]
    for y in np.arange(3.0, 14.6, 1.4):
        zc = Z1 - 0.3 * CG.smoothstep(0, 16.0, y)
        wp.append((JX + 0.3 + 0.15 * np.sin(2 * np.pi * y / 9), y, zc + 0.1 * np.sin(2 * np.pi * y / 6)))
    c = HG.CHAMBERS["C"]["c"]
    wp += [(JX + 0.7, 16.2, c[2]), (JX + 1.1, 17.8, c[2] - 0.1), (JX + 0.5, 19.3, c[2] - 0.1),
           (JX - 0.6, 19.4, c[2]), (JX - 1.2, 18.2, c[2] + 0.05), (JX - 0.8, 16.4, c[2] + 0.05)]
    for y in np.arange(14.6, 2.9, -1.4):
        zc = Z1 - 0.3 * CG.smoothstep(0, 16.0, y)
        wp.append((JX - 0.3 + 0.12 * np.sin(2 * np.pi * y / 7), y, zc + 0.08 * np.sin(2 * np.pi * y / 5)))
    wp += [(JX - 0.2, 1.7, 7.95), (JX + 0.4, 0.6, 8.0), (JX + 1.5, 0.25, 8.0)]
    # main tunnel east, north lane, through the clean stretch
    for x in np.arange(13.5, 35.6, 1.5):
        wp.append((x, 0.35 + 0.2 * np.sin(2 * np.pi * x / 13), 7.95 + 0.06 * np.sin(2 * np.pi * x / 9)))
    # vestibule -> hall: north along the west wall, east along the north wall, a turn in the middle,
    # then south along the east side (from the sketch, 28 px per m)
    hall = [(37.0, 0.5, 7.95), (38.0, 3.2, 7.9), (34.5, 7.5, 7.9), (32.3, 11.8, 7.95), (32.0, 16.1, 8.0),
            (33.75, 18.9, 8.0), (38.0, 20.7, 7.95), (42.7, 21.4, 7.9), (45.5, 20.4, 7.95), (47.0, 16.1, 8.0),
            (46.25, 13.9, 8.05), (44.5, 14.3, 8.1), (43.0, 16.4, 8.1), (39.8, 17.9, 8.05), (37.3, 16.8, 8.0),
            (36.8, 14.3, 8.0), (38.0, 11.4, 7.95), (39.8, 9.8, 7.95), (43.4, 9.8, 8.0), (45.9, 9.6, 8.0),
            (46.6, 6.4, 8.05), (47.7, 1.1, 8.1)]
    # south wing: down the east side, round its south end, up the west side, back to the vestibule
    wing = [(48.4, -4.3, 8.15), (48.0, -11.4, 8.2), (48.0, -16.8, 8.2), (46.25, -17.9, 8.15),
            (44.1, -16.8, 8.15), (42.7, -14.6, 8.1), (42.7, -9.6, 8.1), (43.75, -5.0, 8.05),
            (42.7, -2.1, 8.0), (39.8, -1.6, 8.0)]
    wp += hall + wing
    # curved lower tunnel, west (its axis, slightly inside the bend), into the main tunnel at x ~ 15.5
    cur = np.array(HG.CURVE)[::-1]
    for s in np.linspace(0.02, 0.93, 14):
        p = MN._along(cur, s)
        wp.append((p[0], p[1], p[2] - 0.05))
    wp += [(14.3, -0.45, 8.0)]
    for x in np.arange(12.8, 3.0, -1.5):                                        # main tunnel west, south lane
        wp.append((x, -0.4 + 0.15 * np.sin(2 * np.pi * x / 11 + 1.0), 7.95 + 0.06 * np.sin(2 * np.pi * x / 7)))
    wp += [(2.0, -0.3, 8.0), (0.4, -0.55, 7.9), (-0.9, -0.2, 7.85), (-1.4, 0.5, 7.85)]
    return np.array(wp)


def zone_windows(world, half=10.0):
    """20 s turbid zones in the middle of the first pass through a region (s from the start of the log)."""
    t = world[:, 0]
    reg = np.array([HG.region(p) for p in world[:, 1:4]])

    def first_pass(name):
        m = np.nonzero(reg == name)[0]
        br = np.nonzero(np.diff(m) > 1)[0]
        m = m[: br[0] + 1] if len(br) else m
        c = 0.5 * (t[m[0]] + t[m[-1]])
        return [round(float(c - half), 1), round(float(c + half), 1)], (float(t[m[0]]), float(t[m[-1]]))
    clutter, br = first_pass("side branch")
    clean, cl = first_pass("CLEAN STRETCH (self-similar)")
    curve, cv = first_pass("curved lower tunnel (rock)")
    passes = dict(side_branch=br, clean=cl, curve=cv)
    return dict(none=[], clutter=[clutter], clean=[clean], curve=[curve]), passes


def turbid_scene(txt, windows, ramp=2.0, name="Cave_Hall_turbid"):
    """As make_turbid.py: rename the root and add the TurbidityZones node."""
    t = txt.replace('[node name="Cave_Hall" type="Node3D"]', f'[node name="{name}" type="Node3D"]')
    assert t != txt
    ext = '[ext_resource type="Script" path="res://Tests/Cave Hall/turbidity_zones.gd" id="turb"]\n'
    i = t.index("\n[sub_resource")
    t = t[:i + 1] + ext + t[i + 1:]
    zones = ", ".join(f"{w[0]}, {w[1]}" for w in windows)
    node = f'''[node name="TurbidityZones" type="Node" parent="." node_paths=PackedStringArray("environment", "lamps")]
script = ExtResource("turb")
environment = NodePath("../Environment")
lamps = [NodePath("../PoseSplineFollower/LampLeft"), NodePath("../PoseSplineFollower/LampRight")]
zones = PackedVector2Array({zones})
ramp_s = {ramp}
lamp_scattering = true

'''
    j = t.index('[node name="Cave" type="Node3D" parent="."]')
    t = t[:j] + node + t[j:]
    t = re.sub(r"## Cave Hall: written by .*\n", "## Cave Hall with turbid zones: written by sim/cave/make_hall.py. Run:\n", t, count=1)
    return t.replace("res://Tests/Cave Hall/cave_hall.tscn", "res://Tests/Cave Hall/cave_hall_turbid.tscn")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(HERE.parents[1] / "SimEnvGoDot" / "Tests" / "Cave Hall"))
    ap.add_argument("--speed", type=float, default=0.35)
    ap.add_argument("--objects", type=float, default=2.2)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--clearance", type=float, default=0.85)
    ap.add_argument("--cam-hz", type=float, default=20.0)
    ap.add_argument("--stereo", type=float, default=0.12)
    ap.add_argument("--cam-w", type=int, default=640)
    ap.add_argument("--cam-h", type=int, default=480)
    ap.add_argument("--fls-hz", type=float, default=10.0)
    ap.add_argument("--gt-hz", type=float, default=50.0)
    ap.add_argument("--light", type=float, default=16.0)
    ap.add_argument("--water", type=float, default=0.3)
    ap.add_argument("--profiler", type=int, default=1)
    ap.add_argument("--quick", action="store_true", help="route, zones and preview only (no mesh)")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "data").mkdir(parents=True, exist_ok=True)

    MN.waypoints = waypoints                       # make_network.trajectory with this route, no spins
    kp, world, tinfo = MN.trajectory(a.speed, spin_T=0.0)
    traj = world[:, 1:4]
    zones, passes = zone_windows(world)
    print("route", json.dumps(tinfo), "\nzones", zones, "\npasses", passes)
    if a.quick:
        preview(None, None, [], world, None, zones, out / "cave_preview_quick.png")
        return
    np.savetxt(out / "keypoints_cave.txt", kp, delimiter=",", fmt="%.4f")
    V, F, N, n_comp = HG.mesh_cave(HG.Field(a.seed, corridor=traj, clearance=a.clearance))
    parts = HG.split_material(V, F)
    for name, (used, Fp) in parts.items():
        MC.write_bin(out / "data" / f"{name}.bin", V[used], N[used], np.zeros((len(used), 2)), Fp)
    CG.rock_weight, old_rw = HG.rock_weight, CG.rock_weight
    try:
        Vo, Fo, No, info = CG.place_objects(V, N, traj, seed=a.seed + 4, density=a.objects)
    finally:
        CG.rock_weight = old_rw
    MC.write_bin(out / "data" / "objects.bin", Vo, No, np.zeros((len(Vo), 2)), Fo)
    MC.texture(out / "data" / "rock.png", 2048, 10, "rock")
    MC.texture(out / "data" / "mud.png", 1024, 11, "mud")
    np.save(out / "data" / "map_slice.npy", np.vstack([MN.map_slice(V, 0, traj), MN.map_slice(Vo, 1, traj)]))

    from scipy.spatial import cKDTree
    dmin, _ = cKDTree(np.vstack([V, Vo])).query(traj)
    counts = {}
    for kind, _, _ in info:
        counts[kind] = counts.get(kind, 0) + 1
    frames = MC.write_scene(out, kp, tinfo, a)
    txt = (out / "cave_tunnel.tscn").read_text()
    (out / "cave_tunnel.tscn").unlink()
    txt = txt.replace("res://Tests/Cave Tunnel", "res://Tests/Cave Hall")
    txt = txt.replace('[node name="Cave_Tunnel"', '[node name="Cave_Hall"')
    txt = txt.replace("cave_tunnel.tscn", "cave_hall.tscn").replace("## Cave Tunnel:", "## Cave Hall:")
    txt = txt.replace("written by sim/cave/make_cave.py", "written by sim/cave/make_hall.py")
    if a.stereo > 0:
        txt = MN.add_stereo(txt, a.stereo)
    if a.profiler:
        import scene_patch as SP
        txt = SP.set_no_sunlight(SP.set_camera_ext(SP.add_profiling_sonar(txt)))
    for k in ("CameraSensorRight", "CameraImageLoggerRight", "MSISProfiling", "sunlight = false", "f_cam_r"):
        assert k in txt, k
    (out / "cave_hall.tscn").write_text(txt)
    windows = [w for k in ("clutter", "clean", "curve") for w in zones[k]]
    shutil.copy(HERE / "turbidity_zones.gd", out / "turbidity_zones.gd")
    (out / "cave_hall_turbid.tscn").write_text(turbid_scene(txt, windows))
    meta = dict(scene="Cave Hall", world="x, y horizontal, z down; Godot X = x, Y = -z, Z = y",
                level_depth_m=Z1,
                chambers={k: dict(centre=list(v["c"]), radii=list(v["r"])) for k, v in HG.CHAMBERS.items()},
                rooms={k: dict(centre=list(v["c"]), radii=list(v["r"])) for k, v in HG.ROOMS.items()},
                passages={k: dict(axis=[list(map(float, p)) for p in v["pts"]], half_width=v["a"], half_height=v["b"])
                          for k, v in HG.PASSAGES.items()},
                regions=[list(r) for r in HG.REGIONS],
                clean=[[HG.CLEAN[0], HG.CLEAN[1], -2.0, 2.0, Z1 - 3, Z1 + 3]],
                voxel_m=HG.H, objects=counts, stereo_baseline_m=a.stereo,
                outages=zones, turbid_zones=dict(windows=windows, ramp_s=2.0, keys=["clutter", "clean", "curve"]),
                region_passes=passes, dvl_out_short=[], trajectory=tinfo,
                clearance_min_m=float(dmin.min()), clearance_p5_m=float(np.percentile(dmin, 5)),
                n_vertices_cave=int(len(V)), n_vertices_objects=int(len(Vo)), surface_components=int(n_comp),
                godot_frames=frames)
    (out / "cave_meta.json").write_text(json.dumps(meta, indent=2))
    preview(V, Vo, info, world, dmin, zones, out / "cave_preview.png")
    print(json.dumps({k: meta[k] for k in ("trajectory", "objects", "clearance_min_m", "clearance_p5_m",
                                           "n_vertices_cave", "n_vertices_objects", "godot_frames")}, indent=1))


def preview(V, Vo, info, world, dmin, zones, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(13, 14))
    ax0 = fig.add_axes([0.07, 0.30, 0.86, 0.67])
    ax2 = fig.add_axes([0.07, 0.05, 0.86, 0.18])
    if V is not None:
        sel = V[::9]
        ax0.scatter(sel[:, 0], sel[:, 1], s=0.1, c=sel[:, 2], cmap="viridis_r", alpha=0.3)
        cols = dict(stalactite="tab:cyan", stalagmite="tab:orange", boulder="0.25", rubble="0.55", ledge="tab:brown")
        for kind, col in cols.items():
            c = np.array([p for k, p, _ in info if k == kind])
            if len(c):
                ax0.scatter(c[:, 0], c[:, 1], s=3, c=col, label=f"{kind} ({len(c)})")
    t = world[:, 0]
    ax0.plot(world[:, 1], world[:, 2], "r-", lw=1.1, label="route")
    for k, col in (("clutter", "#8c6d31"), ("clean", "#8c6d31"), ("curve", "#8c6d31")):
        for z0, z1 in zones[k]:
            s = (t >= z0) & (t <= z1)
            ax0.plot(world[s, 1], world[s, 2], "-", color=col, lw=9, alpha=0.35)
            m = world[s][len(world[s]) // 2]
            ax0.annotate(f"turbid {k}\n{z0:.0f}-{z1:.0f} s", (m[1], m[2]), xytext=(8, 8), textcoords="offset points", fontsize=8)
    for i in range(0, len(t), int(60 / (t[1] - t[0]))):
        ax0.annotate(f"{t[i]:.0f}", world[i, 1:3], fontsize=7, color="0.3")
    ax0.plot(world[0, 1], world[0, 2], "go", ms=8, label="start/end")
    ax0.axvspan(*HG.CLEAN, ymin=0.0, ymax=0.0, color="tab:green")
    ax0.add_patch(plt.Rectangle((HG.CLEAN[0], -1.9), HG.CLEAN[1] - HG.CLEAN[0], 3.8, color="tab:green", alpha=0.12))
    ax0.set_aspect("equal"); ax0.legend(fontsize=7, loc="upper left", ncol=2)
    ax0.set_title("Cave Hall, top view (walls coloured by depth; numbers: time [s]; green: clean, self-similar stretch)")
    ax0.set_xlabel("x [m]"); ax0.set_ylabel("y [m]")
    if dmin is not None:
        ax2.plot(t, dmin, "k-", lw=1)
    ax2.set_xlabel("time [s]"); ax2.set_ylabel("m"); ax2.set_title("distance from the vehicle centre to the nearest wall or object")
    fig.savefig(path, dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    main()
