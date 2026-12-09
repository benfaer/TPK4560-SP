#!/usr/bin/env python3
"""Cave Hall, scenario 'murky' (09.11.2026): the same cave and route as cave_hall_turbid.tscn, but with five longer
turbid zones covering 42 % of the route (104 of 245 m) instead of three 20 s zones (10 %):

    branch  48-135 s  the whole side branch, out and back, with chamber C (30 m of narrow rock)
    smooth  182-224 s the whole smooth, self-similar stretch (15 m)
    hall    285-335 s the north side of the open hall (17 m, walls often far away)
    wing    470-520 s the south wing (17 m)
    curve   575-645 s most of the curved lower tunnel (25 m of rock)

Same water (Petzold turbid harbour) and lamp backscatter, 2 s ramps. Needs only Python (no mesh is generated):
writes <Cave Hall>/cave_hall_murky.tscn (root node Cave_Hall_murky -> SimulationOutput/Cave_Hall_murky) and adds
the zones to cave_meta.json under scenarios.Cave_Hall_murky (scenes.turbid_zones reads them for that run).

    python3 sim/cave/make_hall_scenario.py [SimEnvGoDot]

FLS noise (17.11.2026). The FLS of the scene keeps the settings of Aardal's Sim2Real scene unless asked: speckle
(multiplicative intensity noise) sigma 0.5, a 3x3 Gaussian filter, no background or range noise. Compared with real
Sonoptix ECHO images (SOLAQUA, fls_real_reference.json; fls_noise_check.py), the background is zero in both (the
real sonar clips it) and the speckle along the echoes is close (std of the local contrast 0.39 here, 0.44 real), so
no background noise is added; sigma 0.6 brings the speckle to the real level. A scenario with it:

    python3 sim/cave/make_hall_scenario.py --name Cave_Hall_murky_noise --fls-speckle 0.6
    # writes cave_hall_murky_noise.tscn (root Cave_Hall_murky_noise -> SimulationOutput/Cave_Hall_murky_noise)
    # check a short test run against the real images before the full run:  python3 sim/cave/fls_noise_check.py <run>

Several laps (01.12.2026). --laps N drives the route N times: after a lap the vehicle turns on the spot in chamber
A back to the start heading (--turn-s, 102 deg) and moves the last 0.36 m to the start pose, then the next lap
begins (with its own 4 s dwell). The turbid zones repeat in every lap. The route is written to
keypoints_cave_<N>laps.txt and the scene points to it; cave_meta.json gets laps, lap_starts, keypoints and
godot_frames under the scenario, and scenes.keypoints(run) uses that file. For loop closure: in the second lap the
camera sees every place again from the same direction.

    python3 sim/cave/make_hall_scenario.py --name Cave_Hall_murky_noise_2laps --fls-speckle 0.6 --laps 2

Textured, clear smooth stretch (05.12.2026). To test whether the camera can carry the estimate where the FLS is
degenerate, the smooth stretch can be made clear (--no-zone smooth) and given the rock texture of the rest of the
cave instead of the faint mud (--textured-smooth; run sim/cave/split_smooth_texture.py once first, it writes
data/smooth.bin and data/tunnel_rest.bin). The geometry is unchanged, so the FLS still sees the same walls.
--fls-range and --fls-bins set the FLS to the setting of the real ECHO in the lab recording (9 m, 608 samples):

    python3 sim/cave/split_smooth_texture.py
    python3 sim/cave/make_hall_scenario.py --name Cave_Hall_textured_2laps --fls-speckle 0.6 --laps 2 \
        --no-zone smooth --textured-smooth --fls-range 9 --fls-bins 608

Without options the result is the same cave_hall_murky.tscn as before.
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

ZONES = {"branch": [48.0, 135.0], "smooth": [182.0, 224.0], "hall": [285.0, 335.0],
         "wing": [470.0, 520.0], "curve": [575.0, 645.0]}
NAME = "Cave_Hall_murky"
BLUR = {"3x3": 0, "5x5": 1, "off": 2}          # fls_sensor.gd: enum Kernel {SIZE_3X3, SIZE_5X5, OFF}


def fls_settings(t, a):
    """Set FLS noise properties in the FLS node of the scene text t (only those asked for)."""
    want = {}
    if a.fls_range is not None:
        want["max_range_m"] = a.fls_range
    if a.fls_bins is not None:
        want["n_bins"] = a.fls_bins
    if a.fls_speckle is not None:
        want["mul_noise_intensity_sigma"] = a.fls_speckle
    if a.fls_background is not None:
        want["add_noise_intensity_sigma"] = a.fls_background
    if a.fls_range_noise is not None:
        want["add_noise_range_sigma"] = a.fls_range_noise
    if a.fls_blur is not None:
        want["gaussian_filter"] = BLUR[a.fls_blur]
    if not want:
        return t, {}
    i = t.index('[node name="FLS" type="Node3D"')
    j = t.index("\n[node ", i + 1)
    block = t[i:j]
    for k, v in want.items():
        line = f"{k} = {v}"
        if re.search(rf"^{k} = .*$", block, flags=re.M):
            block = re.sub(rf"^{k} = .*$", line, block, flags=re.M)
        else:                                                     # insert after max_range_m
            block = re.sub(r"^(max_range_m = .*)$", lambda m: m.group(1) + "\n" + line, block, count=1, flags=re.M)
        assert line in block, line
    return t[:i] + block + t[j:], want


def multi_lap(src, laps, turn_s, move_s=3.0, dt=0.2):
    """Rows of the keypoints file (t, X, Y, Z, ex, ey, ez; Godot) for `laps` laps of the route in src, with a turn on
    the spot and a short move back to the start pose between laps. Returns (text, lap start times, end time)."""
    K = [[float(v) for v in ln.split(",")] for ln in Path(src).read_text().split("\n") if ln.strip()]
    first, last = K[0], K[-1]
    d_yaw = math.atan2(math.sin(first[5] - last[5]), math.cos(first[5] - last[5]))
    smooth = lambda u: 0.5 - 0.5 * math.cos(math.pi * u)
    rows, starts, off = [list(r) for r in K], [0.0], 0.0
    for _ in range(laps - 1):
        t = rows[-1][0]
        n_turn, n_move = round(turn_s / dt), round(move_s / dt)
        for i in range(1, n_turn + 1):                                  # turn on the spot, end -> start heading
            t += dt
            rows.append([t, last[1], last[2], last[3], 0.0, last[5] + d_yaw * smooth(i / n_turn), 0.0])
        for i in range(1, n_move + 1):                                  # the last 0.36 m to the start pose
            t += dt
            s_ = smooth(i / n_move)
            rows.append([t] + [last[j] + (first[j] - last[j]) * s_ for j in (1, 2, 3)] + [0.0, first[5], 0.0])
        off = t + dt
        starts.append(off)
        rows += [[r[0] + off] + r[1:] for r in K]
    txt = "\n".join(",".join(f"{v:.4f}" for v in r) for r in rows) + "\n"
    return txt, starts, rows[-1][0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("godot", nargs="?", default=str(HERE.parents[1] / "SimEnvGoDot"))
    ap.add_argument("--name", default=NAME, help="root node = run folder name; the scene file is <name lower case>.tscn")
    ap.add_argument("--fls-speckle", type=float, help="FLS speckle: multiplicative intensity noise sigma (scene: 0.5)")
    ap.add_argument("--fls-background", type=float, help="FLS additive background noise sigma (scene: 0)")
    ap.add_argument("--fls-range-noise", type=float, help="FLS additive range noise sigma, m (scene: 0)")
    ap.add_argument("--fls-blur", choices=list(BLUR), help="FLS Gaussian filter (scene: 3x3)")
    ap.add_argument("--fls-range", type=float, help="FLS max range, m (scene: 10)")
    ap.add_argument("--fls-bins", type=int, help="FLS samples along each beam (scene: 1024)")
    ap.add_argument("--no-zone", action="append", default=[], choices=list(ZONES),
                    help="leave this turbid zone out (in every lap); can be given more than once")
    ap.add_argument("--textured-smooth", action="store_true",
                    help="rock texture on the smooth stretch (needs data/smooth.bin from split_smooth_texture.py)")
    ap.add_argument("--laps", type=int, default=1, help="drive the route this many times (turn in chamber A between)")
    ap.add_argument("--turn-s", type=float, default=14.0, help="s, the turn back to the start heading between laps")
    a = ap.parse_args()
    name = a.name
    scene = name.lower() + ".tscn"
    godot = Path(a.godot)
    d = godot / "Tests" / "Cave Hall"
    txt = (d / "cave_hall.tscn").read_text()
    # as make_hall.turbid_scene, without importing make_hall (that needs scikit-image via the geometry)
    t = txt.replace('[node name="Cave_Hall" type="Node3D"]', f'[node name="{name}" type="Node3D"]')
    assert t != txt and "TurbidityZones" not in t
    ext = '[ext_resource type="Script" path="res://Tests/Cave Hall/turbidity_zones.gd" id="turb"]\n'
    i = t.index("\n[sub_resource")
    t = t[:i + 1] + ext + t[i + 1:]
    zones_used = {k: v for k, v in ZONES.items() if k not in a.no_zone}
    zones_d, extra = dict(zones_used), {}
    if a.laps > 1:
        kp_txt, starts, t_last = multi_lap(d / "keypoints_cave.txt", a.laps, a.turn_s)
        kp_name = f"keypoints_cave_{a.laps}laps.txt"
        (d / kp_name).write_text(kp_txt)
        for n_lap, off in enumerate(starts[1:], start=2):
            zones_d.update({f"{k}_lap{n_lap}": [round(z0 + off, 3), round(z1 + off, 3)] for k, (z0, z1) in zones_used.items()})
        extra = dict(laps=a.laps, lap_starts=[round(v, 3) for v in starts], turn_s=a.turn_s, keypoints=kp_name,
                     godot_frames=int(math.ceil(round((t_last + 3.0) * 60.0, 6))))
    zones = ", ".join(f"{z0}, {z1}" for z0, z1 in zones_d.values())
    node = f'''[node name="TurbidityZones" type="Node" parent="." node_paths=PackedStringArray("environment", "lamps")]
script = ExtResource("turb")
environment = NodePath("../Environment")
lamps = [NodePath("../PoseSplineFollower/LampLeft"), NodePath("../PoseSplineFollower/LampRight")]
zones = PackedVector2Array({zones})
ramp_s = 2.0
lamp_scattering = true

'''
    j = t.index('[node name="Cave" type="Node3D" parent="."]')
    t = t[:j] + node + t[j:]
    t = t.replace("## Cave Hall: written by", "## Cave Hall, scenario murky (make_hall_scenario.py; scene by")
    t = t.replace("res://Tests/Cave Hall/cave_hall.tscn", f"res://Tests/Cave Hall/{scene}")
    if extra:
        t = t.replace('keypoints_path = "res://Tests/Cave Hall/keypoints_cave.txt"',
                      f'keypoints_path = "res://Tests/Cave Hall/{extra["keypoints"]}"')
        assert extra["keypoints"] in t
        t = re.sub(r"--quit-after \d+", f"--quit-after {extra['godot_frames']}", t)
        t = re.sub(r'" / \d+ s\\"', f'" / {round(t_last)} s\\"', t)          # the on-screen clock label
    if a.textured_smooth:
        assert (d / "data" / "smooth.bin").exists(), "run sim/cave/split_smooth_texture.py first"
        old = "['tunnel', 'mud.png', 0.9, 0.5]"
        assert old in t
        t = t.replace(old, "['tunnel_rest', 'mud.png', 0.9, 0.5], ['smooth', 'rock.png', 0.95, 0.33]")
    t, fls = fls_settings(t, a)
    (d / scene).write_text(t)
    mf = d / "cave_meta.json"
    meta = json.loads(mf.read_text())
    share = 0.42 if not a.no_zone else None          # 0.42: all five zones (104 of 245 m)
    meta.setdefault("scenarios", {})[name] = dict(zones=zones_d, ramp_s=2.0, water="Petzold turbid harbour, lamp backscatter",
                                                  turbid_share_of_route=share, **extra)
    if a.no_zone:
        meta["scenarios"][name]["zones_left_out"] = a.no_zone
    if a.textured_smooth:
        meta["scenarios"][name]["smooth_texture"] = "rock.png (data/smooth.bin), mud elsewhere in the tunnel"
    if fls:
        meta["scenarios"][name]["fls"] = fls
    mf.write_text(json.dumps(meta, indent=2))
    frames = extra.get("godot_frames", meta.get("godot_frames"))
    print(f"wrote {d / scene}" + (f" (FLS: {fls})" if fls else "") + f"; run with --quit-after {frames}")


if __name__ == "__main__":
    main()
