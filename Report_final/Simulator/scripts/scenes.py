"""
The cave scenes and where their files are, from a run folder (sim_data/<root node name>):

    sim_data/Cave_Tunnel   SimEnvGoDot/Tests/Cave Tunnel    make_cave.py      (the first cave)
    sim_data/Cave_Network  SimEnvGoDot/Tests/Cave Network   make_network.py   (two levels, loop, shaft)
    sim_data/Cave_Hall     SimEnvGoDot/Tests/Cave Hall      make_hall.py      (Cave Tunnel + curved tunnel + open hall)

Scene-specific things (regions, the clean stretch, the DVL outage windows) come from the scene's
cave_meta.json when it has them, else the Cave Tunnel values below.
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
TPK = HERE.parents[1]
SCENES = {"Cave_Tunnel": dict(godot="Cave Tunnel", tscn="cave_tunnel.tscn", name="cave"),
          "Cave_Network": dict(godot="Cave Network", tscn="cave_network.tscn", name="network"),
          "Cave_Hall": dict(godot="Cave Hall", tscn="cave_hall.tscn", name="hall")}
TUNNEL_OUTAGES = dict(none=(), clean=((175.0, 195.0),), clutter=((78.0, 98.0),))
TUNNEL_DVL_OUT = ((180.0, 185.0), (265.0, 270.0))


def key(run):
    n = Path(run).name
    if n in SCENES:
        return n
    for k in SCENES:                      # later runs of a scene: Cave_Network_svin, Cave_Network_svin_light, ...
        if n.startswith(k + "_"):
            return k
    return "Cave_Tunnel"


def godot_dir(run):
    return TPK / "SimEnvGoDot" / "Tests" / SCENES[key(run)]["godot"]


def data_dir(run):
    return godot_dir(run) / "data"


def keypoints(run):
    """The route of the run: a scenario's own keypoints file (several laps, make_hall_scenario.py --laps) if
    cave_meta.json names one, else the scene's keypoints_cave.txt."""
    kp = meta(run).get("scenarios", {}).get(Path(run).name, {}).get("keypoints")
    return godot_dir(run) / (kp or "keypoints_cave.txt")


def name(run):
    """Short name: bag mimosa_baseline/bags/<name>_rovio_in.bag, ROVIO results <name>_rovio_cave_cave_cam0."""
    return SCENES[key(run)]["name"]


def rovio_dir(run):
    return TPK / "mimosa_baseline" / "results" / f"{name(run)}_rovio_cave_cave_cam0"


def meta(run):
    f = godot_dir(run) / "cave_meta.json"
    return json.loads(f.read_text()) if f.exists() else {}


def outages(run):
    m = meta(run).get("outages")
    if not m:
        return dict(TUNNEL_OUTAGES)
    return {k: tuple(tuple(w) for w in v) for k, v in m.items()}


def dvl_out_short(run):
    m = meta(run).get("dvl_out_short")
    return tuple(tuple(w) for w in m) if m else TUNNEL_DVL_OUT


def turbid_zones(run):
    """Turbid zones {key: (t0, t1)}: a scenario of the run in cave_meta.json ('scenarios', e.g. Cave_Hall_murky),
    else the 'turbid_zones' keys (Cave Hall: clutter, clean, curve), else the clutter and clean outage windows
    (Cave Network, Cave Tunnel)."""
    sc = meta(run).get("scenarios", {}).get(Path(run).name)
    if sc:
        return {k: tuple(v) for k, v in sc["zones"].items()}
    o = outages(run)
    keys = meta(run).get("turbid_zones", {}).get("keys", ["clutter", "clean"])
    return {k: tuple(o[k][0]) for k in keys}
