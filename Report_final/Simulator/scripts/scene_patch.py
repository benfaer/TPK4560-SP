#!/usr/bin/env python3
"""
Additions to the generated Cave Network scene for the SVIn2 comparison (21.10.2026). Scene and
logger settings only; the sensor models of SimEnvGoDot are not changed.

  add_profiling_sonar  a second MSIS as a profiling sonar like SVIn2's Imagenex 831L: it spins about
                       the vehicle's forward axis, so it scans the cross-section plane (parallel to the
                       camera image plane, as mounted in SVIn2). 831L datasheet: 2.25 MHz, 1.4 deg
                       conical beam, 0.125-6 m range. Head speed 90 deg/s (SVIn2: a full 360 deg scan
                       every 4 s); 50 pings/s gives 1.8 deg steps (the 831L steps 0.9 deg; 100 pings/s
                       is above the 60 rendered frames per simulated second of --fixed-fps 60).
                       500 bins over 6 m. Logged to msis_profiling.csv (t_s, angle_deg, bins).
  set_no_sunlight      no sunlight in the cave (optics patch: no sun, ambient or sky light, no depth loss); lamps 16 (22.10.2026)
  set_camera_ext       camera images as JPEG (Godot save_jpg, quality 0.75): ~20 kB instead of ~390 kB
                       per 640x480 frame, so the 20 Hz stereo pair of the 498 s run fits on disk.

Geometry (checked by hand from msis_sensor.gd: beam = node basis * RotY(angle) * upright, the beam axis
is the viewport's -Z): with the node basis rows (0,1,0; -1,0,0; 0,0,1) the beam for head angle a is,
in the vehicle's Godot axes (x fwd, y up, z right), (0, sin a, -cos a): a = 0 to the left, 90 up,
180 right, 270 down; the scan plane is the vehicle's y-z plane.

    python3 scene_patch.py <scene.tscn>      patch a scene in place (a copy is kept as <scene>.before_svin)
"""

from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path

PROFILER_POS = (0.30, 0.0, 0.0)        # Godot, vehicle frame: 0.30 m forward of the vehicle origin, ahead of the frame

MSIS_PROFILER = '''[node name="MSISProfiling" type="Node3D" parent="PoseSplineFollower"]
transform = Transform3D(0, 1, 0, -1, 0, 0, 0, 0, 1, {x:g}, {y:g}, {z:g})
script = ExtResource("msis")
deg_per_sec = 90.0
scan_direction = 1
angle_start = 0.0
max_range_m = 6.0
min_range_m = 0.125
vertical_beam_angle = 1.4
horizontal_beam_angle = 1.4
n_bins = 500
source_gain = 10.0
mul_noise_intensity_sigma = 0.5
sample_rate = 50.0
output_frame = SubResource("f_msis_p")

'''

LOGGER = '''[node name="MSISProfilingToCSV" type="Node" parent="Loggers" node_paths=PackedStringArray("msis")]
script = ExtResource("msis_log")
msis = NodePath("../../PoseSplineFollower/MSISProfiling")
write_header = true
filename = "msis_profiling"
create_timestamped_name = false

'''


def add_profiling_sonar(txt: str, pos=PROFILER_POS) -> str:
    if 'name="MSISProfiling"' in txt:
        return txt
    m = re.search(r'\[sub_resource type="Resource" id="f_msis"\]\nscript = ExtResource\("frame"\)\n', txt)
    if m is None:
        raise RuntimeError("no f_msis frame resource in the scene")
    txt = txt.replace(m.group(0), m.group(0) + '\n[sub_resource type="Resource" id="f_msis_p"]\nscript = ExtResource("frame")\n', 1)
    anchor = '[node name="DVL" type="Node3D" parent="PoseSplineFollower"]'
    if anchor not in txt:
        raise RuntimeError("no DVL node to insert before")
    txt = txt.replace(anchor, MSIS_PROFILER.format(x=pos[0], y=pos[1], z=pos[2]) + anchor, 1)
    lanchor = '[node name="DVLToCSV"'
    txt = txt.replace(lanchor, LOGGER + lanchor, 1)
    return txt


def set_camera_ext(txt: str, ext: str = "jpg") -> str:
    def fix(m):
        block = m.group(0)
        if "image_extension" in block:
            return re.sub(r'image_extension = "[^"]*"', f'image_extension = "{ext}"', block)
        return block.replace("create_timestamped_name = false", f'image_extension = "{ext}"\ncreate_timestamped_name = false', 1)
    return re.sub(r'\[node name="CameraImageLogger(Right)?" type="Node" parent="Loggers"[^\n]*\n(.*?)\n\n', fix, txt, flags=re.S)


LAMP_ENERGY = 16.0    # the lamp energy the scene had before the sunlight fix (no new tuning): only the lamps light the cave


def set_no_sunlight(txt: str, lamp_energy: float = LAMP_ENERGY) -> str:
    """No sunlight in the cave (SimEnvGoDot patched with svin_baseline/no_sunlight_patch.py): the optics
    shader no longer darkens the scene, including the vehicle's own lamps, with depth (as downwelling
    sunlight). The lamps are then set to `lamp_energy`."""
    if "sunlight = false" not in txt:
        txt = txt.replace('[node name="Environment" parent="." instance=ExtResource("env")]\n',
                          '[node name="Environment" parent="." instance=ExtResource("env")]\nsunlight = false\n', 1)
    import re
    return re.sub(r"(\[node name=\"Lamp(Left|Right)\" type=\"SpotLight3D\"[^\n]*\n(?:[^\[]*?))light_energy = [0-9.]+",
                  lambda m: m.group(1) + f"light_energy = {lamp_energy:g}", txt)


def main():
    p = Path(sys.argv[1])
    txt = p.read_text()
    new = set_no_sunlight(set_camera_ext(add_profiling_sonar(txt)))
    if new == txt:
        print("already patched"); return
    bak = p.with_name(p.name + ".before_svin")
    if not bak.exists():
        shutil.copy2(p, bak)
    p.write_text(new)
    print("patched", p, "(copy:", bak.name + ")")


if __name__ == "__main__":
    main()
