#!/usr/bin/env python3
"""Opt-in 'no sunlight' switch for SimEnvGoDot's underwater optics (TPK4560, 22.10.2026).
Default unchanged (sunlight on): only scenes that set sunlight = false on the Environment instance
(EnvironmentManager, forwarded to OceanEnvironment and UnderwaterOptics) are affected.
With sunlight off: (1) the downwelling depth loss exp(-c*depth/mu0) is no longer applied to the
rendered scene (it also darkened the vehicle's own lamps with depth), (2) no sun in-scattering,
(3) no sun light, ambient light or sky reflections (OceanEnvironment._apply_sunlight): only the
vehicle's lamps light the cave, (4) the lamp light is attenuated on the way out to the surface as well as
back to the camera (Beer over twice the view distance; the lamps sit next to the camera).
The attenuation along the view ray (camera -> surface, Beer) is kept.
    python3 no_sunlight_patch.py <SimEnvGoDot root>"""
import sys
from pathlib import Path
root = Path(sys.argv[1]); U = root / "addons/uuv_simulator"
def sub(p, a, b, n=1, done=None):
    s = p.read_text()
    if b in s or (done is not None and done in s): return
    assert s.count(a) >= 1, (p, a[:60]); p.write_text(s.replace(a, b, n))
g = U / "Shaders/underwater_optics.glsl"
sub(g, "    if (frag_under) {\n        surface_radiance *= beer(c, frag_depth / mu0);",
       "    if (frag_under && u.misc.y < 0.5) {  // TPK4560: misc.y = 1 -> no sunlight in the scene (cave)\n        surface_radiance *= beer(c, frag_depth / mu0);")
e = U / "Environment/underwater_optics_effect.gd"
sub(e, "@export_range(0.0, 50.0, 0.1) var sun_sfactor: float = 5.0\n",
       "@export_range(0.0, 50.0, 0.1) var sun_sfactor: float = 5.0\n"
       "## TPK4560: false = no sunlight reaches the scene (e.g. a cave): no depth loss on the scene, no sun in-scattering\n"
       "@export var sunlight_in_scene: bool = true\n")
sub(e, "\tdata.append_array([water_level, 0.0, surface_softness, gate])",
       "\tdata.append_array([water_level, 0.0 if sunlight_in_scene else 1.0, surface_softness, gate])")
sub(e, "\tdata.append_array([sun_color.r, sun_color.g, sun_color.b, sun_sfactor])",
       "\tvar sc: Color = sun_color if sunlight_in_scene else Color(0, 0, 0, 1)\n\tdata.append_array([sc.r, sc.g, sc.b, sun_sfactor])")
o = U / "Environment/OceanEnvironment.gd"
sub(o, "var underwater_optics: UnderwaterOptics\n",
       "var underwater_optics: UnderwaterOptics\n"
       "## TPK4560: false for scenes without sunlight (caves); passed to UnderwaterOptics.sunlight_in_scene\n"
       "@export var sunlight: bool = true:\n\tset(v):\n\t\tsunlight = v\n\t\t_find_underwater_optics_effect()\n"
       "\t\tif underwater_optics:\n\t\t\tunderwater_optics.sunlight_in_scene = v\n")
sub(o, "\t_apply_turbidity()\n\nfunc _process",
       "\t_apply_turbidity()\n\tif underwater_optics:\n\t\tunderwater_optics.sunlight_in_scene = sunlight\n\nfunc _process", done="\t\tunderwater_optics.sunlight_in_scene = sunlight\n")
m = U / "Environment/environment_manager.gd"
sub(m, "@export_range(0.0, 1.0, 0.01) var water_condition: float = 0.0:\n",
       "## TPK4560: false for scenes without sunlight (caves); forwarded to OceanEnvironment.sunlight\n"
       "@export var sunlight: bool = true:\n\tset(v):\n\t\tsunlight = v\n\t\tif ocean_env:\n\t\t\tocean_env.sunlight = v\n"
       "@export_range(0.0, 1.0, 0.01) var water_condition: float = 0.0:\n")
sub(m, "\tadd_to_group(\"environment_manager\")\n",
       "\tadd_to_group(\"environment_manager\")\n\tif ocean_env:\n\t\tocean_env.sunlight = sunlight  # TPK4560\n")
o2 = U / "Environment/OceanEnvironment.gd"
sub(o2, "\t\tif underwater_optics:\n\t\t\tunderwater_optics.sunlight_in_scene = v\n",
        "\t\tif underwater_optics:\n\t\t\tunderwater_optics.sunlight_in_scene = v\n\t\t_apply_sunlight()\n")
sub(o2, "func _process(delta: float) -> void:",
        "## TPK4560: without sunlight (a cave) only the vehicle's own lights light the scene: the sun\n"
        "## (DirectionalLight3D children, which cast no shadows and so lit the cave through the rock), the\n"
        "## ambient light and the reflections from the sky are switched off.\n"
        "func _apply_sunlight() -> void:\n"
        "\tif not is_inside_tree() or environment == null:\n\t\treturn\n"
        "\tfor c in find_children(\"*\", \"DirectionalLight3D\", true, false):\n\t\tc.visible = sunlight\n"
        "\tif not sunlight:\n"
        "\t\tenvironment = environment.duplicate()\n"
        "\t\tenvironment.ambient_light_source = Environment.AMBIENT_SOURCE_DISABLED\n"
        "\t\tenvironment.reflected_light_source = Environment.REFLECTION_SOURCE_DISABLED\n"
        "\t\tenvironment.background_mode = Environment.BG_COLOR\n"
        "\t\tenvironment.background_color = Color(0, 0, 0)\n\n"
        "func _process(delta: float) -> void:")
sub(o2, "\t\tunderwater_optics.sunlight_in_scene = sunlight\n\n",
        "\t\tunderwater_optics.sunlight_in_scene = sunlight\n\t_apply_sunlight()\n\n")
sub(g, "    vec3 T_view = beer(c, water_dist);",
       "    // TPK4560: without sunlight the scene is lit only by the vehicle's lamps, which sit next to the camera:\n"
       "    // the light travels lamp -> surface -> camera, about twice the view distance, and is attenuated on both legs.\n"
       "    vec3 T_view = (u.misc.y < 0.5) ? beer(c, water_dist) : beer(c, 2.0 * water_dist);")
print("patched", root)
