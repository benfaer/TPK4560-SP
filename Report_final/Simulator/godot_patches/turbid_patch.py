#!/usr/bin/env python3
"""TPK4560: lamp backscatter (single scattering of the vehicle's own lamps) in SimEnvGoDot's underwater optics.

Idempotent and opt-in: UnderwaterOptics.lamp_scattering is false by default, so other scenes are unchanged.
Changes addons/uuv_simulator/Environment/underwater_optics_effect.gd and Shaders/underwater_optics.glsl.
Run:  python3 sim/cave/turbid_patch.py SimEnvGoDot   then   Godot --headless --path SimEnvGoDot --import
Not to be pushed without agreement from Aardal / supervisor.
"""
import sys
from pathlib import Path

MARK = "TPK4560 lamp scattering"


def sub(text, old, new, done):
    if done in text:
        return text
    assert text.count(old) == 1, f"pattern not found once: {old[:60]!r}"
    return text.replace(old, new)


def patch_effect(p):
    t = p.read_text()
    t = sub(t, '@export_group("Sun (Single Direction Approx)")',
            '''@export_group("Lamps (TPK4560)")
## TPK4560 lamp scattering: single scattering of the vehicle's own lamps along each view ray (backscatter veil).
## Off by default. lamp_data is set every frame by the scene (Tests/Cave Network/turbidity_zones.gd):
## 16 floats per lamp (at most 2): pos.xyz, 1/range, dir.xyz, cos(cone), colour*energy*PI (rgb), decay, cone_atten, 0, 0, 0.
@export var lamp_scattering: bool = false
## Henyey-Greenstein g for the lamp light; 0.924 is the usual fit to Petzold's measured phase functions (Mobley 1994).
@export_range(0.0, 0.99, 0.001) var lamp_hg_g: float = 0.924
@export_range(4, 128) var lamp_steps: int = 32
var lamp_data: PackedFloat32Array = PackedFloat32Array()

@export_group("Sun (Single Direction Approx)")''', MARK)
    t = sub(t, '''	data.append_array([sc.r, sc.g, sc.b, sun_sfactor])
''', '''	data.append_array([sc.r, sc.g, sc.b, sun_sfactor])

	# 9) TPK4560 lamp scattering: lamp_misc (vec4) + 2 lamps x 4 vec4
	var n_l: int = mini(lamp_data.size() / 16, 2) if lamp_scattering else 0
	data.append_array([float(n_l), lamp_hg_g, float(lamp_steps), 0.0])
	for i in range(2):
		if i < n_l:
			data.append_array(lamp_data.slice(i * 16, (i + 1) * 16))
		else:
			var z := PackedFloat32Array()
			z.resize(16)
			data.append_array(z)
''', "9) TPK4560 lamp scattering")
    p.write_text(t)


def patch_shader(p):
    t = p.read_text()
    t = sub(t, '''    vec4 sun_color; // rgb sun color/intensity, w = strength
} u;''', '''    vec4 sun_color; // rgb sun color/intensity, w = strength

    // TPK4560 lamp scattering: x = number of lamps (0-2), y = HG g, z = steps
    vec4 lamp_misc;
    // per lamp: [pos.xyz, 1/range], [dir.xyz, cos(cone)], [colour*energy*PI, decay], [cone_atten, 0, 0, 0]
    vec4 lamp[8];
} u;''', MARK)
    t = sub(t, '''void main() {''', '''// TPK4560 lamp scattering: radiance scattered towards the camera from the vehicle's spot lamps along the view
// ray, single scattering. The lamp irradiance uses Godot's own spot light model (scene_forward_lights_inc.glsl:
// get_omni_attenuation and the cone rim), so it is in the same units as the lit surfaces in the colour buffer:
//   L = sum_lamps int_0^s_max  I * att(x) * exp(-c |x - lamp|) * b * p_HG(cos theta) * exp(-c s) ds
// Shadowing of the lamp light inside the medium is ignored. Quadratic step spacing (dense near the camera).
vec3 lamp_inscatter(vec3 cam, vec3 V, float s_max, vec3 c, vec3 b) {
    int n = int(u.lamp_misc.x + 0.5);
    if (n <= 0) {
        return vec3(0.0);
    }
    float g = u.lamp_misc.y;
    int N = max(int(u.lamp_misc.z + 0.5), 1);
    float smax = s_max;
    for (int l = 0; l < n; ++l) {
        smax = min(smax, 1.0 / max(u.lamp[4 * l].w, 1e-3));
    }
    smax = max(smax, 0.0);
    vec3 acc = vec3(0.0);
    for (int i = 0; i < N; ++i) {
        float t0 = float(i) / float(N);
        float t1 = float(i + 1) / float(N);
        float s0 = smax * t0 * t0;
        float s1 = smax * t1 * t1;
        float s = 0.5 * (s0 + s1);
        vec3 x = cam + V * s;
        vec3 T_cam = beer(c, s);
        for (int l = 0; l < n; ++l) {
            vec4 P = u.lamp[4 * l];
            vec4 D = u.lamp[4 * l + 1];
            vec4 C = u.lamp[4 * l + 2];
            vec4 A = u.lamp[4 * l + 3];
            vec3 Lr = x - P.xyz;
            float d = max(length(Lr), 1e-3);
            vec3 Ln = Lr / d;
            float nd = d * P.w;
            nd *= nd;
            nd *= nd;
            nd = max(1.0 - nd, 0.0);
            nd *= nd;
            float att = nd * pow(d, -C.w);
            float scos = max(dot(Ln, D.xyz), D.w);
            float rim = max(1e-4, (1.0 - scos) / (1.0 - D.w));
            att *= 1.0 - pow(rim, A.x);
            if (att <= 0.0) {
                continue;
            }
            acc += C.rgb * att * beer(c, d) * b * phase_hg(dot(Ln, -V), g) * T_cam * (s1 - s0);
        }
    }
    return acc;
}

void main() {''', "vec3 lamp_inscatter(")
    t = sub(t, '''    col.rgb = max(direct + in_scatter, vec3(0.0));''',
            '''    // TPK4560 lamp scattering (zero unless UnderwaterOptics.lamp_scattering is on)
    vec3 lamp_scatter = lamp_inscatter(cam_ws, V, water_dist, c, b);

    col.rgb = max(direct + in_scatter + lamp_scatter, vec3(0.0));''', "direct + in_scatter + lamp_scatter")
    p.write_text(t)


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "SimEnvGoDot")
    patch_effect(root / "addons/uuv_simulator/Environment/underwater_optics_effect.gd")
    patch_shader(root / "addons/uuv_simulator/Shaders/underwater_optics.glsl")
    print("patched", root)


if __name__ == "__main__":
    main()
