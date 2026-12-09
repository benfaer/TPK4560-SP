extends Node
## TPK4560: turbid zones along the cave route, and the lamp data for the lamp scattering in UnderwaterOptics.
##
## The route is a replayed spline, so a time window is a fixed stretch of tunnel. Inside a zone the water is
## Petzold's "turbid harbor" water (San Diego harbour, 530 nm: a = 0.366, b = 1.824, c = 2.190 1/m; Petzold 1972,
## as tabulated in Mobley 1994, Light and Water, table 3.10). Outside, the scene's own water (water_condition).
## The zone weight ramps over ramp_s at each edge (a plume edge, about 0.7 m at 0.35 m/s).
## Writes turbidity.csv (t_s, w, c_r, c_g, c_b) to the scene's SimulationOutput folder, so the evaluation knows
## where the camera was blinded without guessing.

## The EnvironmentManager (its ocean_env holds the UnderwaterOptics effect).
@export var environment: Node
@export var lamps: Array[SpotLight3D] = []
## Zones as (t_start, t_end) in sim seconds: fully turbid in between.
@export var zones: PackedVector2Array = PackedVector2Array([Vector2(148.6, 168.6), Vector2(377.6, 397.6)])
@export var ramp_s: float = 2.0
## Turbid water: absorption is the scene's own water plus the particle/CDOM part of Petzold's harbour value
## (0.366 - 0.10 for clear water at 530 nm, taken grey), scattering is Petzold's b.
@export var a_extra: Color = Color(0.266, 0.266, 0.266, 1.0)
@export var b_turbid: Color = Color(1.824, 1.824, 1.824, 1.0)
@export var lamp_scattering: bool = true
@export var log_csv: bool = true
@export var log_rate_hz: float = 10.0

var _opt: UnderwaterOptics
var _a0: Color
var _b0: Color
var _file: FileAccess
var _next_log: float = 0.0


func _get_optics() -> UnderwaterOptics:
	if _opt:
		return _opt
	if environment == null:
		return null
	var oe = environment.get("ocean_env")
	if oe == null:
		return null
	oe._find_underwater_optics_effect()
	_opt = oe.underwater_optics
	if _opt:
		_a0 = _opt.a_water
		_b0 = _opt.b_water
	return _opt


func zone_weight(t: float) -> float:
	var w := 0.0
	for z in zones:
		var r := maxf(ramp_s, 1e-3)
		w = maxf(w, smoothstep(z.x - r, z.x, t) * (1.0 - smoothstep(z.y, z.y + r, t)))
	return w


func _open_log() -> void:
	var scene_name: String = String(get_tree().current_scene.name) if get_tree().current_scene else "NoScene"
	var dir := "user://SimulationOutput/%s" % scene_name
	DirAccess.make_dir_recursive_absolute(ProjectSettings.globalize_path(dir))
	_file = FileAccess.open(dir + "/turbidity.csv", FileAccess.WRITE)
	if _file:
		_file.store_line("t_s,w,c_r,c_g,c_b")


func _lamp_data() -> PackedFloat32Array:
	var d := PackedFloat32Array()
	for l in lamps:
		if l == null or not l.is_visible_in_tree():
			continue
		var tr := l.global_transform
		var p := tr.origin
		var dir := (-tr.basis.z).normalized()
		# Godot without physical light units: light colour = colour * energy * PI (light_storage.cpp)
		var col := l.light_color.srgb_to_linear() * (l.light_energy * PI)
		d.append_array([p.x, p.y, p.z, 1.0 / maxf(l.spot_range, 1e-3),
				dir.x, dir.y, dir.z, cos(deg_to_rad(l.spot_angle)),
				col.r, col.g, col.b, l.spot_attenuation,
				l.spot_angle_attenuation, 0.0, 0.0, 0.0])
	return d


func _process(_delta: float) -> void:
	var opt := _get_optics()
	if opt == null:
		return
	var t: float = SimulationClock.sim_time
	var w := zone_weight(t)
	opt.a_water = Color(_a0.r + w * a_extra.r, _a0.g + w * a_extra.g, _a0.b + w * a_extra.b, 1.0)
	opt.b_water = _b0.lerp(b_turbid, w)
	opt.lamp_scattering = lamp_scattering
	opt.lamp_data = _lamp_data()
	if log_csv:
		if _file == null:
			_open_log()
		if _file and t >= _next_log:
			var a := opt.a_water
			var b := opt.b_water
			_file.store_line("%.4f,%.4f,%.4f,%.4f,%.4f" % [t, w, a.r + b.r, a.g + b.g, a.b + b.b])
			_next_log = t + 1.0 / maxf(log_rate_hz, 1e-3)


func _exit_tree() -> void:
	if _file:
		_file.flush()
		_file = null
