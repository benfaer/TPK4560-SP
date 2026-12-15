"""Replay of one run through the cave: what the vehicle sees, where MMCN thinks it is, and when each manager
judges its sensor unhealthy, all at the same time.

    python replay_run.py                                      # MMCN in seed 5, in a window
    python replay_run.py --seed 7 --variant mmcn_no_checks    # seed 7 without health checks, where it fails
    python replay_run.py --start 280 --speed 5                # start at the second turbid zone, slower
    python replay_run.py --save output/replay.mp4             # a video instead of a window (needs ffmpeg)
    python replay_run.py --frames 100 200 310                 # pictures at these times, into output/

The window has four parts.
    Camera (top left)    the left camera image. The box under it says whether the camera manager uses the
                         camera, or why not: ORB-SLAM3 is not tracking, or the gyro check rejected it.
    FLS (bottom left)    the forward-looking sonar image as a fan, 9 m and 120 degrees, with the cells that
                         SOCA-CFAR kept as dots. The box under it says whether the FLS factor is used, used
                         with its degenerate direction left out, or missing.
    Map (top right)      the cave from above. The grey walls are the FLS scans placed at the true pose, the
                         brown bands the turbid zones and the green band the smooth stretch. The black ring is
                         the true position. The track is the real-time estimate, dark where the camera is used
                         and light where only the FLS and the IMU carry it. The cyan dots are the newest FLS
                         scan placed with the estimate.
    Timeline (bottom)    the horizontal error of the real-time estimate over the whole run, and under it the
                         health of the camera manager and the FLS manager. The vertical line is now.

Keys: space pause or play, right / left 10 s forward or back, up / down faster or slower, z follow the
vehicle on the map, c show or hide the CFAR detections, click in the timeline to jump there.

All data come from data/, as for the figures. The camera and FLS images come from data/replay_frames.npz,
which make_replay_frames.py makes from the run folder. Without that file the replay runs with the FLS detections only.
"""
import argparse
import io
import sys
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--seed", type=int, default=5, help="seed 0 to 9 (default 5, the seed of the figures)")
ap.add_argument("--variant", default="mmcn", choices=["mmcn", "mmcn_no_checks", "sonar_only", "imu_orbslam3"])
ap.add_argument("--start", type=float, default=0.0, help="start time [s]")
ap.add_argument("--end", type=float, default=None, help="end time [s] (default: the end of the run)")
ap.add_argument("--speed", type=float, default=10.0, help="times real time (default 10)")
ap.add_argument("--save", type=Path, help="write a video (.mp4 with ffmpeg, or .gif) instead of opening a window")
ap.add_argument("--frames", type=float, nargs="+", help="write pictures at these times [s] into output/")
args = ap.parse_args()

import matplotlib  # noqa: E402
if args.save or args.frames:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import animation  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from PIL import Image  # noqa: E402

import common as C  # noqa: E402

import logging  # noqa: E402
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
_HAS_LM = any(f.name == "Latin Modern Roman" for f in matplotlib.font_manager.fontManager.ttflist)
plt.rcParams.update({"font.family": ["Latin Modern Roman" if _HAS_LM else "DejaVu Serif"], "font.size": 10,
                     "axes.edgecolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666",
                     "axes.spines.top": False, "axes.spines.right": False, "toolbar": "None",
                     "keymap.back": [], "keymap.forward": [], "keymap.home": [], "keymap.zoom": []})

INK, INK2 = "#191919", "#666666"
ZONE, ZONE_STRONG, SMOOTH = "#efe9df", "#dcc28a", "#009E73"
GOOD, BAD, REJECTED, DEGENERATE, ABSENT = "#009E73", "#B2182B", "#D55E00", "#E69F00", "#bdbdbd"
COLOR = {"mmcn": "#0072B2", "sonar_only": "#E69F00", "mmcn_no_checks": "#009E73", "imu_orbslam3": "#D55E00"}
LIGHT = {"mmcn": "#a6cbe6", "sonar_only": "#f3d08f", "mmcn_no_checks": "#99d8c4", "imu_orbslam3": "#efb08f"}
ZONE_NUMBER = {"branch": 1, "hall": 2, "wing": 3, "curve": 4}

# camera: 0 used, 1 lost, 2 rejected by the gyro check, -1 no camera manager in this variant
CAMERA_STATE = {0: ("camera used", GOOD), 1: ("camera lost: ORB-SLAM3 is not tracking", BAD),
                2: ("camera rejected by the gyro check", REJECTED), -1: ("no camera manager in this variant", ABSENT)}
# fls: 1 factor used, 2 used with the degenerate direction left out, 0 no factor, -1 no FLS manager
FLS_STATE = {1: ("FLS factor used", GOOD), 2: ("FLS degenerate: the weak direction is left out", DEGENERATE),
             0: ("no FLS factor: rejected or missing", BAD), -1: ("no FLS manager in this variant", ABSENT)}

FLS_RANGE, FLS_HALF_WIDTH = C.FLS_RANGE, np.radians(60.0)


# ----------------------------------------------------------------------------- data
def manager_health(run, name):
    """Health of the two managers at each state, as common.health, with -1 for a manager the variant lacks."""
    has_cam, has_fls = f"{name}/cam_t" in run, f"{name}/fls_rec" in run
    r = dict(run)
    if not has_cam:
        r.update({f"{name}/cam_t": np.array([-1e9]), f"{name}/cam_ok": np.array([1]), f"{name}/cam_why": np.array([0])})
    if not has_fls:
        r[f"{name}/fls_rec"] = np.zeros((0, 4))
    cam, fls = C.health(r, name)
    return (cam if has_cam else np.full_like(cam, -1)), (fls if has_fls else np.full_like(fls, -1))


class Frames:
    """The camera and FLS images of data/replay_frames.npz, decoded when they are needed."""

    def __init__(self):
        path = C.DATA / "replay_frames.npz"
        self.ok = path.exists()
        if self.ok:
            z = np.load(path)
            self._cam = (z["cam_t"], z["cam_bytes"], z["cam_offsets"])
            self._fls = (z["fls_t"], z["fls_bytes"], z["fls_offsets"])

    @staticmethod
    def _get(store, t):
        times, data, off = store
        i = int(np.clip(np.searchsorted(times, t, side="right") - 1, 0, len(times) - 1))
        return np.asarray(Image.open(io.BytesIO(data[off[i]:off[i + 1]].tobytes())))

    def camera(self, t):
        return self._get(self._cam, t)

    def fls(self, t):
        return self._get(self._fls, t)


def fan_lookup(n_range, n_beams, res=0.03):
    """Index map from a top-down grid of the fan to the cells of an FLS image of n_range x n_beams."""
    half = FLS_RANGE * np.sin(FLS_HALF_WIDTH)
    x = np.arange(-half, half, res) + res / 2
    y = np.arange(0, FLS_RANGE, res) + res / 2
    X, Y = np.meshgrid(x, y)
    r, b = np.hypot(X, Y), np.arctan2(X, Y)
    inside = (r < FLS_RANGE) & (abs(b) < FLS_HALF_WIDTH)
    row = np.clip((r / FLS_RANGE * n_range).astype(int), 0, n_range - 1)
    col = np.clip(((b + FLS_HALF_WIDTH) / (2 * FLS_HALF_WIDTH) * n_beams).astype(int), 0, n_beams - 1)
    return row, col, inside, (-half, half, 0, FLS_RANGE)


def cfar_in_fan():
    """The SOCA-CFAR detections of each logged FLS frame, as x (starboard) and y (forward) in the fan."""
    z = np.load(C.DATA / "fls_detections.npz")
    r = (z["row"] + 0.5) * FLS_RANGE / C.FLS_CELLS
    b = np.radians((z["col"] + 0.5) * 120.0 / C.FLS_BEAMS - 60.0)
    pts = np.column_stack([r * np.sin(b), r * np.cos(b)])
    return z["t"], np.split(pts, np.cumsum(z["n"])[:-1])


def place_of(t, rt):
    for name, (a, b) in rt["turbid"].items():
        if a <= t <= b:
            return f"turbid zone {ZONE_NUMBER[name.replace('_lap2', '')]}", ZONE_STRONG
    for a, b in rt["stretch"]:
        if a <= t <= b:
            return "smooth, self-similar stretch", SMOOTH
    if rt["lap1_end"] < t < rt["lap2_start"]:
        return "turning in chamber A", INK2
    return "clear water", INK2


def wall_image(gt, res=0.1):
    """The cave walls as a grey image, faster to draw than the points."""
    w = C.cave_walls(gt, share=0.5)
    xe = np.arange(-10, 56, res)
    ye = np.arange(-25, 28, res)
    h, _, _ = np.histogram2d(w[:, 0], w[:, 1], bins=[xe, ye])
    rgba = np.zeros(h.T.shape + (4,))
    rgba[..., :3] = 0.55
    rgba[..., 3] = np.clip(h.T / 3.0, 0, 1) * 0.8
    return rgba, (xe[0], xe[-1], ye[0], ye[-1])


# ----------------------------------------------------------------------------- the replay
class Replay:
    def __init__(self, seed, variant):
        self.gt, self.rt = C.ground_truth(), C.route()
        run = C.load_seed(seed)
        self.variant = variant
        self.t = run[f"{variant}/t"]
        self.xy = run[f"{variant}/x_online"][:, :2]
        self.yaw = run[f"{variant}/yaw_ahrs"] + run[f"{variant}/psi"]
        _, self.err = C.online_error(run, variant, self.gt)
        self.cam, self.fls = manager_health(run, variant)
        self.frames = Frames()
        self.scan_t, self.scans = C.fls_scans()
        self.cfar_t, self.cfar = cfar_in_fan()
        self.t_end = float(self.t[-1])
        self.now, self.speed, self.paused, self.follow, self.show_cfar = 0.0, 10.0, False, False, True
        self._build(seed)

    # ------------------------------------------------------------------ layout
    def _build(self, seed):
        gt, rt = self.gt, self.rt
        fig = self.fig = plt.figure(figsize=(16, 9), facecolor="white")
        gs = fig.add_gridspec(12, 20, left=0.02, right=0.98, bottom=0.05, top=0.93, hspace=0.6, wspace=0.4)
        self.ax_cam = fig.add_subplot(gs[0:6, 0:7])
        self.ax_fls = fig.add_subplot(gs[6:12, 0:7])
        self.ax_map = fig.add_subplot(gs[0:8, 7:20])
        self.ax_err = fig.add_subplot(gs[8:11, 8:20])
        self.ax_hl = fig.add_subplot(gs[11:12, 8:20], sharex=self.ax_err)
        name = {"mmcn": "MMCN", "mmcn_no_checks": "MMCN, no health checks", "sonar_only": "Sonar only",
                "imu_orbslam3": "IMU + ORB-SLAM3"}[self.variant]
        self.title = fig.text(0.02, 0.965, "", fontsize=13, color=INK, va="center", fontweight="bold")
        fig.text(0.98, 0.965, f"{name}, seed {seed}", fontsize=13, color=COLOR[self.variant], va="center",
                 ha="right", fontweight="bold")

        # camera
        a = self.ax_cam
        a.axis("off")
        a.set_title("Camera", loc="left", fontsize=11, color=INK)
        blank = np.zeros((240, 320, 3), np.uint8)
        self.im_cam = a.imshow(self.frames.camera(0) if self.frames.ok else blank)
        if not self.frames.ok:
            a.text(160, 120, "no images:\nrun make_replay_frames.py", color="white", ha="center", va="center")
        self.cam_box = a.text(0.0, -0.03, "", transform=a.transAxes, ha="left", va="top", fontsize=11,
                              color="white", bbox=dict(boxstyle="round,pad=0.3", lw=0))

        # FLS fan
        a = self.ax_fls
        a.set_aspect("equal")
        a.axis("off")
        a.set_title("Forward-looking sonar (9 m, 120°)", loc="left", fontsize=11, color=INK)
        self.lookup = fan_lookup(304, 256)
        row, col, inside, extent = self.lookup
        self.im_fls = a.imshow(np.zeros(row.shape), origin="lower", extent=extent, cmap="copper",
                                 norm=matplotlib.colors.PowerNorm(0.5, vmin=0, vmax=255))
        for rr in (3, 6, 9):
            th = np.linspace(-FLS_HALF_WIDTH, FLS_HALF_WIDTH, 60)
            a.plot(rr * np.sin(th), rr * np.cos(th), color=INK2, lw=0.5, alpha=0.6)
            a.text(rr * np.sin(FLS_HALF_WIDTH) + 0.25, rr * np.cos(FLS_HALF_WIDTH), f"{rr} m", fontsize=8, color=INK2,
                   va="center")
        for s in (-1, 1):
            a.plot([0, s * FLS_RANGE * np.sin(FLS_HALF_WIDTH)], [0, FLS_RANGE * np.cos(FLS_HALF_WIDTH)], color=INK2, lw=0.5)
        self.cfar_dots, = a.plot([], [], ".", color="#56B4E9", ms=1.5, alpha=0.8)
        a.set_xlim(extent[0] - 0.3, extent[1] + 0.8)
        a.set_ylim(-0.3, FLS_RANGE + 0.3)
        self.fls_box = a.text(0.0, -0.03, "", transform=a.transAxes, ha="left", va="top", fontsize=11,
                              color="white", bbox=dict(boxstyle="round,pad=0.3", lw=0))

        # map
        a = self.ax_map
        a.set_aspect("equal")
        a.axis("off")
        walls, ext = wall_image(gt)
        a.imshow(walls, origin="lower", extent=ext, interpolation="nearest", zorder=0)
        for p0, p1 in rt["turbid"].values():
            m = (gt["t"] >= p0) & (gt["t"] <= p1)
            a.plot(*gt["p"][m, :2].T, color=ZONE_STRONG, lw=9, solid_capstyle="butt", zorder=1, alpha=0.8)
        for p0, p1 in rt["stretch"]:
            m = (gt["t"] >= p0) & (gt["t"] <= p1)
            a.plot(*gt["p"][m, :2].T, color=SMOOTH, lw=9, solid_capstyle="butt", zorder=1, alpha=0.35)
        a.plot(*gt["p"][:, :2].T, color="#cfcfcf", lw=0.6, zorder=2)
        seg = np.stack([self.xy[:-1], self.xy[1:]], axis=1)
        used = self.cam[1:] == 0
        self.seg_colors = np.where(used[:, None], matplotlib.colors.to_rgba_array(COLOR[self.variant]),
                                   matplotlib.colors.to_rgba_array(LIGHT[self.variant]))
        self.segments = seg
        self.track = LineCollection([], linewidths=1.6, zorder=4)
        a.add_collection(self.track)
        self.scan_dots, = a.plot([], [], ".", color="#56B4E9", ms=1.2, zorder=3)
        self.truth_dot, = a.plot([], [], "o", mfc="none", mec=INK, mew=1.5, ms=9, zorder=6)
        self.est_dot, = a.plot([], [], "o", color=COLOR[self.variant], ms=6, zorder=7)
        self.est_arrow = a.annotate("", xy=(0, 0), xytext=(0, 0), zorder=7,
                                    arrowprops=dict(arrowstyle="-|>", color=COLOR[self.variant], lw=1.5))
        self.full_view = (-8, 54, -23, 31)
        a.set_xlim(*self.full_view[:2])
        a.set_ylim(*self.full_view[2:])
        a.plot([0, 10], [-21.5, -21.5], color=INK, lw=1.2)
        a.text(5, -21.0, "10 m", ha="center", va="bottom", fontsize=9, color=INK2)
        legend = [plt.Line2D([], [], color=COLOR[self.variant], lw=2, label="estimate, camera used"),
                  plt.Line2D([], [], color=LIGHT[self.variant], lw=2, label="estimate, FLS and IMU only"),
                  plt.Line2D([], [], marker="o", mfc="none", mec=INK, ls="", ms=8, label="true position"),
                  plt.Line2D([], [], color=ZONE_STRONG, lw=6, label="turbid zone"),
                  plt.Line2D([], [], color=SMOOTH, lw=6, alpha=0.35, label="smooth stretch"),
                  plt.Line2D([], [], marker=".", color="#56B4E9", ls="", label="newest FLS scan")]
        a.legend(handles=legend, loc="lower left", bbox_to_anchor=(0.0, 0.07), frameon=False, fontsize=9)
        self.place = a.text(0.01, 0.99, "", transform=a.transAxes, ha="left", va="top", fontsize=12,
                            fontweight="bold")
        self.error_text = a.text(0.01, 0.93, "", transform=a.transAxes, ha="left", va="top", fontsize=11, color=INK)

        # timeline: error and health
        a = self.ax_err
        for p0, p1 in rt["turbid"].values():
            a.axvspan(p0, p1, color=ZONE, lw=0)
        for p0, p1 in rt["stretch"]:
            a.axvspan(p0, p1, color=SMOOTH, alpha=0.2, lw=0)
        a.plot(self.t, self.err, color=COLOR[self.variant], lw=1)
        a.set_ylabel("error [m]")
        a.set_xlim(0, self.t_end)
        a.set_ylim(0, max(4.0, 1.1 * float(np.percentile(self.err, 99.5))))
        a.tick_params(labelbottom=False)
        self.cursor_err = a.axvline(0, color=INK, lw=1)
        a = self.ax_hl
        strip = np.zeros((2, len(self.t), 3))
        strip[0] = matplotlib.colors.to_rgba_array([CAMERA_STATE[k][1] for k in self.cam])[:, :3]
        strip[1] = matplotlib.colors.to_rgba_array([FLS_STATE[k][1] for k in self.fls])[:, :3]
        a.imshow(strip, aspect="auto", extent=(self.t[0], self.t[-1], 1.5, -0.5), interpolation="nearest")
        a.set_yticks([0, 1], ["camera", "FLS"])
        a.set_xlabel("time [s]")
        a.spines["left"].set_visible(False)
        self.cursor_hl = a.axvline(0, color=INK, lw=1.5)

        fig.canvas.mpl_connect("key_press_event", self._key)
        fig.canvas.mpl_connect("button_press_event", self._click)

    # ------------------------------------------------------------------ one moment
    def draw(self, now):
        self.now = now = float(np.clip(now, 0, self.t_end))
        i = int(np.clip(np.searchsorted(self.t, now, side="right") - 1, 0, len(self.t) - 1))
        rt, gt = self.rt, self.gt
        lap = "lap 1" if now <= rt["lap1_end"] else ("lap 2" if now >= rt["lap2_start"] else "between the laps")
        self.title.set_text(f"t = {now:6.1f} s   {lap}   ×{self.speed:g}" + ("   (paused)" if self.paused else ""))
        place, color = place_of(now, rt)
        self.place.set_text(place)
        self.place.set_color(color if color != INK2 else INK)
        self.error_text.set_text(f"error of the real-time estimate: {self.err[i]:.2f} m")

        if self.frames.ok:
            self.im_cam.set_data(self.frames.camera(now))
            img = self.frames.fls(now)
            row, col, inside, _ = self.lookup
            self.im_fls.set_data(np.where(inside, img[row, col], np.nan))
        k = int(np.searchsorted(self.cfar_t, now, side="right") - 1)
        pts = self.cfar[k] if (k >= 0 and self.show_cfar) else np.zeros((0, 2))
        self.cfar_dots.set_data(pts[:, 0], pts[:, 1])

        text, col = CAMERA_STATE[int(self.cam[i])]
        self.cam_box.set_text(text)
        self.cam_box.get_bbox_patch().set_facecolor(col)
        text, col = FLS_STATE[int(self.fls[i])]
        self.fls_box.set_text(text)
        self.fls_box.get_bbox_patch().set_facecolor(col)

        self.track.set_segments(self.segments[:i])
        self.track.set_color(self.seg_colors[:i])
        x, y, yaw = self.xy[i, 0], self.xy[i, 1], self.yaw[i]
        self.est_dot.set_data([x], [y])
        self.est_arrow.xy = (x + 1.8 * np.cos(yaw), y + 1.8 * np.sin(yaw))
        self.est_arrow.set_position((x, y))
        p = C.truth_xy(gt, np.array([now]))[0]
        self.truth_dot.set_data([p[0]], [p[1]])
        j = int(np.searchsorted(self.scan_t, now, side="right") - 1)
        if j >= 0 and len(self.scans[j]):
            R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
            s = self.scans[j] @ R.T + self.xy[i]
            self.scan_dots.set_data(s[:, 0], s[:, 1])
        if self.follow:
            self.ax_map.set_xlim(x - 12, x + 12)
            self.ax_map.set_ylim(y - 8, y + 8)
        else:
            self.ax_map.set_xlim(*self.full_view[:2])
            self.ax_map.set_ylim(*self.full_view[2:])

        self.cursor_err.set_xdata([now, now])
        self.cursor_hl.set_xdata([now, now])

    # ------------------------------------------------------------------ interaction
    def _key(self, e):
        if e.key == " ":
            self.paused = not self.paused
        elif e.key == "right":
            self.now += 10
        elif e.key == "left":
            self.now -= 10
        elif e.key == "up":
            self.speed = min(self.speed * 2, 80)
        elif e.key == "down":
            self.speed = max(self.speed / 2, 0.5)
        elif e.key == "z":
            self.follow = not self.follow
        elif e.key == "c":
            self.show_cfar = not self.show_cfar
        self.draw(self.now)
        self.fig.canvas.draw_idle()

    def _click(self, e):
        if e.inaxes in (self.ax_err, self.ax_hl) and e.xdata is not None:
            self.draw(e.xdata)
            self.fig.canvas.draw_idle()


def main():
    rep = Replay(args.seed, args.variant)
    rep.speed = args.speed
    end = min(args.end or rep.t_end, rep.t_end)
    step_s = 0.1                                  # wall-clock seconds per frame

    if args.frames:
        C.OUT.mkdir(exist_ok=True)
        for t in args.frames:
            rep.draw(t)
            path = C.OUT / f"replay_{args.variant}_seed{args.seed}_t{t:06.1f}.png"
            rep.fig.savefig(path, dpi=100)
            print("wrote", path)
        return

    if args.save:
        times = np.arange(args.start, end, args.speed * step_s)
        anim = animation.FuncAnimation(rep.fig, rep.draw, frames=times, interval=1000 * step_s)
        writer = (animation.PillowWriter(fps=1 / step_s) if args.save.suffix == ".gif"
                  else animation.FFMpegWriter(fps=1 / step_s, bitrate=4000))
        args.save.parent.mkdir(parents=True, exist_ok=True)
        anim.save(args.save, writer=writer, dpi=100,
                  progress_callback=lambda k, n: print(f"\r{k + 1}/{n} frames", end="", file=sys.stderr))
        print("\nwrote", args.save)
        return

    rep.now = args.start

    def tick(_):
        if not rep.paused:
            rep.now = min(rep.now + rep.speed * step_s, end)
        rep.draw(rep.now)

    rep._anim = animation.FuncAnimation(rep.fig, tick, interval=1000 * step_s, cache_frame_data=False)
    plt.show()


if __name__ == "__main__":
    main()
