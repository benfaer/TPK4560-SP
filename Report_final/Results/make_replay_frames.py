"""Pack the camera and FLS images of the run into data/replay_frames.npz, for replay_run.py.

    python make_replay_frames.py <run folder>

The run folder is the output of the simulator (see ../Simulator/README.md), about 2.3 GB. The replay only
needs a small copy of it, so this script keeps two frames per second of each sensor and makes them smaller:
the left camera image at 320 x 240 pixels as JPEG, and the FLS image at half the range resolution
(304 range cells x 256 beams) as PNG. Each new FLS cell is the brighter of the two it replaces, so the thin
echoes keep their strength. The result is about 25 MB and is already included in data/, so this
script is only needed to make it again. It needs Pillow, which matplotlib already depends on.
"""
import argparse
import csv
import io
from pathlib import Path

import numpy as np
from PIL import Image

import common as C

RATE = 2.0                       # frames per second kept of each sensor
CAMERA_SIZE = (320, 240)         # width, height
FLS_SIZE = (256, 304)            # beams, range cells (the logged image is 256 x 608)


def timestamps(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return [r["frame"] for r in rows], np.array([float(r["t_s"]) for r in rows])


def pick(times, rate):
    """Indices of the frames nearest to a grid of the given rate."""
    grid = np.arange(times[0], times[-1], 1.0 / rate)
    return np.unique(np.clip(np.searchsorted(times, grid), 0, len(times) - 1))


def encode(path, size, gray, quality):
    im = Image.open(path)
    b = io.BytesIO()
    if gray:                                     # FLS: keep the brighter of each pair of range cells
        a = np.asarray(im.convert("L"))
        a = a[: 2 * size[1]].reshape(size[1], 2, -1).max(axis=1)
        Image.fromarray(a).save(b, "PNG", optimize=True)
    else:
        im.convert("RGB").resize(size, Image.BILINEAR).save(b, "JPEG", quality=quality)
    return b.getvalue()


def pack(folder, pattern, size, gray, quality):
    names, t = timestamps(folder / pattern.format("timestamps", ext="csv"))
    keep = pick(t, RATE)
    blobs = [encode(folder / pattern.format(names[i], ext=folder_ext(folder)), size, gray, quality) for i in keep]
    offsets = np.cumsum([0] + [len(b) for b in blobs])
    return t[keep], np.frombuffer(b"".join(blobs), np.uint8), offsets


def folder_ext(folder):
    return "png" if folder.name == "FLS images" else "jpg"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path, help="the run folder of the simulator")
    args = ap.parse_args()
    cam_t, cam_bytes, cam_off = pack(args.run / "camera", "camera_sensor_{}.{ext}", CAMERA_SIZE, False, 70)
    fls_t, fls_bytes, fls_off = pack(args.run / "FLS images", "Fls_{}.{ext}", FLS_SIZE, True, 85)
    out = C.DATA / "replay_frames.npz"
    np.savez(out, cam_t=cam_t, cam_bytes=cam_bytes, cam_offsets=cam_off,
             fls_t=fls_t, fls_bytes=fls_bytes, fls_offsets=fls_off)
    print(f"wrote {out}: {len(cam_t)} camera and {len(fls_t)} FLS frames, {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
