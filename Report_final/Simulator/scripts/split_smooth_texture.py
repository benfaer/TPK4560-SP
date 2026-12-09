#!/usr/bin/env python3
"""Split the mud-textured main tunnel of Cave Hall (data/tunnel.bin) into the smooth, self-similar stretch
(data/smooth.bin) and the rest (data/tunnel_rest.bin), so a scene can give the smooth stretch another texture
(05.12.2026). The geometry is not changed, only which faces belong to which part: the FLS, which sees ranges and
normals and not the texture, gives the same echoes. data/tunnel.bin is left as it is (the other scenes use it).

    python3 sim/cave/split_smooth_texture.py [SimEnvGoDot]

Smooth stretch: faces whose centre has world x in [CLEAN[0] - 1.5, 35.5] m, i.e. the self-similar stretch
x 22.5-33.5 (hall_geometry.CLEAN) with the 1.5 m blend at its west end, up to the east end of the tunnel part.
"""
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CLEAN = (22.5, 33.5)                    # as hall_geometry.CLEAN (not imported: that needs scikit-image)
X0, X1 = CLEAN[0] - 1.5, 35.5


def read_bin(p):
    b = Path(p).read_bytes()
    nv, ni = struct.unpack("<ii", b[:8])
    o = 8
    V = np.frombuffer(b, "<f4", nv * 3, o).reshape(-1, 3); o += nv * 12
    N = np.frombuffer(b, "<f4", nv * 3, o).reshape(-1, 3); o += nv * 12
    UV = np.frombuffer(b, "<f4", nv * 2, o).reshape(-1, 2); o += nv * 8
    F = np.frombuffer(b, "<i4", ni, o).reshape(-1, 3)
    return V, N, UV, F


def write_part(p, V, N, UV, F):
    used = np.unique(F)
    remap = -np.ones(len(V), np.int64)
    remap[used] = np.arange(len(used))
    Fp = remap[F]
    with open(p, "wb") as f:
        f.write(struct.pack("<ii", len(used), Fp.size))
        f.write(V[used].astype("<f4").tobytes())
        f.write(N[used].astype("<f4").tobytes())
        f.write(UV[used].astype("<f4").tobytes())
        f.write(Fp.astype("<i4").tobytes())
    return len(used), len(Fp)


def main():
    godot = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[1] / "SimEnvGoDot"
    d = godot / "Tests" / "Cave Hall" / "data"
    V, N, UV, F = read_bin(d / "tunnel.bin")
    xc = V[F][:, :, 0].mean(1)                     # Godot x = world x (godot_spline.M_WG)
    sm = (xc >= X0) & (xc <= X1)
    a = write_part(d / "smooth.bin", V, N, UV, F[sm])
    b = write_part(d / "tunnel_rest.bin", V, N, UV, F[~sm])
    print(f"smooth.bin: {a[0]} vertices, {a[1]} faces;  tunnel_rest.bin: {b[0]} vertices, {b[1]} faces "
          f"(of {len(F)} faces in tunnel.bin)")


if __name__ == "__main__":
    main()
