"""build_vmap.py - turn an open elevation model into a .vmap terrain file for the simulator.

The DEM (geographic lat/lon, e.g. a Copernicus GLO-30 tile) is resampled bilinearly onto a square local metric grid in a
transverse Mercator projection centred on the area: x north, y east, the centre at (0, 0), which is the simulator's NED
frame.  Sea and anything at or below 0.5 m becomes 0 m (sea level); the simulator returns the grid's edge value beyond
it, so the world outside the box is open sea.

  python tools/build_vmap.py build/dem/cop30_N54_W005.tif core/data/isle_of_man.vmap --lat 54.235 --lon -4.53 --size-km 54 --cell 40
      --name "Isle of Man"

.vmap layout (little endian): "VMAP", u32 version 1, u32 n, f32 cell_m, f32 x0, f32 y0 (NED of grid cell [0][0]),
f64 lat0, f64 lon0, f32 metres per height unit, char name[64], char source[128], then n*n u16 heights, row = x (north),
column = y (east): the layout of ViperWorld.heightmap."""
import argparse
import struct

import numpy as np
import rasterio
from pyproj import Transformer
from scipy.ndimage import map_coordinates

UNIT_M = 0.1                       # height resolution: 0.1 m per unit, up to 6553 m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dem"); ap.add_argument("out")
    ap.add_argument("--lat", type=float, required=True); ap.add_argument("--lon", type=float, required=True)
    ap.add_argument("--size-km", type=float, default=54.0); ap.add_argument("--cell", type=float, default=40.0)
    ap.add_argument("--name", default="terrain")
    ap.add_argument("--source", default="Copernicus GLO-30 DEM")
    a = ap.parse_args()

    n = int(round(a.size_km * 1000.0 / a.cell)) + 1
    half = 0.5 * (n - 1) * a.cell
    north = -half + np.arange(n) * a.cell                      # x
    east = -half + np.arange(n) * a.cell                       # y
    E, N = np.meshgrid(east, north)                             # [n (x), n (y)]
    tm = Transformer.from_crs(f"+proj=tmerc +lat_0={a.lat} +lon_0={a.lon} +k=1 +x_0=0 +y_0=0 +ellps=WGS84 +units=m", "EPSG:4326",
                              always_xy=True)
    lon, lat = tm.transform(E, N)
    with rasterio.open(a.dem) as r:
        if r.crs.to_epsg() != 4326:
            raise SystemExit("the DEM must be in geographic coordinates (EPSG:4326)")
        dem = r.read(1).astype(np.float64)
        inv = ~r.transform
        col, row = inv * (lon, lat)                             # fractional pixel coordinates (pixel corners)
        nodata = r.nodata
    if nodata is not None:
        dem[dem == nodata] = 0.0
    h = map_coordinates(dem, [row - 0.5, col - 0.5], order=1, mode="constant", cval=0.0)   # centres, bilinear
    h[h <= 0.5] = 0.0                                          # sea (and the odd sub-zero coastal cell) at sea level
    q = np.clip(np.round(h / UNIT_M), 0, 65535).astype("<u2")
    with open(a.out, "wb") as f:
        f.write(b"VMAP")
        f.write(struct.pack("<IIfffddf", 1, n, a.cell, -half, -half, a.lat, a.lon, UNIT_M))
        f.write(a.name.encode()[:63].ljust(64, b"\0"))
        f.write(a.source.encode()[:127].ljust(128, b"\0"))
        f.write(q.tobytes())
    land = h > 0
    print(f"wrote {a.out}: {n} x {n} cells of {a.cell:g} m ({a.size_km:g} km square), {q.nbytes / 1e6:.1f} MB of heights")
    print(f"  highest {h.max():.0f} m at ({N[np.unravel_index(h.argmax(), h.shape)] / 1000:+.1f} km N, "
          f"{E[np.unravel_index(h.argmax(), h.shape)] / 1000:+.1f} km E); land {land.mean():.0%} of the box; "
          f"land spans {N[land].min() / 1000:+.1f}..{N[land].max() / 1000:+.1f} km N, {E[land].min() / 1000:+.1f}..{E[land].max() / 1000:+.1f} km E")
    edge = np.concatenate([h[0], h[-1], h[:, 0], h[:, -1]])
    print(f"  box edge: {np.mean(edge == 0):.0%} sea (the world beyond the box repeats the edge)")


if __name__ == "__main__":
    main()
