"""build_vmap.py - turn an open elevation model into a .vmap terrain file for the simulator.

The DEM (geographic lat/lon, e.g. a Copernicus GLO-30 tile) is resampled bilinearly onto a square local metric grid in a
transverse Mercator projection centred on the area: x north, y east, the centre at (0, 0), which is the simulator's NED
frame.  Sea and anything at or below 0.5 m becomes 0 m (sea level); the simulator returns the grid's edge value beyond
it, so the world outside the box is open sea.

  python tools/build_vmap.py build/dem/cop30_N54_W005.tif core/data/isle_of_man.vmap --lat 54.235 --lon -4.53 --size-km 54 --cell 40
      --name "Isle of Man" --source "Copernicus GLO-30 DEM tile N54 W005"
      --worldcover build/dem/worldcover_N54W006.tif --osm build/dem/isle-of-man-latest.osm.pbf

The optional OSM input requires osmium and shapely. Omit both feature inputs to write v1.

.vmap layout (little endian): "VMAP", u32 version, u32 n, f32 cell_m, f32 x0, f32 y0 (NED of grid cell [0][0]),
f64 lat0, f64 lon0, f32 metres per height unit, char name[64], char source[128], then n*n u16 heights, row = x (north),
column = y (east): the layout of ViperWorld.heightmap. Version 2 appends n*n packed surface bytes in the same orientation,
two u32 record counts (buildings, roads), then building and road records with no alignment padding.  With --osm the file is
version 3: the tactical sections of tools/vmap_tactical.py follow (road graph, water crossings, named sites).  That script
also adds them to an existing version 2 file without touching its payload."""
import argparse
import struct

import numpy as np
import rasterio
from pyproj import Transformer
from pyproj.enums import TransformDirection
from scipy.ndimage import map_coordinates

UNIT_M = 0.1                       # height resolution: 0.1 m per unit, up to 6553 m
BUILDING_RECORD = struct.Struct("<5H3B")  # cx, cy, half_x, half_y, base_z, yaw, height, style
ROAD_RECORD = struct.Struct("<4H3B")      # x0, y0, x1, y1, width, class, flags


def pack_feature_layers(surface, dem_shape, buildings=(), roads=()):
    """Serialize aligned feature layers. Vector lengths are in metres, yaw is in 1/256 turns."""
    surface = np.asarray(surface)
    if (surface.shape != dem_shape or surface.dtype != np.uint8
            or np.any((surface & 15) > 9)):
        raise ValueError("expected a DEM-aligned uint8 surface grid with class codes 0–9")
    return (surface.tobytes(order="C") + struct.pack("<II", len(buildings), len(roads))
            + b"".join(BUILDING_RECORD.pack(*record) for record in buildings)
            + b"".join(ROAD_RECORD.pack(*record) for record in roads))


def worldcover_surface(path, lon, lat, height):
    """Sample ESA WorldCover classes at the DEM grid points."""
    with rasterio.open(path) as raster:
        if raster.crs is None or raster.crs.to_epsg() != 4326:
            raise ValueError("WorldCover tile must use EPSG:4326")
        col, row = ~raster.transform * (lon, lat)
        col = np.floor(col).astype(np.int32)
        row = np.floor(row).astype(np.int32)
        inside = (col >= 0) & (col < raster.width) & (row >= 0) & (row < raster.height)
        codes = np.zeros(height.shape, dtype=np.uint8)
        if np.any(inside):
            left, right = col[inside].min(), col[inside].max()
            top, bottom = row[inside].min(), row[inside].max()
            window = rasterio.windows.Window(left, top, right - left + 1, bottom - top + 1)
            tile = raster.read(1, window=window)
            codes[inside] = tile[row[inside] - top, col[inside] - left]

    surface = np.where(height > 0, 3, 0).astype(np.uint8)
    surface[np.isin(codes, [20, 90, 100])] = 2
    surface[np.isin(codes, [30, 40])] = 3
    # WorldCover groups upland grass and heath with pasture. Separate the
    # higher open ground without changing cells explicitly mapped as crops.
    surface[(codes == 30) & (height >= 320.0)] = 2
    surface[np.isin(codes, [10, 95])] = 4 | (7 << 4)
    surface[codes == 50] = 5
    surface[np.isin(codes, [60, 70])] = 1
    surface[(codes == 80) & (height > 0)] = 9
    return surface


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dem"); ap.add_argument("out")
    ap.add_argument("--lat", type=float, required=True); ap.add_argument("--lon", type=float, required=True)
    ap.add_argument("--size-km", type=float, default=54.0); ap.add_argument("--cell", type=float, default=40.0)
    ap.add_argument("--name", default="terrain")
    ap.add_argument("--source", default="Copernicus GLO-30 DEM")
    layers_args = ap.add_mutually_exclusive_group()
    layers_args.add_argument("--features", help="DEM-aligned NPZ with surface and optional buildings and roads arrays")
    layers_args.add_argument("--worldcover", help="ESA WorldCover 2021 v200 GeoTIFF for the v2 surface")
    ap.add_argument("--osm", help="local Geofabrik OSM PBF for viewer buildings, roads and runways")
    ap.add_argument("--overture", help="local Overture building GeoParquet to use for building footprints")
    a = ap.parse_args()
    if a.osm and not a.worldcover:
        ap.error("--osm requires --worldcover")
    if a.overture and not a.osm:
        ap.error("--overture requires --osm for roads and runways")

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
    features, tactical = None, b""
    if a.features:
        with np.load(a.features, allow_pickle=False) as layers:
            features = pack_feature_layers(layers["surface"], q.shape,
                                           layers.get("buildings", ()), layers.get("roads", ()))
    elif a.worldcover:
        surface = worldcover_surface(a.worldcover, lon, lat, h)
        buildings, roads = (), ()
        if a.osm:
            from vmap_osm import load_osm

            def project(lon, lat):
                return tm.transform(lon, lat, direction=TransformDirection.INVERSE)

            buildings, roads = load_osm(a.osm, project, h, -half, a.cell, a.overture)
            print(f"packed {len(buildings):,} buildings and {len(roads):,} road/runway segments")
            from vmap_tactical import load_tactical

            def from_origin(lon, lat):
                east, north = project(lon, lat)
                return north + half, east + half

            tactical, counts = load_tactical(a.osm, from_origin, surface, a.cell)
            print("tactical layers: " + ", ".join(f"{v:,} {k}" for k, v in counts.items()))
        features = pack_feature_layers(surface, q.shape, buildings, roads)
    with open(a.out, "wb") as f:
        f.write(b"VMAP")
        f.write(struct.pack("<IIfffddf", 3 if tactical else 2 if features is not None else 1,
                            n, a.cell, -half, -half, a.lat, a.lon, UNIT_M))
        f.write(a.name.encode()[:63].ljust(64, b"\0"))
        f.write(a.source.encode()[:127].ljust(128, b"\0"))
        f.write(q.tobytes())
        if features is not None:
            f.write(features)
            f.write(tactical)
    land = h > 0
    print(f"wrote {a.out}: {n} x {n} cells of {a.cell:g} m ({a.size_km:g} km square), {q.nbytes / 1e6:.1f} MB of heights")
    print(f"  highest {h.max():.0f} m at ({N[np.unravel_index(h.argmax(), h.shape)] / 1000:+.1f} km N, "
          f"{E[np.unravel_index(h.argmax(), h.shape)] / 1000:+.1f} km E); land {land.mean():.0%} of the box; "
          f"land spans {N[land].min() / 1000:+.1f}..{N[land].max() / 1000:+.1f} km N, {E[land].min() / 1000:+.1f}..{E[land].max() / 1000:+.1f} km E")
    edge = np.concatenate([h[0], h[-1], h[:, 0], h[:, -1]])
    print(f"  box edge: {np.mean(edge == 0):.0%} sea (the world beyond the box repeats the edge)")


if __name__ == "__main__":
    main()
