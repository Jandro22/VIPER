"""Convert local OSM geometry to the VMAP viewer's compact feature records."""

import math

import numpy as np
import osmium
from shapely import wkb
from shapely.geometry import LineString, box
from shapely.ops import transform


# The map holds civilian scenery only: features tagged as military are left out.
MILITARY = {"military", "bunker", "barracks"}


def is_military(tags):
    return bool(tags.get("military")) or tags.get("landuse") == "military" or tags.get("building") in MILITARY


def load_osm(path, project, heights, origin, cell, overture=None):
    extent = (len(heights) - 1) * cell
    if extent > 65535:
        raise ValueError("OSM feature coordinates require a grid span of 65,535 m or less")
    bounds = box(origin, origin, origin + extent, origin + extent)
    buildings, roads = [], []
    factory = osmium.geom.WKBFactory()

    def metres(value, default):
        try:
            number = float(value.lower().removesuffix("m").strip() if isinstance(value, str) else value)
        except (TypeError, ValueError):
            return default
        return number if math.isfinite(number) else default

    def quantize(value, upper=65535, lower=0):
        return min(upper, max(lower, round(value)))

    def add_building(geometry, kind, levels, height):
        rect = transform(project, geometry).minimum_rotated_rectangle
        if rect.geom_type != "Polygon":
            return
        centre = rect.centroid
        if not bounds.covers(centre):
            return
        a, b, c = list(rect.exterior.coords)[:3]
        width, length = math.dist(a, b), math.dist(b, c)
        if min(width, length) < 2 or width * length < 16:
            return
        north, east = centre.y - origin, centre.x - origin
        i, j = round(north / cell), round(east / cell)
        yaw = round(math.atan2(b[0] - a[0], b[1] - a[1]) * (256 / math.tau)) % 256
        if kind in {"industrial", "warehouse", "barn", "farm_auxiliary", "agricultural"}:
            style, default = 2, 6
        elif kind == "hangar":
            style, default = 3, 9
        elif kind in {"commercial", "retail", "office", "apartments", "civic"}:
            style, default = 0, 9
        else:
            style, default = 1, 5
        height = metres(height, metres(levels, default / 3) * 3)
        buildings.append((quantize(north), quantize(east), quantize(width / 2, lower=1),
                          quantize(length / 2, lower=1), quantize(heights[i, j]), yaw,
                          quantize(height, 255, 1), style))

    if overture:
        import geopandas as gpd

        columns = ["geometry", "class", "subtype", "num_floors", "height"]
        frame = gpd.read_parquet(overture, columns=columns)
        if frame.crs is None:
            raise ValueError("Overture GeoParquet is missing a coordinate reference system")
        frame = frame.to_crs("EPSG:4326")
        for geometry, kind, subtype, floors, height in frame[columns].itertuples(index=False, name=None):
            if subtype == "military" or kind in MILITARY:
                continue
            if geometry is not None and not geometry.is_empty:
                add_building(geometry, kind if isinstance(kind, str) else subtype, floors, height)
        if not buildings:
            raise ValueError("Overture GeoParquet has no usable buildings in the map extent")

    class Features(osmium.SimpleHandler):
        def way(self, way):
            tags = way.tags
            if is_military(tags):
                return
            highway = tags.get("highway", "").removesuffix("_link")
            if tags.get("aeroway") == "runway" and tags.get("area") != "yes":
                road_class, width = 8, 28
            elif highway in {"motorway", "trunk", "primary"}:
                road_class, width = 6, 8
            elif highway in {"secondary", "tertiary", "unclassified", "residential"}:
                road_class, width = 7, 5
            else:
                return
            points = [(node.lon, node.lat) for node in way.nodes if node.location.valid()]
            if len(points) < 2 or len(points) != len(way.nodes):
                return
            line = transform(project, LineString(points)).simplify(2).intersection(bounds)
            segments = line.geoms if hasattr(line, "geoms") else (line,)
            width = quantize(metres(tags.get("width"), width), 255, 1)
            bridge = int(tags.get("bridge", "no") not in {"no", "false", "0"})
            for segment in segments:
                if segment.geom_type != "LineString":
                    continue
                points = [(quantize(north - origin), quantize(east - origin))
                          for east, north in segment.coords]
                roads.extend((*start, *end, width, road_class, bridge)
                             for start, end in zip(points, points[1:]) if start != end)

        def area(self, area):
            if is_military(area.tags):
                return
            if area.tags.get("aeroway") == "apron":
                apron = transform(project, wkb.loads(factory.create_multipolygon(area), hex=True))
                xmin, ymin, xmax, ymax = apron.bounds
                for i in range(math.ceil((max(ymin, origin) - origin) / 10),
                               math.floor((min(ymax, origin + extent) - origin) / 10) + 1):
                    north = origin + 10 * i
                    cross = apron.intersection(LineString([(max(xmin, origin), north),
                                                           (min(xmax, origin + extent), north)]))
                    for segment in cross.geoms if hasattr(cross, "geoms") else (cross,):
                        if segment.geom_type == "LineString" and segment.length >= 2:
                            start, end = (quantize(point[0] - origin) for point in
                                          (segment.coords[0], segment.coords[-1]))
                            roads.append((10*i, start, 10*i, end, 10, 8, 2))
                return
            if overture:
                return
            kind = area.tags.get("building")
            if not kind or kind == "no":
                return
            try:
                geometry = wkb.loads(factory.create_multipolygon(area), hex=True)
            except osmium.InvalidLocationError:
                return
            add_building(geometry, kind, area.tags.get("building:levels"), area.tags.get("height"))

    Features().apply_file(path, locations=True)
    return np.asarray(buildings, dtype=np.uint16), np.asarray(roads, dtype=np.uint16)
