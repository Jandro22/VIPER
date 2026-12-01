"""vmap_tactical.py - the tactical layers of a version 3 .vmap from a local OpenStreetMap extract: a connected road graph with
bridges and fords, the places where water is a barrier and where a road crosses it, and named sites (airfields, runways,
harbours, towns, villages, road junctions).  Features tagged as military are left out.

Upgrading keeps the version 2 payload byte for byte (heights, surface classes, buildings, road segments) and appends:

  python tools/vmap_tactical.py core/data/isle_of_man.vmap build/dem/isle-of-man-latest.osm.pbf core/data/isle_of_man.vmap

Needs osmium, shapely, pyproj and numpy.  The layout of the appended sections is in core/include/viper_vmap.h; each is
tag[4], u32 bytes, records.  Coordinates are whole metres north (x) and east (y) of grid cell [0][0]."""
import argparse
import math
import struct
from collections import Counter

import numpy as np
import osmium
from pyproj import Transformer
from pyproj.enums import TransformDirection
from shapely.geometry import LineString, Point
from shapely.strtree import STRtree

from vmap_osm import is_military

HEADER = 4 + 4 + 4 + 4 + 4 + 4 + 8 + 8 + 4 + 64 + 128
NODE = struct.Struct("<2H")                      # x, y
EDGE = struct.Struct("<3I3H4B")                  # a, b, first point, points, length m, bridge, class, speed class, flags, 0
WATER = struct.Struct("<I2BH")                   # cell (row * n + column), flags, 0, bridge
SITE = struct.Struct("<2H2B3H28s")               # x, y, kind, flags, heading deg, length m, width m, name
NO_BRIDGE = 0xFFFF
# viper_vmap.h
PRIMARY, SECONDARY, TRACK = 0, 1, 2              # road class
FAST, MEDIUM, SLOW, ROUGH = 0, 1, 2, 3           # speed class
EDGE_BRIDGE, EDGE_FORD = 1, 2
RIVER, STREAM, CANAL, FORD, CROSSING = 1, 2, 4, 8, 16
AIRFIELD, RUNWAY, PORT, TOWN, VILLAGE, JUNCTION = 1, 2, 3, 4, 5, 6
DISUSED, UNPAVED = 1, 2

ROADS = {"motorway": (PRIMARY, FAST), "trunk": (PRIMARY, FAST), "primary": (PRIMARY, FAST),
         "secondary": (SECONDARY, MEDIUM), "tertiary": (SECONDARY, MEDIUM),
         "unclassified": (SECONDARY, SLOW), "residential": (SECONDARY, SLOW), "living_street": (SECONDARY, SLOW),
         "road": (SECONDARY, SLOW), "service": (TRACK, SLOW), "track": (TRACK, ROUGH)}
WATERWAYS = {"river": RIVER, "stream": STREAM, "canal": CANAL}


def tagged(tags, key):
    return tags.get(key, "no") not in {"no", "false", "0", ""}


def road_kind(tags):
    """(class, speed class) of a drivable way, or None"""
    highway = tags.get("highway", "").removesuffix("_link")
    if highway not in ROADS or tags.get("area") == "yes" or is_military(tags):
        return None
    if highway == "service" and tags.get("service") in {"driveway", "parking_aisle", "drive-through"}:
        return None
    return ROADS[highway]


class Collect(osmium.SimpleHandler):
    def __init__(self, place):
        super().__init__()
        self.place = place                       # (lon, lat) -> (north, east) metres from grid cell [0][0], or None
        self.roads, self.water, self.fords, self.points, self.ways = [], [], [], [], []

    def node(self, n):
        if not len(n.tags):
            return
        tags = dict(n.tags)
        if is_military(tags):
            return
        at = self.place(n.location.lon, n.location.lat)
        if at is None:
            return
        if tagged(tags, "ford"):
            self.fords.append((n.id, at))
        if tags.get("place") in {"city", "town", "village"} or tags.get("aeroway") == "aerodrome":
            self.points.append((tags, at))

    def way(self, w):
        tags = dict(w.tags)
        if is_military(tags):
            return
        wanted = ("highway" in tags or "waterway" in tags or "aeroway" in tags or "disused:aeroway" in tags
                  or "harbour" in tags or "seamark:type" in tags or tagged(tags, "ford"))
        if not wanted:
            return
        if not all(node.location.valid() for node in w.nodes) or len(w.nodes) < 2:
            return
        pts = [self.place(node.lon, node.lat) for node in w.nodes]
        if any(p is None for p in pts):
            return
        ids = [node.ref for node in w.nodes]
        kind = road_kind(tags)
        if kind:
            self.roads.append((ids, pts, kind, tagged(tags, "bridge"), tagged(tags, "ford")))
        water = WATERWAYS.get(tags.get("waterway", ""))
        if water and not tagged(tags, "tunnel"):
            self.water.append((pts, water))
        if tagged(tags, "ford") and not kind:
            self.fords.extend((i, p) for i, p in zip(ids, pts))
        self.ways.append((tags, pts))


def raster(points, cell, n):
    """the grid cells a polyline passes through, joined edge to edge (no diagonal gaps an 8-way mover could slip through)"""
    out = []

    def add(i, j):
        if 0 <= i < n and 0 <= j < n and (not out or out[-1] != (i, j)):
            out.append((i, j))

    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        steps = max(1, int(math.hypot(x1 - x0, y1 - y0) / (0.1 * cell)) + 1)
        for k in range(steps + 1):
            i = math.floor((x0 + (x1 - x0) * k / steps) / cell + 0.5)
            j = math.floor((y0 + (y1 - y0) * k / steps) / cell + 0.5)
            if out and abs(i - out[-1][0]) == 1 and abs(j - out[-1][1]) == 1:
                add(i, out[-1][1])
            add(i, j)
    return out


def length_of(points):
    return sum(math.dist(a, b) for a, b in zip(points, points[1:]))


def build_graph(roads):
    """-> nodes [(x, y)], edges [(a, b, points, class, speed, flags)]; a node is a way end or a point two ways share"""
    uses = Counter()
    for ids, *_ in roads:
        uses.update(ids)
        uses[ids[0]] += 1
        uses[ids[-1]] += 1
    nodes, index, edges = [], {}, []

    def node(osm_id, at):
        if osm_id not in index:
            index[osm_id] = len(nodes)
            nodes.append(at)
        return index[osm_id]

    for ids, pts, (road_class, speed), bridge, ford in roads:
        start = 0
        for k in range(1, len(ids)):
            if k < len(ids) - 1 and uses[ids[k]] < 2:
                continue
            a, b = node(ids[start], pts[start]), node(ids[k], pts[k])
            piece = pts[start:k + 1]
            if a != b or length_of(piece) > 1.0:
                flags = (EDGE_BRIDGE if bridge else 0) | (EDGE_FORD if ford else 0)
                edges.append([a, b, piece, road_class, speed, flags, ids[start:k + 1]])
            start = k
    return nodes, edges


def number_bridges(edges):
    """connected bridge edges are one bridge; -> per edge its bridge number or NO_BRIDGE, and the count"""
    parent = {}

    def find(i):
        while parent.setdefault(i, i) != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b, _, _, _, flags, _ in edges:
        if flags & EDGE_BRIDGE:
            parent[find(a)] = find(b)
    number, out = {}, []
    for a, _, _, _, _, flags, _ in edges:
        out.append(number.setdefault(find(a), len(number)) if flags & EDGE_BRIDGE else NO_BRIDGE)
    return out, len(number)


def water_layer(surface, edges, bridge_of, water, fords, cell, n):
    """{cell index: [flags, bridge]} for water barriers, road crossings over water and fords"""
    layer = {}
    for pts, kind in water:
        for i, j in raster(pts, cell, n):
            layer.setdefault(i * n + j, [0, NO_BRIDGE])[0] |= kind
    barrier = {k for k in layer}
    barrier.update(np.nonzero(np.isin(surface.ravel() & 15, [0, 9]))[0].tolist())
    lines = [LineString(pts) for pts, _ in water]
    tree = STRtree(lines)
    crossings = {}                                               # cell -> set of bridge numbers (NO_BRIDGE: a culvert)
    for e, (a, b, pts, *_rest) in enumerate(edges):
        road = LineString(pts)
        meets = []
        for k in tree.query(road, predicate="intersects"):
            cut = road.intersection(lines[k])
            meets.extend(g.representative_point() for g in getattr(cut, "geoms", [cut]))
        for i, j in raster(pts, cell, n):
            at = i * n + j
            if at not in barrier:
                continue
            near = any(math.hypot(m.x - i * cell, m.y - j * cell) <= 1.75 * cell for m in meets)
            # a bridge carries the road over any water under it; another road only where it meets a waterway or open water
            if bridge_of[e] != NO_BRIDGE or near or (surface[i, j] & 15) in (0, 9):
                crossings.setdefault(at, set()).add(bridge_of[e])
    for at, who in crossings.items():
        entry = layer.setdefault(at, [0, NO_BRIDGE])
        entry[0] |= CROSSING
        entry[1] = NO_BRIDGE if NO_BRIDGE in who else min(who)   # a way across that is no bridge cannot be brought down
    for _, (x, y) in fords:
        i, j = math.floor(x / cell + 0.5), math.floor(y / cell + 0.5)
        for di, dj in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
            at = (i + di) * n + (j + dj)
            if at in layer:
                layer[at][0] |= FORD
    return layer


def find_sites(col, nodes, edges):
    """[(x, y, kind, flags, heading deg, length m, width m, name)]"""
    sites = []
    centre = lambda pts: (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))
    places, seen = [], set()
    for tags, at in col.points:
        name = tags.get("name")
        if tags.get("place") in {"city", "town", "village"} and name and name not in seen:
            seen.add(name)
            kind = VILLAGE if tags["place"] == "village" else TOWN
            places.append((at, name))
            sites.append((*at, kind, 0, 0, 0, 0, name))

    def ends(pts):
        return max(((a, b) for a in pts for b in pts), key=lambda ab: math.dist(*ab))

    def heading_of(pts):
        (x0, y0), (x1, y1) = ends(pts)
        return math.degrees(math.atan2(y1 - y0, x1 - x0)) % 180.0

    def runway(pts, tags, disused):
        (x0, y0), (x1, y1) = ends(pts)
        paved = tags.get("surface", "asphalt") not in {"grass", "ground", "earth", "dirt", "gravel"}
        width = tags.get("width", "0")
        width = int(float(width)) if width.replace(".", "", 1).isdigit() else 0
        flags = (DISUSED if disused else 0) | (0 if paved else UNPAVED)
        return (*centre([(x0, y0), (x1, y1)]), flags, round(heading_of(pts)) % 180, round(math.dist((x0, y0), (x1, y1))), width)

    # a runway drawn in pieces (displaced thresholds are ways of their own) is one strip: join pieces end to end in line
    pieces = []
    for tags, pts in col.ways:
        disused = tags.get("disused:aeroway") == "runway"
        if tags.get("aeroway") == "runway" or disused:
            pieces.append([list(pts), tags, disused])
    pieces.sort(key=lambda p: p[1].get("runway") == "displaced_threshold")          # whole runways first, to keep their tags
    joined = True
    while joined:
        joined = False
        for i, (a, _, old) in enumerate(pieces):
            for j in range(i + 1, len(pieces)):
                b = pieces[j][0]
                turn = abs((heading_of(a) - heading_of(b) + 90.0) % 180.0 - 90.0)
                if old == pieces[j][2] and turn < 5.0 and any(math.dist(p, q) < 1.0 for p in ends(a) for q in ends(b)):
                    pieces[i][0] = a + b
                    del pieces[j]
                    joined = True
                    break
            if joined:
                break
    strips = [(runway(pts, tags, disused), tags) for pts, tags, disused in pieces]
    # the airfields the game names, anchored on their own map features
    anchors = []
    for tags, pts in col.ways:
        if tags.get("aeroway") == "aerodrome" and tags.get("icao") == "EGNS":
            anchors.append(("Ronaldsway", centre(pts), 0))
    for tags, at in col.points:
        if tags.get("name") == "Andreas Airfield":
            anchors.append(("Andreas", at, 0))
    old = [s for s, _ in strips if s[2] & DISUSED]
    village = next((at for at, name in places if name == "Jurby"), None)
    if old and village:
        mine = [s for s in old if math.dist((s[0], s[1]), village) < 4000.0]
        if mine:
            anchors.append(("Jurby", centre([(s[0], s[1]) for s in mine]), DISUSED))
    for name, at, flags in anchors:
        mine = sorted((s for s, _ in strips if math.dist((s[0], s[1]), at) < 1500.0 and s[4] >= 400), key=lambda s: -s[4])
        if not mine:
            continue
        x, y, f, heading, length, width = mine[0]
        sites.append((*at, AIRFIELD, flags | (f & UNPAVED), heading, length, width, name))
        for k, (x, y, f, heading, length, width) in enumerate(mine):
            sites.append((x, y, RUNWAY, f | (flags & DISUSED), heading, length, width, f"{name} runway {k + 1}"))
    harbours = {}
    for tags, pts in col.ways:
        name = tags.get("name", "")
        if (tags.get("harbour") == "yes" or tags.get("seamark:type") == "harbour") and name.endswith(" Harbour") \
                and "Inner" not in name:
            harbours.setdefault(name, centre(pts))
    sites.extend((*at, PORT, 0, 0, 0, 0, name) for name, at in sorted(harbours.items()))
    # major junctions: at least three arms of primary or through road, two or more of them primary, one per 1.5 km
    arms, primary = Counter(), Counter()
    for a, b, _, _, speed, _, _ in edges:
        if speed <= MEDIUM:
            arms[a] += 1
            arms[b] += 1
            if speed == FAST:
                primary[a] += 1
                primary[b] += 1
    chosen = []
    for node, count in sorted(arms.items(), key=lambda kv: (-kv[1], -primary[kv[0]], kv[0])):
        at = nodes[node]
        if count >= 3 and primary[node] >= 2 and all(math.dist(at, other) > 1500.0 for other in chosen):
            chosen.append(at)
            near = min(places, key=lambda p: math.dist(p[0], at))[1] if places else "road"
            sites.append((*at, JUNCTION, 0, 0, 0, 0, f"Junction near {near}"))
    return sites


def load_tactical(pbf, project, surface, cell):
    """project: (lon, lat) -> (north, east) metres from grid cell [0][0].  -> (sections as bytes, counts)"""
    n = surface.shape[0]
    extent = (n - 1) * cell

    def place(lon, lat):
        north, east = project(lon, lat)
        return (north, east) if 0.0 <= north <= extent and 0.0 <= east <= extent else None

    col = Collect(place)
    col.apply_file(pbf, locations=True)
    nodes, edges = build_graph(col.roads)
    if not nodes:
        raise ValueError("the extract has no drivable roads inside the map")
    bridge_of, bridges = number_bridges(edges)
    ford_ids = {i for i, _ in col.fords}
    for edge in edges:
        if ford_ids.intersection(edge[6]):
            edge[5] |= EDGE_FORD
    layer = water_layer(surface, edges, bridge_of, col.water, col.fords, cell, n)
    sites = find_sites(col, nodes, edges)

    q = lambda v: min(65535, max(0, round(v)))
    geometry, edge_records = [], []
    for e, (a, b, pts, road_class, speed, flags, _) in enumerate(edges):
        packed = [(q(x), q(y)) for x, y in pts]
        edge_records.append(EDGE.pack(a, b, len(geometry), len(packed), q(max(1.0, length_of(pts))), bridge_of[e],
                                      road_class, speed, flags, 0))
        geometry.extend(packed)
    sections = {
        b"NODE": b"".join(NODE.pack(q(x), q(y)) for x, y in nodes),
        b"EDGE": b"".join(edge_records),
        b"GEOM": b"".join(NODE.pack(*p) for p in geometry),
        b"WATR": b"".join(WATER.pack(at, f, 0, bridge) for at, (f, bridge) in sorted(layer.items())),
        b"SITE": b"".join(SITE.pack(q(x), q(y), kind, flags, heading, q(length), q(width), name.encode()[:27])
                          for x, y, kind, flags, heading, length, width, name in sites),
    }
    counts = {"nodes": len(nodes), "edges": len(edges), "bridges": bridges, "water cells": len(layer),
              "crossing cells": sum(1 for f, _ in layer.values() if f & CROSSING), "fords": len(ford_ids), "sites": len(sites)}
    return b"".join(tag + struct.pack("<I", len(body)) + body for tag, body in sections.items()), counts


def read_v2(path):
    """-> (the version 2 payload of a v2 or v3 file, with the header; grid size, cell, origin, centre; surface [n, n])"""
    data = open(path, "rb").read()
    if data[:4] != b"VMAP":
        raise SystemExit(f"{path}: not a .vmap file")
    version, n, cell, x0, _, lat0, lon0, _ = struct.unpack_from("<IIfffddf", data, 4)
    if version not in (2, 3):
        raise SystemExit(f"{path}: version {version}; the tactical layers need the surface classes of version 2")
    at = HEADER + 2 * n * n
    surface = np.frombuffer(data, np.uint8, n * n, at).reshape(n, n)
    buildings, roads = struct.unpack_from("<II", data, at + n * n)
    end = at + n * n + 8 + 13 * buildings + 11 * roads
    return data[:end], (n, cell, x0, lat0, lon0), surface


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("vmap"); ap.add_argument("osm"); ap.add_argument("out")
    a = ap.parse_args()
    base, (n, cell, origin, lat0, lon0), surface = read_v2(a.vmap)
    tm = Transformer.from_crs(f"+proj=tmerc +lat_0={lat0} +lon_0={lon0} +k=1 +x_0=0 +y_0=0 +ellps=WGS84 +units=m", "EPSG:4326",
                              always_xy=True)

    def project(lon, lat):
        east, north = tm.transform(lon, lat, direction=TransformDirection.INVERSE)
        return north - origin, east - origin

    sections, counts = load_tactical(a.osm, project, surface, cell)
    out = base[:4] + struct.pack("<I", 3) + base[8:] + sections
    with open(a.out, "wb") as f:
        f.write(out)
    print(f"wrote {a.out}: version 3, {len(out):,} bytes ({len(sections):,} of tactical layers); version 2 payload unchanged")
    print("  " + ", ".join(f"{v:,} {k}" for k, v in counts.items()))


if __name__ == "__main__":
    main()
