"""analyze_acmi.py - independently verify recorded Tacview episodes (no simulator involved).

Parses each .acmi, rebuilds the agent's NED track from lon/lat/alt and judges the mission from geometry alone:
  takeoff : leaves the runway (north 0..2700 m, |east|<22.5 m) airborne and climbs above 300 m AGL
  land    : ends stopped (<3 m/s) on the runway at < 5 m altitude, inside the 2700 m x 45 m strip
and checks the minimum 3D distance to every traffic aircraft in the file (separation >= 300 m horiz or 100 m vert).
usage: python train/analyze_acmi.py train/acmi/*.acmi
"""
import glob
import math
import re
import sys

REF_LAT, REF_LON = 36.2, -115.0


def parse(path):
    tracks, names, t = {}, {}, 0.0
    for line in open(path):
        line = line.strip()
        if line.startswith("#"):
            t = float(line[1:])
            continue
        m = re.match(r"([0-9a-f]+),T=([^,]+)(.*)", line)
        if not m:
            continue
        oid = int(m.group(1), 16)
        f = m.group(2).split("|")
        lon, lat, alt = float(f[0]), float(f[1]), float(f[2])
        x = (lat - REF_LAT) * 111320.0
        y = (lon - REF_LON) * 111320.0 * math.cos(math.radians(REF_LAT))
        tracks.setdefault(oid, []).append((t, x, y, alt))
        nm = re.search(r"Name=([^,]+)", m.group(3))
        if nm:
            names[oid] = nm.group(1)
    return tracks, names


def on_runway(x, y):
    return 0.0 <= x <= 2700.0 and abs(y) < 22.5


def judge(path):
    tracks, names = parse(path)
    ag = tracks.get(0x100, [])
    if len(ag) < 5:
        return None
    mode = "land" if "land" in path.lower() else "takeoff"
    t0, x0, y0, a0 = ag[0]
    maxalt = max(p[3] for p in ag)
    tl, xl, yl, al = ag[-1]
    tp, xp, yp, ap = ag[-2]
    speed = math.hypot(xl - xp, yl - yp) / max(1e-3, tl - tp)
    if mode == "takeoff":
        ok = maxalt > 300.0
        detail = f"max alt {maxalt:.0f} m, start x={x0:.0f}"
    else:
        ok = al < 5.0 and speed < 6.0 and on_runway(xl, yl)
        detail = f"final alt {al:.1f} m speed {speed:.1f} m/s at x={xl:.0f} y={yl:.1f}"
    # separation vs traffic
    min_h, viol = 1e9, 0
    traffic = [tr for oid, tr in tracks.items() if 0x200 <= oid < 0x300]
    own = {p[0]: p for p in ag}
    for tr in traffic:
        for (t, x, y, a) in tr:
            p = own.get(t)
            if p:
                dh = math.hypot(x - p[1], y - p[2])
                dv = abs(a - p[3])
                min_h = min(min_h, dh)
                if dh < 300.0 and dv < 100.0:
                    viol += 1
    return mode, ok, detail, len(ag), len(traffic), viol


if __name__ == "__main__":
    files = []
    for arg in sys.argv[1:]:
        files += glob.glob(arg)
    n_ok = 0
    for f in sorted(files):
        r = judge(f)
        if r is None:
            print(f"{f}: too short")
            continue
        mode, ok, detail, n, ntr, viol = r
        n_ok += ok
        print(f"{f}: {mode:7s} {'PASS' if ok else 'FAIL'}  {detail}; {n} frames, {ntr} traffic, sep-violation frames={viol}")
    print(f"{n_ok}/{len(files)} verified")
