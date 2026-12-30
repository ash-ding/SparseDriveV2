#!/usr/bin/env python3
"""Slice long multi-scenario training routes into short zero-leakage routes.

Each ``<scenario>`` of a long CARLA leaderboard-2.0 training route (e.g.
``routes_training.xml``) becomes one short Bench2Drive-style single-scenario
route: a window of consecutive ``<waypoints>`` (target length
``[--min-dist, --max-dist]`` m) containing the waypoint segment closest to the
scenario's ``<trigger_point>``. Windows are balanced round-robin over scenario
types (safety-critical types first) up to ``--max-routes``.

Zero-leakage guarantee against ``--test-xml`` (e.g. ``bench2drive220.xml``):
no generated route id equals a test route id, and no generated route starts
within ``LEAK_RADIUS`` m of a test route start in the same town. Offending
candidates are skipped; a final verification pass raises ``AssertionError``
if any leak remains.

Stdlib only, Python 3.8 compatible.

Usage:
    python3 scripts/make_train_routes_xml.py \
        --train-xml leaderboard/data/routes_training.xml \
        --test-xml leaderboard/data/bench2drive220.xml \
        --output leaderboard/data/bench2drive_train_short150.xml
"""
import argparse
import copy
import math
import os
import random
import xml.etree.ElementTree as ET
from collections import OrderedDict

LEAK_RADIUS = 20.0

# Safety-critical scenario types, emitted first in each round-robin cycle.
# Entries ending in "*" are prefix matches.
PRIORITY_TYPES = (
    "EnterActorFlow",
    "ConstructionObstacleTwoWays",
    "OppositeVehicleTakingPriority",
    "VehicleOpensDoorTwoWays",
    "SignalizedJunction*",
    "YieldToEmergencyVehicle",
    "MergerIntoSlowTraffic",
    "VanillaSignalizedTurnEncounterRedLight",
    "OppositeVehicleRunningRedLight",
    "PedestrianCrossing",
    "DynamicObjectCrossing",
    "VehicleTurningRoutePedestrian",
    "HazardAtSideLaneTwoWays",
    "ParkingCutIn",
    "AccidentTwoWays",
)


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------
def _xy(elem):
    return float(elem.attrib["x"]), float(elem.attrib["y"])


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _point_segment_dist(p, a, b):
    ax, ay = a
    dx, dy = b[0] - ax, b[1] - ay
    seg2 = dx * dx + dy * dy
    t = 0.0 if seg2 == 0.0 else max(0.0, min(1.0, ((p[0] - ax) * dx + (p[1] - ay) * dy) / seg2))
    return _dist(p, (ax + t * dx, ay + t * dy))


def polyline_length(points):
    return sum(_dist(points[i], points[i + 1]) for i in range(len(points) - 1))


def nearest_segment(points, p):
    """Index ``i`` of the segment ``(points[i], points[i+1])`` closest to ``p``."""
    best_i, best_d = 0, float("inf")
    for i in range(len(points) - 1):
        d = _point_segment_dist(p, points[i], points[i + 1])
        if d < best_d:
            best_i, best_d = i, d
    return best_i


def select_window(points, trigger, min_dist, max_dist):
    """``(start, end)`` inclusive waypoint indices of a window containing the
    segment closest to ``trigger``.

    Starts from the bracketing pair and greedily grows it -- alternating
    prepend (lead-in before the trigger) and append -- while the length stays
    ``<= max_dist``, until it reaches ``min_dist``. If the bracketing pair
    alone is longer than ``max_dist`` it is returned as-is (fallback).
    Returns ``None`` if the window cannot reach ``min_dist``.
    """
    if len(points) < 2:
        return None
    i = nearest_segment(points, trigger)
    start, end = i, i + 1
    length = _dist(points[start], points[end])
    prepend = True
    while length < min_dist:
        grew = False
        for side in ((True, False) if prepend else (False, True)):
            if side and start > 0:
                extra = _dist(points[start - 1], points[start])
                if length + extra <= max_dist:
                    start, length, grew = start - 1, length + extra, True
                    break
            elif not side and end < len(points) - 1:
                extra = _dist(points[end], points[end + 1])
                if length + extra <= max_dist:
                    end, length, grew = end + 1, length + extra, True
                    break
        if not grew:
            break
        prepend = not prepend
    if length < min_dist or length > max_dist:
        return None
    return start, end


# ---------------------------------------------------------------------------
# XML helpers
# ---------------------------------------------------------------------------
def scenario_type(scen):
    stype = scen.attrib.get("type")
    if stype:
        return stype
    name = scen.attrib.get("name", "Unknown")
    return name.rsplit("_", 1)[0] if "_" in name else name


def route_start(route):
    wps = route.find("waypoints")
    if wps is None:
        return None
    first = wps.find("position")
    return None if first is None else _xy(first)


def load_test_index(test_xml):
    """``(ids, {town: [(x, y), ...]})`` of the held-out test routes."""
    root = ET.parse(test_xml).getroot()
    ids, starts = set(), {}
    for route in root.iter("route"):
        ids.add(route.attrib.get("id"))
        start = route_start(route)
        if start is not None:
            starts.setdefault(route.attrib.get("town"), []).append(start)
    return ids, starts


def leaks(route_id, town, start, test_ids, test_starts, radius=LEAK_RADIUS):
    if route_id in test_ids:
        return True
    return any(_dist(start, s) < radius for s in test_starts.get(town, ()))


def priority_rank(stype):
    for rank, pat in enumerate(PRIORITY_TYPES):
        if (pat.endswith("*") and stype.startswith(pat[:-1])) or stype == pat:
            return rank
    return len(PRIORITY_TYPES)


def build_candidates(train_xml, min_dist, max_dist, test_ids, test_starts):
    """All leak-free sliced routes as ``(type, route_element)``, plus the
    number of candidates skipped for leakage / geometry."""
    root = ET.parse(train_xml).getroot()
    cands, skipped_leak, skipped_geom = [], 0, 0
    for route in root.iter("route"):
        rid, town = route.attrib.get("id"), route.attrib.get("town")
        wps_elem, scens_elem = route.find("waypoints"), route.find("scenarios")
        if wps_elem is None or scens_elem is None:
            continue
        wp_elems = wps_elem.findall("position")
        points = [_xy(p) for p in wp_elems]
        for s_idx, scen in enumerate(scens_elem.findall("scenario")):
            trig = scen.find("trigger_point")
            if trig is None:
                continue
            window = select_window(points, _xy(trig), min_dist, max_dist)
            if window is None:
                skipped_geom += 1
                continue
            start, end = window
            new_id = "train_{}_s{}".format(rid, s_idx)
            if leaks(new_id, town, points[start], test_ids, test_starts):
                skipped_leak += 1
                continue
            new_route = ET.Element("route", OrderedDict([("id", new_id), ("town", town)]))
            weathers = route.find("weathers")
            if weathers is not None:
                new_route.append(copy.deepcopy(weathers))
            new_wps = ET.SubElement(new_route, "waypoints")
            for p in wp_elems[start:end + 1]:
                new_wps.append(copy.deepcopy(p))
            new_scens = ET.SubElement(new_route, "scenarios")
            new_scens.append(copy.deepcopy(scen))
            cands.append((scenario_type(scen), new_route))
    return cands, skipped_leak, skipped_geom


def balance_round_robin(cands, max_routes, seed):
    """Round-robin over scenario types (priority types first, then
    alphabetical), shuffling each type's pool with ``seed``."""
    rng = random.Random(seed)
    pools = {}
    for stype, route in cands:
        pools.setdefault(stype, []).append(route)
    order = sorted(pools, key=lambda t: (priority_rank(t), t))
    for t in order:
        rng.shuffle(pools[t])
    selected = []
    while len(selected) < max_routes and any(pools[t] for t in order):
        for t in order:
            if pools[t] and len(selected) < max_routes:
                selected.append((t, pools[t].pop()))
    return selected


def verify_zero_leakage(routes, test_ids, test_starts, radius=LEAK_RADIUS):
    """Raise ``AssertionError`` if any route id or start leaks into the test set."""
    for route in routes:
        rid, town = route.attrib.get("id"), route.attrib.get("town")
        assert rid not in test_ids, "route id {} also in test XML".format(rid)
        start = route_start(route)
        for s in test_starts.get(town, ()):
            d = _dist(start, s)
            assert d >= radius, "route {} starts {:.1f} m from a test route start in {}".format(rid, d, town)
    return 0


def make_train_routes(train_xml, test_xml, output, max_routes=150, min_dist=80.0,
                      max_dist=300.0, seed=42, verbose=True, id_offset=None):
    test_ids, test_starts = load_test_index(test_xml)
    cands, skipped_leak, skipped_geom = build_candidates(train_xml, min_dist, max_dist, test_ids, test_starts)
    selected = balance_round_robin(cands, max_routes, seed)
    routes = [r for _, r in selected]
    if id_offset is not None:
        for idx, r in enumerate(routes, start=1):
            r.attrib["id"] = str(id_offset + idx)
    overlap = verify_zero_leakage(routes, test_ids, test_starts)

    new_root = ET.Element("routes")
    for r in routes:
        new_root.append(r)
    tree = ET.ElementTree(new_root)
    if hasattr(ET, "indent"):  # Python 3.9+
        ET.indent(tree, space="   ")
    out_dir = os.path.dirname(output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    tree.write(output, encoding="utf-8", xml_declaration=True)

    breakdown = OrderedDict()
    for t, _ in selected:
        breakdown[t] = breakdown.get(t, 0) + 1
    summary = {
        "num_routes": len(routes),
        "num_candidates": len(cands),
        "skipped_leak": skipped_leak,
        "skipped_geometry": skipped_geom,
        "scenario_types": dict(breakdown),
        "test_overlap": overlap,
    }
    if verbose:
        print("Wrote {} routes to {} ({} leak-free candidates; skipped {} near/equal to test routes, "
              "{} too short)".format(len(routes), output, len(cands), skipped_leak, skipped_geom))
        print("Scenario-type breakdown:")
        for t, n in sorted(breakdown.items(), key=lambda kv: (-kv[1], kv[0])):
            print("  {:<45s} {:4d}".format(t, n))
        print("Zero-leakage verified: {} id / start-point (<{:.0f} m) overlaps with {}".format(
            overlap, LEAK_RADIUS, test_xml))
    return summary


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train-xml", default="leaderboard/data/routes_training.xml")
    parser.add_argument("--test-xml", default="leaderboard/data/bench2drive220.xml")
    parser.add_argument("--output", default="leaderboard/data/bench2drive_train_short150.xml")
    parser.add_argument("--max-routes", type=int, default=150)
    parser.add_argument("--min-dist", type=float, default=80.0)
    parser.add_argument("--max-dist", type=float, default=300.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--id-offset", type=int, default=None, help="If set (e.g. 90000), assign numeric IDs id_offset+1..")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    return make_train_routes(args.train_xml, args.test_xml, args.output, args.max_routes,
                             args.min_dist, args.max_dist, args.seed, id_offset=args.id_offset)


if __name__ == "__main__":
    main()
