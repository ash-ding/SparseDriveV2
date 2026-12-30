#!/usr/bin/env python3
"""Build a Bench2Drive route XML containing only failed routes.

A route counts as failed if its status is not a success status ("Completed"
or "Perfect") or if any infraction list other than ``min_speed_infractions`` is
non-empty -- the same success criterion as ``tools/close_loop/merge_route_json.py``.

Usage:
    python3 scripts/make_failed_subset_xml.py \
        --merged-json close_loop_log/result/merged.json \
        --routes-xml leaderboard/data/bench2drive220.xml \
        --output-xml leaderboard/data/bench2drive_failed70.xml
"""
import argparse
import json
import os
import sys
import xml.etree.ElementTree as ET

SUCCESS_STATUSES = ("Completed", "Perfect")
IGNORED_INFRACTIONS = ("min_speed_infractions",)


def is_failed(record):
    if record.get("status") not in SUCCESS_STATUSES:
        return True
    for key, value in (record.get("infractions") or {}).items():
        if key not in IGNORED_INFRACTIONS and len(value) > 0:
            return True
    return False


def route_id_to_xml_id(route_id):
    """``"RouteScenario_1711_rep0"`` or ``"RouteScenario_1711"`` -> ``"1711"``."""
    parts = str(route_id).split("_")
    if len(parts) >= 2 and parts[0] == "RouteScenario":
        return parts[1]
    return parts[-1]


def failed_route_ids(merged):
    records = merged["_checkpoint"]["records"]
    return {route_id_to_xml_id(r["route_id"]) for r in records if is_failed(r)}


def make_failed_subset(merged_json, routes_xml, output_xml):
    with open(merged_json) as f:
        merged = json.load(f)
    failed_ids = failed_route_ids(merged)

    root = ET.parse(routes_xml).getroot()
    routes = [r for r in root.findall("route") if r.attrib.get("id") in failed_ids]

    missing = failed_ids - {r.attrib.get("id") for r in routes}
    if missing:
        print(
            f"[warn] {len(missing)} failed route ids not found in {routes_xml}: "
            f"{sorted(missing)}",
            file=sys.stderr,
        )

    new_root = ET.Element("routes")
    for route in routes:
        new_root.append(route)
    tree = ET.ElementTree(new_root)
    if hasattr(ET, "indent"):
        ET.indent(tree, space="   ")
    out_dir = os.path.dirname(output_xml)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    tree.write(output_xml, encoding="utf-8", xml_declaration=True)
    return len(routes)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--merged-json", default="close_loop_log/result/merged.json")
    parser.add_argument("--routes-xml", default="leaderboard/data/bench2drive220.xml")
    parser.add_argument("--output-xml", default="leaderboard/data/bench2drive_failed70.xml")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    count = make_failed_subset(args.merged_json, args.routes_xml, args.output_xml)
    print(f"Wrote {count} failed routes to {args.output_xml}")
    return count


if __name__ == "__main__":
    main()
