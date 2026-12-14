"""Publish a checked plan or online policy prediction, including waits in the saved cell paths."""
import math

from marl_swap.ros2_executor import nav_waypoint

COLOURS = {"A": (30, 115, 255), "B": (255, 140, 30), "C": (25, 190, 128)}


def preview_data(grid, scenario, paths, method):
    return {"planner": method, "method": method, "reference_only": method != "cbs_adg",
            "frame": "map", "cells": paths, "scenario": scenario.to_dict(),
            "goals_m": {n: nav_waypoint(grid, c) for n, c in scenario.goals.items()},
            "waypoints_m": {n: [nav_waypoint(grid, cell) for cell in path] for n, path in paths.items()}}


def publish_preview(io, data):
    """One latched MarkerArray replaces the prior plan for RViz, including late joiners."""
    from geometry_msgs.msg import Point
    from rclpy.qos import DurabilityPolicy, QoSProfile
    from visualization_msgs.msg import Marker, MarkerArray

    if not hasattr(io, "preview_pub"):
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        io.preview_pub = io.node.create_publisher(MarkerArray, "/swap/preview", qos)
    markers = [Marker(action=Marker.DELETEALL)]
    stamp = io.node.get_clock().now().to_msg()

    def marker(name, kind, size):
        m = Marker(ns=name, id=len(markers), type=kind)
        m.header.frame_id, m.header.stamp = "map", stamp
        m.pose.orientation.w = 1.
        m.scale.x = m.scale.y = m.scale.z = size
        m.color.r, m.color.g, m.color.b = (v / 255 for v in COLOURS[name])
        m.color.a = 1.
        markers.append(m)
        return m

    if data:
        for i, (name, points) in enumerate(sorted(data["waypoints_m"].items())):
            # Wider underlay for the first robot so overlapping routes remain visible.
            line = marker(name, Marker.LINE_STRIP, 0.044 - i * 0.013)
            line.points = [Point(x=x, y=y, z=0.025 + i * 0.005) for x, y in points]
            start = marker(name, Marker.SPHERE, 0.065)
            start.pose.position = Point(x=points[0][0], y=points[0][1], z=0.27)
            x, y = data["goals_m"][name]
            goal = marker(name, Marker.LINE_STRIP, 0.017)
            goal.points = [Point(x=x+0.105*math.cos(k*math.pi/20), y=y+0.105*math.sin(k*math.pi/20), z=0.28)
                           for k in range(41)]
            text = marker(name, Marker.TEXT_VIEW_FACING, 0.085)
            text.text = name + " goal"
            text.pose.position = Point(x=x, y=y+0.17, z=0.3)
        label = marker("A", Marker.TEXT_VIEW_FACING, 0.09)
        label.text = "CBS + ADG"
        if data["reference_only"]:
            pred = data["prediction"]
            result = "goal" if pred["success"] else pred["failure"]
            label.text = f'{data["method"].upper()} prediction / {result} ({pred["ticks"]} steps)'
        x, y = (-0.56, 2.98) if data.get("map_name") == "official" else (1.59, 3.13)
        label.pose.position = Point(x=x, y=y, z=0.3)
        label.color.r = label.color.g = label.color.b = 1.
    io.preview_pub.publish(MarkerArray(markers=markers))
