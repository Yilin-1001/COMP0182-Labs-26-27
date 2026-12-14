"""Navigation server names and RViz displays for the simulation."""

from copy import deepcopy
from string import Template

import yaml

SERVERS = (
    "controller_server",
    "planner_server",
    "behavior_server",
    "velocity_smoother",
    "collision_monitor",
    "bt_navigator",
    "waypoint_follower",
)


def rviz_configuration(lab_dir, names, camera=False, *, manual=False):
    """Show the shared map and the selected robots."""
    template = Template((lab_dir / "config/static/lab.rviz").read_text())
    views = []
    for name in names.values():
        rendered = template.substitute(
            agent_name=name, tf_prefix=name, fixed_frame="map"
        )
        views.append(yaml.safe_load(rendered))
    config = deepcopy(views[0])
    manager = config["Visualization Manager"]
    displays = manager["Displays"]
    manager["Displays"] = [
        display for display in displays if display["Name"] in {"Map", "Grid"}
    ]
    colours = ("30; 115; 255", "255; 140; 30")
    if manual:
        colours += ("25; 190; 128",)
        manager["Views"]["Current"].update(X=1.59, Y=1.5, Scale=180)
    for index, ((robot, name), view) in enumerate(zip(names.items(), views, strict=True)):
        colour = colours[index % len(colours)]
        for display in view["Visualization Manager"]["Displays"]:
            if display["Class"] == "encoded_stream_rviz/CameraStream":
                if camera:
                    manager["Displays"].append(display)
                continue
            kind = display["Name"]
            if manual and kind == "AMCL Pose":
                # Omit ParticleCloud entirely. A disabled display still loads the plugin.
                display["Enabled"] = False
            elif kind not in {"Robot", "Scan", "A* Plan"}:
                continue
            display["Name"] = f"{robot} — {kind}"
            if kind == "A* Plan":
                if manual:
                    continue
                display["Name"] = f"{robot} — reference path"
                display["Topic"]["Value"] = f"/{name}/task1_path"
                display["Topic"]["Durability Policy"] = "Transient Local"
                display["Color"] = colour
            elif kind == "Scan":
                if manual:
                    display["Color Transformer"] = "FlatColor"
                display["Color"] = colour
            manager["Displays"].append(display)
    # Route a single unambiguous RViz tool to the selected AMCL namespace.
    if manual:
        manager["Displays"].append({
            "Class": "rviz_default_plugins/MarkerArray", "Enabled": True, "Name": "Swap preview",
            "Topic": {"Value": "/swap/preview", "Depth": 1, "Reliability Policy": "Reliable",
                      "Durability Policy": "Transient Local"},
        })
        tool = next(t for t in manager["Tools"] if t["Class"].endswith("/SetInitialPose"))
        tool["Topic"]["Value"] = "/swap/initialpose"
        manager["Tools"] = [t for t in manager["Tools"] if not t["Class"].endswith("/PublishPoint")]
        return config
    manager["Tools"] = [
        tool
        for tool in manager["Tools"]
        if tool["Class"]
        not in {
            "rviz_default_plugins/SetInitialPose",
            "rviz_default_plugins/PublishPoint",
        }
    ]
    return config
