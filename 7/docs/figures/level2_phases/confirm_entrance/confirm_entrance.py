"""Level 2: confirming one sign's room entrance.  python3 docs/figures/level2_phases/confirm_entrance/confirm_entrance.py

Shows (paths from the lab folder 7/): blind/blind_search.py confirm_entrance(), entrance_plan(),
  marker_geometry(), confirm_reading(); blind/room_geometry.py room_profile(), view_pose(), room_box()
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from flowchart import Flow  # noqa: E402

f = Flow()
X0, XR, BUS_L = 0.0, 4.6, -4.3
Y = dict(start=0.0, trip=-0.95, sign=-1.85, door=-3.15, pose=-4.45, safe=-5.9, drive=-7.35,
         arr=-8.75, read=-10.15, got=-11.55, end=-13.0)

f.box("start", X0, Y["start"], "Confirm entrance", "a sighted sign, not yet confirmed", kind="good")
f.dot("trip", X0, Y["trip"])
f.box("sign", X0, Y["sign"], "Locate the sign",
      "position: camera PnP, robust average\nfacing: wall normal if within 35° of PnP")
f.box("door", X0, Y["door"], "Find the door line",
      "walk out from the sign along its facing;\nthe first place a side opens up (LiDAR map)")
f.box("pose", X0, Y["pose"], "Entrance pose",
      "on that line just outside the door, facing the sign;\nsafe, and away from spots that failed")
f.diamond("safe", X0, Y["safe"], "Safe pose\nfound?")
f.box("none", XR, Y["safe"], "No safe pose",
      "first trip: defer, keep exploring,\nretry after 10 more sightings;\nlater trip: give up", kind="fallback")
f.box("drive", X0, Y["drive"], "Drive there", "Nav2; one recovery and retry")
f.diamond("arr", X0, Y["arr"], "Arrived?")
f.box("read", X0, Y["read"], "Stop and read the sign", "3 consecutive fresh frames must show it")
f.diamond("got", X0, Y["got"], "Read?")
f.box("store", X0, Y["end"], "Entrance confirmed",
      "pose refined from these close, still frames;\nroom floor measured: EXPLORE never stops in it", kind="good")
f.box("back", XR, Y["end"], "Back to EXPLORE", "not confirmed this time, also after\n3 failed trips (2 attempts per sign)", kind="data")

f.path([f.port("start", "s"), f.port("trip", "n")], arrow=False)
f.path([f.port("trip", "s"), f.port("sign", "n")])
f.path([f.port("sign", "s"), f.port("door", "n")])
f.path([f.port("door", "s"), f.port("pose", "n")])
f.path([f.port("pose", "s"), f.port("safe", "n")])
f.path([f.port("safe", "s"), f.port("drive", "n")], "yes")
f.path([f.port("drive", "s"), f.port("arr", "n")])
f.path([f.port("arr", "s"), f.port("read", "n")], "yes")
f.path([f.port("read", "s"), f.port("got", "n")])
f.path([f.port("got", "s"), f.port("store", "n")], "yes")
f.path([f.port("safe", "e"), f.port("none", "w")], "no", offset=(0, 0.18), ha="center")
f.path([f.port("none", "s"), f.port("back", "n")])

# another trip (left bus)
f.path([f.port("arr", "w"), (BUS_L, Y["arr"])], "no", offset=(0, 0.18), ha="center", arrow=False)
f.path([f.port("got", "w"), (BUS_L, Y["got"]), (BUS_L, Y["trip"]), f.port("trip", "w")], "no",
       offset=(0, 0.18), ha="center")
f.bus_label(BUS_L, (Y["trip"] + Y["got"]) / 2, "next trip, avoiding the failed spot (3 trips at most)")

f.save(__file__)
