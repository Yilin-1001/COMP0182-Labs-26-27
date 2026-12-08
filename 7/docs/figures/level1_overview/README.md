# Level 1: the big picture

## Mission = EXPLORE + PARK

![mission](mission/mission.png)

- **EXPLORE**: there is no map given in advance. The robot builds the map while it looks for the three signs; when it sees a sign, it drives to the entrance of that sign's room and confirms the reading there. The output is three room entrances (fruit → entrance pose, numbered room_1..3).
- **PARK**: from the three entrances, pick the room that holds `target_fruit`, go back to its entrance, read the sign once more, then drive in and park.
- Any failed step stops the robot (`MISSION STOPPED`); it never guesses. A result file is written whether the mission succeeds or fails.

The inside of each phase is in [Level 2](../level2_phases/README.md).

## What it relies on

![system](system/system.png)

- `make blind` neither builds the map nor plans paths itself: the map and coordinate frames come from RTAB-Map (`make mapping`), driving is left to Nav2 (`make nav`), and the images come from the decoder (`make decode`).
- Its outputs are navigation goals for Nav2 (it publishes `cmd_vel` directly only to stop the robot and to escape from a wall), RViz debug markers, and a result file under `blind/results/`.
