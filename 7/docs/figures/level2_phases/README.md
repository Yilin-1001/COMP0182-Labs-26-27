# Level 2: how the two phases proceed

Four figures: the EXPLORE main loop; its sub-step "confirm an entrance"; PARK; and the background image processing that runs throughout both phases. The numbers in the figures come from [`blind/config.yaml`](../../../blind/config.yaml).

## 1. The EXPLORE main loop

![explore](explore/explore.png)

- It starts by spinning in place once (4 × 90°), which gives the first map and lets the camera look all around.
- After that, each round does exactly one thing, in strict priority order:
  1. **Confirm an entrance**: if a sign has been seen clearly (within 4 m and no more than 75° off its front) but is not yet confirmed, confirm it first, nearest first. Each sign gets at most 2 attempts.
  2. **Room look**: in the live map a "room" is a pocket that branches off the corridor. The robot stands in the corridor, outside the door, and looks in. Rooms whose sign is already confirmed are not looked at again.
  3. **Safety net**: when no room is left to look at, go where the most unseen wall can be seen; unmapped space at the edge of the map also counts, so the map keeps growing even once every known wall has been seen. Corridor stops are tried before stops inside rooms, and a room whose sign is confirmed is never entered again (see section 2).
- Steps 2 and 3 both score candidates by "newly seen wall ÷ (1 + 0.5 × distance)" and take the stop and heading with the highest score.
- As soon as a new, unconfirmed sign is seen while driving, the robot stops and confirms it in the next round.
- A stop that cannot be reached is blacklisted; a room that fails twice also counts as "looked at".
- The loop ends when all three entrances are confirmed, after 900 s, when nothing is left to look at, or after 6 failures in a row. If all three are confirmed at that point it moves on to PARK; otherwise the mission stops.
- Every safety-net stop in the result file (`tier: safety-net/...`) means step 2 offered no room at that moment. Possible reasons: the room had not yet been split off as a pocket in the map; it showed too little new wall (fewer than 8 rays); or the room had already been looked at.

## 2. Confirming an entrance

![confirm_entrance](confirm_entrance/confirm_entrance.png)

- The sign's position comes from camera PnP (a robust average of many observations). For its facing, the wall normal in the map is preferred, as long as it is within 35° of the camera's estimate.
- Walking out from the sign along its facing, the first place where the sides open up is the door line; the entrance pose is outside the door, facing the sign.
- If no safe pose is found on the first try, the sign is deferred and retried after 10 more sightings. If the robot cannot get there or cannot read the sign, it tries another pose, up to 3 trips.
- Once confirmed, the entrance pose is recomputed from the still, close-up frames taken after arrival (`refined_view_pose`); this is the pose PARK uses.
- The room's floor is stored too: from the sign to the door line, side wall to side wall, as measured. The safety net never stops on it again. Without it, the front part of a room (from about 0.85 m off the sign up to the door line) counts as corridor in the live map, and a SIM run re-entered a confirmed room that way.

## 3. PARK

![park](park/park.png)

- Exactly one room must hold `target_fruit`.
- Back at the entrance, the sign is read again first, to make sure it is the right room.
- The camera gives the sign's direction and identity and the LiDAR measures the distance; the LiDAR distance is used when the two agree within 0.3 m.
- The parking pose is inside the room: at least 0.45 m from the back wall, 0.30 m inside the door line, at least 0.30 m from both side walls, facing the sign.
- If any drive still fails after one recovery and a retry, the mission stops.

## 4. In the background: every camera frame

![perception](perception/perception.png)

This runs throughout both phases and produces three things that the figures above rely on:

| Output | Used by |
|---|---|
| Frame log (which ids each frame saw) | "sign read in 3 consecutive frames" |
| Sign tracks (position observations of each sign) | "has it been seen?", the sign's position and facing |
| Camera coverage (walls the camera has already seen) | scoring of room looks and the safety net |

The matching code is in [Level 3](../level3_code/README.md).
