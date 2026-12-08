# Level 2: how the two phases proceed

Six figures: the EXPLORE main loop; its three sub-steps "room look", "safety net" and "confirm an entrance"; PARK; and the background image processing that runs throughout both phases. The numbers in the figures come from [`blind/config.yaml`](../../../blind/config.yaml).

## 1. The EXPLORE main loop

![explore](explore/explore.png)

- It starts by spinning in place once (4 × 90°), which gives the first map and lets the camera look all around.
- After that, each round does exactly one thing, in strict priority order:
  1. **Confirm an entrance**: if a sign has been seen clearly (within 4 m and no more than 75° off its front) but is not yet confirmed, confirm it first, nearest first. Each sign gets at most 2 attempts.
  2. **Room look**: in the live map a "room" is a pocket that branches off the corridor. The robot stands in the corridor, outside the door, and looks in. Rooms whose sign is already confirmed are not looked at again (see section 2).
  3. **Safety net**: when no room is left to look at, go where the most unseen wall can be seen; unmapped space at the edge of the map also counts, so the map keeps growing even once every known wall has been seen. Corridor stops are tried before stops inside rooms, and a room whose sign is confirmed is never entered again (see sections 3 and 4).
- Steps 2 and 3 both score candidates by "newly seen wall ÷ (1 + 0.5 × distance)" and take the stop and heading with the highest score.
- As soon as a new, unconfirmed sign is seen while driving, the robot stops and confirms it in the next round.
- A stop that cannot be reached is blacklisted; a room that fails twice also counts as "looked at".
- The loop ends when all three entrances are confirmed, after 900 s, when nothing is left to look at, or after 6 failures in a row. If all three are confirmed at that point it moves on to PARK; otherwise the mission stops.
- Every safety-net stop in the result file (`tier: safety-net/...`) means step 2 offered no room at that moment. Possible reasons: the room had not yet been split off as a pocket in the map; it showed too little new wall (fewer than 8 rays); or the room had already been looked at.

## 2. Room look

![room_look](room_look/room_look.png)

- **Rooms come from the live map.** A disk of radius 0.6 m (`pocket_opening_radius`: more than half a doorway, less than half the corridor) is swept through the free space. It cannot pass a doorway, so the largest region it reaches is the corridor core, which ends at about the door line. Free space outside the core, grown back by 0.6 m, forms the pockets; pockets of at least 0.5 m² are rooms. Stops are taken from the core, so the robot stands outside the door and looks in.
- **A room is known by its centre.** The map grows during the run, so the same room's pocket changes shape; a room whose centre is within 0.8 m of one already looked into counts as that room. A room whose sign is confirmed is dropped too: walking 0.1–1.0 m from the sign along its facing lands in that room's pocket.
- **What "gain" counts.** Rays leave each stop every 2°, up to 3 m. A ray counts for a room only if the first thing it hits is a wall of that room (within 2 map cells of its pocket) that the camera has not yet seen, at least 0.25 m away and at most 50° off frontal; these are the same rules perception uses to mark a wall as seen. The camera window is 60° × 0.8 = 48°, i.e. 24 rays, so a room's gain is 0–24, and the threshold of 8 is a third of the view.
- **Below 8 is only skipped, not stored.** A room that shows fewer than 8 unseen rays (for example one already seen well during the start spin) is not offered this round, but it is not added to the "looked into" list, so it can come back if the map changes.
- **The three drive outcomes.** Arrived: the room is stored as looked into and the robot waits 1 s for still frames. Interrupted by a new sign: nothing is stored, and the next round confirms the sign. Failed: the stop is blacklisted (no stop within 0.35 m of it again) and the failure counter goes up; a second failure for the same room stores it as looked into, so one unreachable room cannot hold up the loop.

## 3. Safety net

![safety_net](safety_net/safety_net.png)

- **It runs only when the room look returns None** (no room left, no corridor stop, or no room with 8 unseen rays). It needs no room structure: every unseen wall counts, and each ray that ends in unmapped space within 3 m adds 0.3, so the map keeps growing at its edges even once every known wall has been seen.
- **Two masks keep it out of finished rooms.** The pocket that holds a confirmed sign, and the room's measured floor (from the sign to the door line, side wall to side wall) stored when the sign was confirmed. The floor box is needed because the pocket split hands the front part of every room to the corridor. Walls within 2 map cells of either area no longer count, and no stop is placed on them.
- **Weights.** Walls within 2 map cells of any pocket count 3 times, corridor walls once. Here a pocket only needs 0.15 m², not the 0.5 m² of a room. The room look counts every ray once.
- **Corridor first, then inside a room.** A stop outside every pocket wins if any such stop sees a gain of at least 2 (a 0.24 m sign at 3 m spans about 2–3 rays). Only if none does is a stop inside a pocket of an unconfirmed room used. The result file records which one was used as `tier: safety-net/outside` or `safety-net/inside`.
- **This is how EXPLORE runs out of work.** It returns None only when no reachable stop sees a gain of 2 of anything. EXPLORE then logs "every room looked into and every reachable wall seen" and leaves the loop. The search cannot loop forever, because the wall cells and the unmapped area are finite and each visit marks some of them as seen.

## 4. Confirming an entrance

![confirm_entrance](confirm_entrance/confirm_entrance.png)

- The sign's position comes from camera PnP (a robust average of many observations). For its facing, the wall normal in the map is preferred, as long as it is within 35° of the camera's estimate.
- Walking out from the sign along its facing, the first place where the sides open up is the door line; the entrance pose is outside the door, facing the sign.
- If no safe pose is found on the first try, the sign is deferred and retried after 10 more sightings. If the robot cannot get there or cannot read the sign, it tries another pose, up to 3 trips.
- Once confirmed, the entrance pose is recomputed from the still, close-up frames taken after arrival (`refined_view_pose`); this is the pose PARK uses.
- The room's floor is stored too: from the sign to the door line, side wall to side wall, as measured. The safety net never stops on it again. Without it, the front part of a room (from about 0.85 m off the sign up to the door line) counts as corridor in the live map, and a SIM run re-entered a confirmed room that way.

## 5. PARK

![park](park/park.png)

- Exactly one room must hold `target_fruit`.
- Back at the entrance, the sign is read again first, to make sure it is the right room.
- The camera gives the sign's direction and identity and the LiDAR measures the distance; the LiDAR distance is used when the two agree within 0.3 m.
- The parking pose is inside the room: at least 0.45 m from the back wall, 0.30 m inside the door line, at least 0.30 m from both side walls, facing the sign.
- If any drive still fails after one recovery and a retry, the mission stops.

## 6. In the background: every camera frame

![perception](perception/perception.png)

This runs throughout both phases and produces three things that the figures above rely on:

| Output | Used by |
|---|---|
| Frame log (which ids each frame saw) | "sign read in 3 consecutive frames" |
| Sign tracks (position observations of each sign) | "has it been seen?", the sign's position and facing |
| Camera coverage (walls the camera has already seen) | scoring of room looks and the safety net |

The matching code is in [Level 3](../level3_code/README.md).
