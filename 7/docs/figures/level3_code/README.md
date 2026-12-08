# Level 3: code structure and function calls

Start with the files and threads, then follow the code from the entry point, one function per figure. Box titles are the calls as written in the code; small grey text above a box names the file the function lives in (none means `blind_search.py`); a dashed light panel lists the sub-functions a function calls, in order; a thick border means the step is expanded in another figure.

Suggested reading order: `main_run` → `calls_explore` → `calls_confirm` → `calls_park`; for driving details see `calls_move_to_view` / `calls_go` / `calls_recover`; for the background image processing see `calls_on_image`.

## Files

![modules](modules/modules.png)

The main program is [`blind_search.py`](../../../blind/blind_search.py). The other files are pure computation modules with no ROS dependency (the offline tests, `make blind-test`, test them directly):
[`coverage.py`](../../../blind/coverage.py) decides where to look, [`room_geometry.py`](../../../blind/room_geometry.py) computes the door line and the entrance and parking poses, [`vision.py`](../../../blind/vision.py) detects and locates the signs, and [`grid.py`](../../../blind/grid.py) provides the basic operations on the occupancy grid.

## Threads and shared data

![threads](threads/threads.png)

- ROS callbacks run in the executor threads and only write the latest data (left column → middle column).
- The mission itself (the two phases inside `run()`) runs step by step in the main thread and reads data only through the functions in the right column (dashed lines).
- Reads and writes share one lock, `self.lock`; planning takes a copy with `snapshot()`, so a new map cannot change the data in the middle of a computation.

## Entry point: `main()` and `run()`

![main_run](main_run/main_run.png)

- If any step in `run()` raises `MissionError` or a TF error, or Ctrl-C is pressed, control follows the dashed line on the right to `stop_robot()`.
- Whether the mission succeeds or fails, `save_result()` is called in `finally` to write the result file.

## `phase_explore()`

![calls_explore](calls_explore/calls_explore.png)

- Each round takes the first branch that holds, top to bottom: `pending_id()` → `next_room_look()` → `next_view()`.
- `next_view()` drops every stop and unseen wall on the floor of a confirmed room (`room_box_mask()` with the boxes `confirm_entrance()` stored). It returns None only when no stop sees enough unseen wall or unmapped space.
- "Stop as soon as a sign is seen while driving" works like this: `move_to_view()` receives `interrupt=pending_id`; `navigate()` calls `pending_id()` every 0.1 s and, as soon as it returns a sign, cancels the navigation and returns `"interrupted"`.

## `confirm_entrance()`

![calls_confirm](calls_confirm/calls_confirm.png)

- `entrance_plan()` calls the three functions in the right-hand panel in order: sign position and facing → door line → entrance pose.
- If the robot cannot get there or cannot read the sign, the pose is added to `failed` and another trip is made with a different pose, up to 3 trips.
- On success it also stores `room_boxes[mid] = room_box(profile)` (`room_geometry.py`): the measured room floor that `next_view()` keeps out of.

## `phase_park()`

![calls_park](calls_park/calls_park.png)

- Every exit on the right-hand line is `raise MissionError`: PARK stops as soon as any step is uncertain; it never guesses.
- The camera gives the direction and the LiDAR the distance; when they differ by more than 0.3 m (or there is no LiDAR reading), only the camera position is used (orange).

## Driving: `move_to_view()` and `go()`

![calls_move_to_view](calls_move_to_view/calls_move_to_view.png)

- `move_to_view()` (used by EXPLORE and entrance confirmation) returns a result string and leaves the next step to its caller. The left-hand panel lists every result `navigate()` can return.
- When the goal is less than 0.15 m away it does not navigate; it only turns in place to the goal heading.

![calls_go](calls_go/calls_go.png)

- `go()` is used only by PARK and is stricter than `move_to_view()`: if the drive still fails after the retry, or the pose check after arrival fails (0.25 m, 0.35 rad), it raises `MissionError` straight away.

## Recovery: `recover()`

![calls_recover](calls_recover/calls_recover.png)

- After a failed drive, both driving functions call `recover()` first and then retry once.
- When the robot is already touching the wall zone, Nav2's back-up and spin refuse to run, so it escapes with `cmd_vel` directly (`escape_from_wall()`, orange).

## Every camera frame: `on_image()`

![calls_on_image](calls_on_image/calls_on_image.png)

- Every frame is recorded in `frames` (used for "read in 3 consecutive frames"), even when no TF is available.
- Only when TF is available does it compute the sign's position in the map (`tracks`), and only when turning slowly enough does it mark the walls the camera sees as seen (`coverage`).
