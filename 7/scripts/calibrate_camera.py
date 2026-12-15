"""Capture ChArUco or checkerboard views from a Lab 7 robot or calibrate from saved PNGs."""
import argparse
from pathlib import Path
import os
import sys

import cv2
import numpy as np
import yaml


# The 120 x 168 mm printed pattern has 17 markers, IDs 0 through 16.
def charuco_board():
    a = cv2.aruco
    dictionary = a.getPredefinedDictionary(a.DICT_6X6_50)
    return a.CharucoBoard_create(5, 7, 24, 16, dictionary)


def detect(gray, board):
    if board is None:
        target = charuco_board()
        corners, ids, _ = cv2.aruco.detectMarkers(gray, target.dictionary)
        if ids is None:
            return None
        n, points, indices = cv2.aruco.interpolateCornersCharuco(
            corners, ids, gray, target)
        if n < 10:
            return None
        return points, indices.ravel()

    ok, points = cv2.findChessboardCorners(gray, board)
    if not ok:
        return None
    points = cv2.cornerSubPix(gray, points, (5, 5), (-1, -1),
                            (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 40, 0.001))
    return points, np.arange(len(points))


def capture(folder, robot, board):
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from ffmpeg_image_transport_msgs.msg import FFMPEGPacket
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'packages/camera_decoder'))
    from decode_camera_h264 import Decoder

    decoder = Decoder()
    latest = []

    def receive(packet):
        for frame, _ in decoder.decode(packet):
            latest[:] = [frame.to_ndarray(format='gray')]

    rclpy.init()
    node = rclpy.create_node('checkerboard_capture')
    topic = f'/{robot}/camera/video_encoded'
    node.create_subscription(FFMPEGPacket, topic, receive, qos_profile_sensor_data)
    print(f'Waiting for {topic} on domain {os.getenv("ROS_DOMAIN_ID", "0")}', flush=True)
    folder.mkdir(parents=True, exist_ok=True)
    count = len(list(folder.glob('*.png')))
    points = None
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.1)
            if latest:
                gray = latest.pop()
                points = detect(gray, board)
                view = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
                if points is not None:
                    if board is None:
                        cv2.aruco.drawDetectedCornersCharuco(view, points[0], points[1][:, None])
                    else:
                        cv2.drawChessboardCorners(view, board, points[0], True)
                label = f'{len(points[0])} corners | SPACE save' if points is not None else 'Board missing'
                cv2.putText(view, f'{count} views | {label} | Q finish', (8, 24),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 180, 255), 2)
                cv2.imshow(robot, view)
            key = cv2.waitKey(10)
            if key == ord('q'):
                break
            if key == 32 and points is not None:
                path = folder / f'view_{count:03}.png'
                while path.exists():
                    count += 1
                    path = folder / f'view_{count:03}.png'
                if not cv2.imwrite(str(path), gray):
                    raise IOError(path)
                count += 1
                points = None
                print(path, flush=True)
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.try_shutdown()


def calibrate(folder, robot, board, square):
    if board is None:
        grid = charuco_board().chessboardCorners
        square = 24
    else:
        grid = np.zeros((np.prod(board), 3), np.float32)
        grid[:, :2] = np.mgrid[:board[0], :board[1]].T.reshape(-1, 2) * (square or 1.0)
    objects, views, names = [], [], []
    size = None
    for path in sorted(folder.glob('*.png')):
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError(f'Unreadable image {path}')
        if size and size != gray.shape[::-1]:
            raise ValueError(f'Mixed resolutions at {path}')
        size = gray.shape[::-1]
        points = detect(gray, board)
        if points is None:
            print('Skipped', path)
            continue
        objects.append(grid[points[1]])
        views.append(points[0])
        names.append(path.name)
    if len(views) < 12:
        sys.exit(f'{len(views)} usable views. Collect at least 12, preferably 20-30.')
    rms, k, d, rotations, translations = cv2.calibrateCamera(
        objects, views, size, None, None)
    if not np.isfinite(rms) or not cv2.checkRange(k)[0] or not cv2.checkRange(d)[0]:
        raise ValueError('Calibration failed. Check board dimensions and pose diversity.')
    errors = {}
    for name, grid, observed, r, t in zip(names, objects, views, rotations, translations):
        predicted, _ = cv2.projectPoints(grid, r, t, k, d)
        errors[name] = float(np.sqrt(np.mean(np.sum((predicted - observed)**2, axis=2))))
    result = dict(robot=robot, width=size[0], height=size[1], board=list(board or (5, 7)),
                  square_mm=square, distortion_model='plumb_bob', K=k.tolist(),
                  D=d.ravel().tolist(), rms_px=rms, view_rms_px=errors)
    if board is None:
        result.update(pattern='charuco', dictionary='DICT_6X6_50', marker_mm=16)
    output = folder / 'intrinsics.yaml'
    output.write_text(yaml.safe_dump(result, sort_keys=False))
    print(f'{robot} {size} | {len(views)} views | RMS {rms:.3f} px')
    print('K =', k, '\nD =', d)
    print('Highest errors (px)', sorted(errors.items(), key=lambda item: -item[1])[:3])
    print(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--robot', default=os.getenv('ROBOT_NAME', 'tb_111'))
    pattern = parser.add_mutually_exclusive_group(required=True)
    pattern.add_argument('--charuco', action='store_true', help='120 x 168 mm Lab board')
    pattern.add_argument('--board', nargs=2, type=int, metavar=('COLS', 'ROWS'),
                        help='Number of inner corners')
    parser.add_argument('--square-mm', type=float, help='Optional for intrinsics only')
    parser.add_argument('--folder', type=Path)
    parser.add_argument('--offline', action='store_true', help='Only process existing PNGs')
    args = parser.parse_args()
    if (args.board and min(args.board) < 3) or (args.square_mm is not None and args.square_mm <= 0):
        parser.error('Expected at least 3x3 corners and a positive square size')
    if args.charuco and args.square_mm not in (None, 24):
        parser.error('The ChArUco preset uses 24 mm squares')
    board = tuple(args.board) if args.board else None
    suffix = 'charuco' if args.charuco else 'calibration'
    folder = args.folder or Path('recordings') / f'{args.robot}_{suffix}'
    if not args.offline:
        capture(folder, args.robot, board)
    calibrate(folder, args.robot, board, args.square_mm)
