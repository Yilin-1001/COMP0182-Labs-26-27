"""ArUco detection and marker pose in the map frame (OpenCV 4.5 and 4.7+).

The supplied ``vision/observations`` topic carries IDs only. Here the same
image is used to estimate where each sign is: ``solvePnP`` (IPPE_SQUARE) gives
the marker pose in the camera optical frame, and TF at the image stamp gives
the camera pose in ``map``. The marker's +z axis points out of its face, so
``R_map_cam @ R_cam_marker[:, 2]`` is the direction the sign faces.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import cv2
import numpy as np


EDGE_PAD_PX = 40


def make_detector(dictionary_name: str, pad_px: int = EDGE_PAD_PX):
    """Return ``detect(image) -> (corners, ids)`` with corners in the input image's pixels.

    The image is framed with ``pad_px`` of white before detection. ArUco finds
    the black border as a contour on a lighter background; when a sign sits at
    the edge of the frame (close up, or the camera aimed high) the white quiet
    zone is cut off and the marker is missed. On the real robot this turned a
    frame with no detection into ID 42 with nothing else changed.
    """
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary_name))
    if hasattr(cv2.aruco, "ArucoDetector"):
        detector = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
        raw = lambda image: detector.detectMarkers(image)[:2]  # noqa: E731
    else:
        parameters = cv2.aruco.DetectorParameters_create()
        raw = lambda image: cv2.aruco.detectMarkers(image, dictionary, parameters=parameters)[:2]  # noqa: E731

    def detect(image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        if pad_px <= 0:
            return raw(gray)
        framed = cv2.copyMakeBorder(gray, pad_px, pad_px, pad_px, pad_px,
                                    cv2.BORDER_CONSTANT, value=255)
        corners, ids = raw(framed)
        return tuple(c - np.float32(pad_px) for c in corners), ids

    return detect


def default_intrinsics(width: int, height: int, hfov_rad: float):
    """Ideal pinhole camera (what Gazebo renders) from the horizontal field of view."""
    f = 0.5 * width / math.tan(0.5 * hfov_rad)
    return np.array([[f, 0, 0.5 * width], [0, f, 0.5 * height], [0, 0, 1]]), np.zeros(5)


def marker_in_camera(corners, side_m: float, camera_matrix, dist_coeffs):
    """(R, t) of the marker in the camera optical frame, or None."""
    h = 0.5 * side_m
    # ArUco corner order: top-left, top-right, bottom-right, bottom-left (marker x right, y up)
    obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], dtype=np.float64)
    img = np.asarray(corners, dtype=np.float64).reshape(4, 2)
    ok, rvec, tvec = cv2.solvePnP(obj, img, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not ok:
        return None
    rotation, _ = cv2.Rodrigues(rvec)
    return rotation, tvec.reshape(3)


def quaternion_matrix(x, y, z, w):
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


@dataclass
class MarkerObservation:
    stamp_ns: int
    xy: np.ndarray            # marker centre in map
    facing: np.ndarray        # unit 2D vector the sign faces (PnP)
    camera_xy: np.ndarray     # camera position in map
    distance: float           # camera-to-marker range (m)
    view_angle_deg: float     # 0 = looking straight at the sign
    bearing_deg: float        # marker direction relative to the camera axis
    still: bool               # robot was (nearly) stationary


def observe(corners, side_m, camera_matrix, dist_coeffs, R_map_cam, t_map_cam,
            stamp_ns, still) -> MarkerObservation | None:
    pose = marker_in_camera(corners, side_m, camera_matrix, dist_coeffs)
    if pose is None:
        return None
    R_cam_marker, t_cam_marker = pose
    distance = float(np.linalg.norm(t_cam_marker))
    if not 0.05 < distance < 10.0:
        return None
    to_marker = t_cam_marker / distance
    normal_cam = R_cam_marker[:, 2]
    view = math.degrees(math.acos(np.clip(-np.dot(to_marker, normal_cam), -1.0, 1.0)))
    bearing = math.degrees(math.atan2(t_cam_marker[0], t_cam_marker[2]))
    p_map = R_map_cam @ t_cam_marker + t_map_cam
    n_map = R_map_cam @ normal_cam
    n2 = np.array([n_map[0], n_map[1]])
    if np.linalg.norm(n2) < 0.3:  # sign not upright in the map: implausible
        return None
    return MarkerObservation(stamp_ns, np.array([p_map[0], p_map[1]]), n2 / np.linalg.norm(n2),
                             np.array([t_map_cam[0], t_map_cam[1]]), distance, view, bearing, still)


@dataclass
class MarkerTrack:
    """All accepted observations of one marker ID."""
    marker_id: int
    label: str | None
    observations: list = field(default_factory=list)
    max_keep: int = 200
    max_distance: float = 3.5     # observations used by estimate()
    max_view_deg: float = 60.0

    def add(self, obs: MarkerObservation):
        self.observations.append(obs)
        if len(self.observations) > self.max_keep:
            # keep the best (closest, most frontal) observations
            self.observations.sort(key=lambda o: o.distance + o.view_angle_deg / 30.0)
            del self.observations[self.max_keep // 2:]

    def good(self, max_distance=None, max_view_deg=None, still_only=False):
        """Observations within range and view angle (default: this track's limits)."""
        max_distance = self.max_distance if max_distance is None else max_distance
        max_view_deg = self.max_view_deg if max_view_deg is None else max_view_deg
        return [o for o in self.observations
                if o.distance <= max_distance and o.view_angle_deg <= max_view_deg
                and (o.still or not still_only)]

    def estimate(self, still_only=False):
        """(xy, facing, camera centroid, n) robust to outliers, or None."""
        obs = self.good(still_only=still_only) or self.observations
        if not obs:
            return None
        xy = np.array([o.xy for o in obs])
        median = np.median(xy, axis=0)
        keep = [o for o in obs if np.linalg.norm(o.xy - median) < 0.3] or obs
        w = np.array([1.0 / max(o.distance, 0.3) ** 2 for o in keep])
        xy = (np.array([o.xy for o in keep]) * w[:, None]).sum(0) / w.sum()
        facing = (np.array([o.facing for o in keep]) * w[:, None]).sum(0)
        facing = facing / max(np.linalg.norm(facing), 1e-9)
        cam = np.array([o.camera_xy for o in keep]).mean(0)
        return xy, facing, cam, len(keep)
