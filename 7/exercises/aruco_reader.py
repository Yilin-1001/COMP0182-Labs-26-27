"""Your ArUco detector for the Lab 7 camera."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray


def detect_markers(
    image: NDArray[np.uint8],
    dictionary_name: str,
) -> tuple[list[int], list[NDArray[np.float32]]]:
    """Find the ArUco markers in one camera frame.

    Inputs:
        ``image`` is a BGR array of shape (height, width, 3).
        ``dictionary_name`` names an OpenCV dictionary such as DICT_4X4_50.
        The caller validates the image and dictionary before calling you.

    Return:
        Two lists containing Python integer IDs and corresponding OpenCV
        corner arrays of shape (1, 4, 2). Sort by ID and keep each marker's
        corners with its ID. Return ([], []) when no marker is visible.
        Return any ID the dictionary recognises. The caller looks up labels.
    """
    import cv2
    import numpy as np

    # load the configured opencv aruco dictionary
    # e.g. "DICT_4X4_50" -> cv2.aruco.DICT_4X4_50 (an integer constant)
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary_name))

    # detect markers in this image using the aruco api on the lab machine
    # OpenCV 4.7+ uses cv2.aruco.ArucoDetector; the lab machine (OpenCV 4.5.x)
    # only has the older detectMarkers() function, so support both.
    if hasattr(cv2.aruco, "ArucoDetector"):
        detector = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
        corners, ids, _rejected = detector.detectMarkers(image)
    else:
        parameters = cv2.aruco.DetectorParameters_create()
        corners, ids, _rejected = cv2.aruco.detectMarkers(
            image, dictionary, parameters=parameters)

    # no marker visible: OpenCV returns ids=None
    if ids is None or len(ids) == 0:
        return [], []

    # keep the ids and corner arrays paired when sorting
    # ids is an (N, 1) numpy array; convert each to a plain Python int and
    # zip it with its own (1, 4, 2) corner array so sorting cannot mix them up
    pairs = sorted(
        zip((int(marker_id) for marker_id in ids.flatten()), corners),
        key=lambda pair: pair[0],
    )
    sorted_ids = [marker_id for marker_id, _ in pairs]
    sorted_corners = [
        np.asarray(corner, dtype=np.float32).reshape(1, 4, 2) for _, corner in pairs
    ]
    return sorted_ids, sorted_corners
