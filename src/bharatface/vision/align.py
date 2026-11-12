"""Five-point face alignment to the 112×112 ArcFace template.

Every recognition model this project benchmarks (``buffalo_l``'s ArcFace R50,
SFace, EdgeFace) expects a 112×112 face whose eyes, nose and mouth corners sit
at fixed positions. Alignment finds the **similarity transform** (rotation,
uniform scale, translation — no shear, no stretch) that moves the five detected
landmarks as close as possible to those positions, in the least-squares sense,
and warps the image with it.

The transform is estimated with Umeyama's closed-form method (the same
estimator as ``skimage.transform.SimilarityTransform``, which InsightFace's
``norm_crop`` uses), so crops match what the models were trained on. It is
implemented here in NumPy so it can be tested exactly and needs no extra
dependency.

The module also derives pose **geometry** from the landmarks — eye distance,
roll, a yaw proxy — which later studies use as capture-condition covariates
(RQ3, RQ7) without reading any image again.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

CROP_SIZE = 112

# InsightFace "arcface" destination points for a 112×112 crop, in the order
# eye_left, eye_right, nose, mouth_left, mouth_right (image left/right).
ARCFACE_TEMPLATE = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


def umeyama(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Least-squares similarity transform mapping ``src`` points onto ``dst``.

    Returns a 2×3 matrix ``M`` such that ``dst ≈ M @ [x, y, 1]``. Reflections are
    excluded, so a mirrored set of landmarks is not "corrected" into a valid face.
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2:
        raise ValueError("src and dst must both be (N, 2)")
    num, dim = src.shape
    src_mean, dst_mean = src.mean(axis=0), dst.mean(axis=0)
    src_c, dst_c = src - src_mean, dst - dst_mean
    covariance = dst_c.T @ src_c / num

    signs = np.ones(dim)
    if np.linalg.det(covariance) < 0:
        signs[dim - 1] = -1
    u, s, vt = np.linalg.svd(covariance)
    rank = np.linalg.matrix_rank(covariance)
    if rank == 0:
        raise ValueError("degenerate landmarks: all points coincide")

    rotation = np.eye(dim)
    if rank == dim - 1:
        if np.linalg.det(u) * np.linalg.det(vt) > 0:
            rotation = u @ vt
        else:
            saved = signs[dim - 1]
            signs[dim - 1] = -1
            rotation = u @ np.diag(signs) @ vt
            signs[dim - 1] = saved
    else:
        rotation = u @ np.diag(signs) @ vt

    variance = src_c.var(axis=0).sum()
    if variance == 0:
        raise ValueError("degenerate landmarks: no spread")
    scale = (s @ signs) / variance
    matrix = np.zeros((2, 3))
    matrix[:, :2] = scale * rotation
    matrix[:, 2] = dst_mean - scale * (rotation @ src_mean)
    return matrix


def align(image: np.ndarray, landmarks: np.ndarray, size: int = CROP_SIZE) -> np.ndarray:
    """Warp ``image`` so its five landmarks land on the ArcFace template.

    Pixels that fall outside the source image are black, as in InsightFace's
    reference ``norm_crop``; this matters for tight registration photos, where
    part of the crop lies beyond the original edge.
    """
    template = ARCFACE_TEMPLATE * (size / CROP_SIZE)
    matrix = umeyama(np.asarray(landmarks, dtype=np.float32), template)
    return cv2.warpAffine(image, matrix, (size, size), borderValue=0.0)


def residual(landmarks: np.ndarray, size: int = CROP_SIZE) -> float:
    """Mean distance (pixels in the crop) between warped landmarks and the template.

    A large residual means the five points do not fit any face shape well — a
    useful signal of a bad detection that costs nothing to compute.
    """
    template = ARCFACE_TEMPLATE * (size / CROP_SIZE)
    matrix = umeyama(np.asarray(landmarks, dtype=np.float32), template)
    points = np.hstack([np.asarray(landmarks, dtype=np.float64), np.ones((5, 1))])
    warped = points @ matrix.T
    return float(np.linalg.norm(warped - template, axis=1).mean())


def geometry(landmarks: np.ndarray) -> dict[str, float]:
    """Pose covariates from five landmarks, in the original image.

    * ``iod_px`` — inter-ocular distance in pixels: a face-size measure.
    * ``roll_deg`` — tilt of the eye line; 0 is level, positive is clockwise.
    * ``yaw_proxy`` — how far the nose sits from the eye midpoint, along the eye
      line, as a fraction of the eye distance. 0 is frontal; around ±0.5 is a
      strong turn. It is a proxy, not an angle: it needs no 3-D model.
    """
    points = np.asarray(landmarks, dtype=np.float64)
    eye_left, eye_right, nose = points[0], points[1], points[2]
    eye_vector = eye_right - eye_left
    iod = float(np.linalg.norm(eye_vector))
    if iod == 0:
        return {"iod_px": 0.0, "roll_deg": 0.0, "yaw_proxy": 0.0}
    roll = math.degrees(math.atan2(eye_vector[1], eye_vector[0]))
    unit = eye_vector / iod
    midpoint = (eye_left + eye_right) / 2
    yaw = float(np.dot(nose - midpoint, unit) / iod)
    return {"iod_px": iod, "roll_deg": roll, "yaw_proxy": yaw}


def landmark_nme(a: np.ndarray, b: np.ndarray) -> float:
    """Mean landmark distance between two detections, divided by eye distance.

    Used to measure how closely two detectors agree on the same face. Dividing
    by the eye distance makes the number independent of face size.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    iod = float(np.linalg.norm(a[1] - a[0]))
    if iod == 0:
        return float("inf")
    return float(np.linalg.norm(a - b, axis=1).mean() / iod)


def box_iou(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    """Intersection over union of two (x1, y1, x2, y2) boxes."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0
