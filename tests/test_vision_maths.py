"""Detector post-processing and alignment maths, against hand-computed answers.

No model, no image of a person: synthetic arrays only.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from bharatface.vision import align as A
from bharatface.vision import detect as D

# --------------------------------------------------------------------- letterbox


@pytest.mark.parametrize(
    ("h", "w", "expected"),
    [
        (640, 480, (480, 640, 1.0)),  # portrait punch photo: height fills
        (480, 640, (640, 480, 1.0)),  # landscape
        (160, 160, (640, 640, 4.0)),  # tight registration photo, upscaled
        (1440, 1080, (480, 640, 640 / 1440)),
    ],
)
def test_letterbox_size(h, w, expected):
    new_w, new_h, scale = D.letterbox_size(h, w, 640)
    assert (new_w, new_h) == expected[:2]
    assert scale == pytest.approx(expected[2])


def test_letterbox_rejects_empty_image():
    with pytest.raises(ValueError):
        D.letterbox_size(0, 10, 640)


# --------------------------------------------------------------------- NMS


def test_nms_keeps_best_of_overlapping_boxes():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], dtype=np.float32)
    scores = np.array([0.6, 0.9, 0.7], dtype=np.float32)
    assert D.nms(boxes, scores, 0.4) == [1, 2]


def test_nms_keeps_disjoint_boxes_in_score_order():
    boxes = np.array([[0, 0, 5, 5], [20, 20, 25, 25]], dtype=np.float32)
    assert D.nms(boxes, np.array([0.5, 0.8], dtype=np.float32), 0.4) == [1, 0]


def test_nms_on_nothing():
    assert D.nms(np.zeros((0, 4)), np.zeros(0), 0.4) == []


def test_nms_uses_the_reference_plus_one_area():
    # Two 10x10 boxes offset by 5 px: IoU = 6*11 / (121+121-66) = 0.375 with
    # the +1 convention (kept at 0.4), 0.333 without it.
    boxes = np.array([[0, 0, 10, 10], [5, 0, 15, 10]], dtype=np.float32)
    assert D.nms(boxes, np.array([0.9, 0.8], dtype=np.float32), 0.37) == [0]
    assert D.nms(boxes, np.array([0.9, 0.8], dtype=np.float32), 0.38) == [0, 1]


# --------------------------------------------------------------------- SCRFD decoding


def test_anchor_centers_layout():
    centers = D.anchor_centers(2, 3, 8, 2)
    assert centers.shape == (12, 2)
    # Row-major over the grid, each centre repeated once per anchor.
    assert centers[:4].tolist() == [[0, 0], [0, 0], [8, 0], [8, 0]]
    assert centers[-1].tolist() == [16, 8]


def test_distance_to_box_and_points():
    centers = np.array([[100.0, 50.0]], dtype=np.float32)
    box = D.distance_to_box(centers, np.array([[10, 20, 30, 40]], dtype=np.float32))
    assert box.tolist() == [[90, 30, 130, 90]]
    pts = D.distance_to_points(centers, np.arange(10, dtype=np.float32).reshape(1, 10))
    assert pts[0, 0].tolist() == [100, 51]
    assert pts[0, 4].tolist() == [108, 59]


def _fake_scrfd_outputs(size: int, hit_stride: int, hit_index: int, score: float):
    """Nine outputs, all zero, with one anchor above threshold."""
    outputs = []
    sizes = {s: (size // s) * (size // s) * 2 for s in (8, 16, 32)}
    for kind, width in (("score", 1), ("box", 4), ("kps", 10)):
        for stride in (8, 16, 32):
            arr = np.zeros((sizes[stride], width), dtype=np.float32)
            if stride == hit_stride:
                if kind == "score":
                    arr[hit_index, 0] = score
                elif kind == "box":
                    arr[hit_index] = [1, 1, 1, 1]  # one stride in every direction
                else:
                    arr[hit_index] = [0, 0] * 5
            outputs.append(arr)
    return outputs


def test_decode_scrfd_finds_the_one_positive_anchor():
    outputs = _fake_scrfd_outputs(64, 16, hit_index=2 * (1 * 4 + 2), score=0.9)
    boxes, scores, points = D.decode_scrfd(outputs, 64, 64, threshold=0.5)
    assert scores.tolist() == pytest.approx([0.9])
    # Grid cell (row 1, col 2) at stride 16 → centre (32, 16); box ±16 px.
    assert boxes.tolist() == [[16, 0, 48, 32]]
    assert points.shape == (1, 5, 2)
    assert points[0, 0].tolist() == [32, 16]


def test_decode_scrfd_below_threshold_is_empty():
    outputs = _fake_scrfd_outputs(64, 8, hit_index=0, score=0.3)
    boxes, scores, points = D.decode_scrfd(outputs, 64, 64, threshold=0.5)
    assert len(scores) == 0 and boxes.shape == (0, 4) and points.shape == (0, 5, 2)


# --------------------------------------------------------------------- retry and choice


class _FindOnlyWhenPadded:
    name = "fake"

    def __init__(self):
        self.calls = 0

    def detect(self, image):
        self.calls += 1
        if self.calls == 1:
            return []
        lm = np.array([[60, 60], [80, 60], [70, 70], [62, 80], [78, 80]], dtype=np.float32)
        return [D.Face(box=(50, 50, 90, 90), landmarks=lm, score=0.8)]


def test_padded_retry_shifts_back_to_original_coordinates():
    image = np.zeros((40, 40, 3), dtype=np.uint8)
    faces, padded = D.detect_with_retry(_FindOnlyWhenPadded(), image, pad_fraction=0.5)
    assert padded is True
    # pad = 0.5 * 40 = 20 px on every side
    assert faces[0].box == (30, 30, 70, 70)
    assert faces[0].landmarks[0].tolist() == [40, 40]


def test_no_retry_when_the_first_pass_succeeds():
    detector = _FindOnlyWhenPadded()
    detector.calls = 1  # next call finds a face
    faces, padded = D.detect_with_retry(detector, np.zeros((40, 40, 3), np.uint8))
    assert padded is False and detector.calls == 2


def test_pad_image_size():
    padded, pad = D.pad_image(np.zeros((100, 60, 3), np.uint8), 0.5)
    assert pad == 50
    assert padded.shape == (200, 160, 3)


def _face(box, score=0.9):
    return D.Face(box=box, landmarks=np.zeros((5, 2), np.float32), score=score)


def test_primary_face_is_the_largest():
    faces = [_face((0, 0, 10, 10), 0.99), _face((0, 0, 50, 50), 0.6), _face((0, 0, 20, 20))]
    assert D.select_primary(faces) == 1


def test_primary_face_tie_broken_by_score():
    assert D.select_primary([_face((0, 0, 10, 10), 0.6), _face((5, 5, 15, 15), 0.9)]) == 1


def test_primary_needs_a_face():
    with pytest.raises(ValueError):
        D.select_primary([])


# --------------------------------------------------------------------- Umeyama


def _transform(points, angle_deg, scale, tx, ty):
    a = math.radians(angle_deg)
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    return (scale * points @ rot.T) + np.array([tx, ty])


def test_umeyama_recovers_a_known_similarity():
    src = A.ARCFACE_TEMPLATE.astype(np.float64)
    dst = _transform(src, angle_deg=17, scale=2.5, tx=30, ty=-12)
    matrix = A.umeyama(src, dst)
    mapped = np.hstack([src, np.ones((5, 1))]) @ matrix.T
    assert np.allclose(mapped, dst, atol=1e-6)


def test_umeyama_maps_template_to_itself():
    matrix = A.umeyama(A.ARCFACE_TEMPLATE, A.ARCFACE_TEMPLATE)
    assert np.allclose(matrix, [[1, 0, 0], [0, 1, 0]], atol=1e-6)


def test_umeyama_never_reflects():
    mirrored = A.ARCFACE_TEMPLATE.copy()
    mirrored[:, 0] = 112 - mirrored[:, 0]
    matrix = A.umeyama(mirrored, A.ARCFACE_TEMPLATE)
    assert np.linalg.det(matrix[:, :2]) > 0  # rotation + scale, no mirror


def test_umeyama_rejects_degenerate_points():
    with pytest.raises(ValueError):
        A.umeyama(np.ones((5, 2)), A.ARCFACE_TEMPLATE)
    with pytest.raises(ValueError):
        A.umeyama(np.ones((4, 2)), A.ARCFACE_TEMPLATE)


# --------------------------------------------------------------------- warping


def test_align_puts_marked_landmarks_on_the_template():
    """Draw five dots, align on them, and find the dots at the template positions."""
    image = np.zeros((400, 300, 3), dtype=np.uint8)
    landmarks = _transform(A.ARCFACE_TEMPLATE.astype(np.float64), 10, 2.0, 60, 90)
    for x, y in landmarks:
        image[round(y) - 1 : round(y) + 2, round(x) - 1 : round(x) + 2] = 255
    crop = A.align(image, landmarks.astype(np.float32))
    assert crop.shape == (112, 112, 3)
    for tx, ty in A.ARCFACE_TEMPLATE:
        patch = crop[round(ty) - 1 : round(ty) + 2, round(tx) - 1 : round(tx) + 2]
        assert patch.max() > 100, (tx, ty)


def test_align_fills_outside_the_image_with_black():
    image = np.full((60, 60, 3), 200, dtype=np.uint8)
    # A small face near the top-left corner: crop pixel (0, 0) maps to image
    # (-5, -5), outside the image, so it must be black; the crop centre is inside.
    landmarks = A.ARCFACE_TEMPLATE / 4 - 5
    crop = A.align(image, landmarks)
    assert crop[0, 0].tolist() == [0, 0, 0]
    assert crop[56, 56].tolist() == [200, 200, 200]


def test_residual_is_zero_for_a_perfect_face_shape():
    shape = _transform(A.ARCFACE_TEMPLATE.astype(np.float64), -25, 0.7, 5, 5)
    assert A.residual(shape) == pytest.approx(0.0, abs=1e-4)


def test_residual_grows_with_distortion():
    distorted = A.ARCFACE_TEMPLATE.copy()
    distorted[2] += [20, 0]  # nose pushed sideways
    assert A.residual(distorted) > 3.0


# --------------------------------------------------------------------- geometry


def test_geometry_of_a_level_frontal_face():
    g = A.geometry(A.ARCFACE_TEMPLATE)
    assert g["iod_px"] == pytest.approx(35.24, abs=0.01)
    assert abs(g["roll_deg"]) < 0.5
    assert abs(g["yaw_proxy"]) < 0.02


def test_geometry_roll_sign():
    rolled = _transform(A.ARCFACE_TEMPLATE.astype(np.float64), 20, 1, 0, 0)
    assert A.geometry(rolled)["roll_deg"] == pytest.approx(
        20 + A.geometry(A.ARCFACE_TEMPLATE)["roll_deg"], abs=1e-3
    )


def test_geometry_yaw_sign_and_scale_invariance():
    turned = A.ARCFACE_TEMPLATE.copy()
    turned[2, 0] += 10  # nose towards the image-right eye
    yaw = A.geometry(turned)["yaw_proxy"]
    assert yaw > 0.25
    assert A.geometry(turned * 3)["yaw_proxy"] == pytest.approx(yaw, abs=1e-6)


def test_geometry_with_coincident_eyes():
    assert A.geometry(np.zeros((5, 2)))["iod_px"] == 0.0


# --------------------------------------------------------------------- agreement


def test_landmark_nme():
    a = A.ARCFACE_TEMPLATE
    assert A.landmark_nme(a, a) == 0.0
    shifted = a + np.array([3.524, 0], dtype=np.float32)  # 10 % of the eye distance
    assert A.landmark_nme(a, shifted) == pytest.approx(0.1, abs=1e-3)


def test_box_iou():
    assert A.box_iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert A.box_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert A.box_iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)
