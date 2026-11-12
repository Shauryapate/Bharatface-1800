"""Face detectors behind one interface.

Two detectors, both returning :class:`Face` objects in the **original image's
pixel coordinates** with five landmarks in the same order (image-left eye,
image-right eye, nose tip, image-left mouth corner, image-right mouth corner):

``Scrfd``  InsightFace SCRFD-10G (``det_10g.onnx`` from ``buffalo_l``), run with
           ONNX Runtime. Primary detector: its landmarks produce the crops.
           Licence: non-commercial research only.
``YuNet``  OpenCV Zoo YuNet 2023mar, run with OpenCV's ``FaceDetectorYN``.
           Permissive (MIT) comparison detector for RQ2.

SCRFD's post-processing is implemented here rather than imported from the
``insightface`` package: it is anchor decoding, non-maximum suppression and
letterboxing, and as plain NumPy it can be unit-tested against hand-computed
answers. It follows the reference implementation (``insightface/detection/
scrfd``) step for step.

**Padded retry (finding D1).** Registration photos are tight crops in which the
face touches every edge, and SCRFD finds no face in most of them as shipped.
:func:`detect_with_retry` runs the detector once on the image and, only if
nothing is found, again on the image surrounded by a black border.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

LANDMARK_NAMES = ("eye_left", "eye_right", "nose", "mouth_left", "mouth_right")


@dataclass(frozen=True)
class Face:
    box: tuple[float, float, float, float]  # x1, y1, x2, y2
    landmarks: np.ndarray  # shape (5, 2), float32
    score: float

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.box
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)

    def shifted(self, dx: float, dy: float) -> Face:
        x1, y1, x2, y2 = self.box
        return Face(
            box=(x1 + dx, y1 + dy, x2 + dx, y2 + dy),
            landmarks=(self.landmarks + np.array([dx, dy], dtype=np.float32)).astype(np.float32),
            score=self.score,
        )


class Detector(Protocol):
    name: str

    def detect(self, image: np.ndarray) -> list[Face]: ...


# --------------------------------------------------------------------- shared maths


def letterbox_size(height: int, width: int, size: int) -> tuple[int, int, float]:
    """Resize a (height, width) image to fit a size×size square, keeping aspect.

    Returns ``(new_width, new_height, scale)``. The image is placed in the
    top-left corner of the square, so mapping back is a division by ``scale``.
    """
    if height <= 0 or width <= 0:
        raise ValueError("image has no pixels")
    if height / width > 1.0:
        new_height = size
        new_width = max(1, int(new_height * width / height))
    else:
        new_width = size
        new_height = max(1, int(new_width * height / width))
    return new_width, new_height, new_height / height


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    """Greedy non-maximum suppression. Returns kept indices, best score first.

    Uses the ``+1`` pixel area convention of the SCRFD reference code, so the
    results match it exactly.
    """
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        overlap = w * h / (areas[i] + areas[order[1:]] - w * h)
        order = order[np.where(overlap <= iou_threshold)[0] + 1]
    return keep


def anchor_centers(height: int, width: int, stride: int, num_anchors: int) -> np.ndarray:
    """Centres of every anchor on a feature map, in input-pixel coordinates."""
    grid = np.stack(np.mgrid[:height, :width][::-1], axis=-1).astype(np.float32)
    centers = (grid * stride).reshape(-1, 2)
    if num_anchors > 1:
        centers = np.stack([centers] * num_anchors, axis=1).reshape(-1, 2)
    return centers


def distance_to_box(centers: np.ndarray, distances: np.ndarray) -> np.ndarray:
    """(left, top, right, bottom) distances from a centre → (x1, y1, x2, y2)."""
    return np.stack(
        [
            centers[:, 0] - distances[:, 0],
            centers[:, 1] - distances[:, 1],
            centers[:, 0] + distances[:, 2],
            centers[:, 1] + distances[:, 3],
        ],
        axis=-1,
    )


def distance_to_points(centers: np.ndarray, distances: np.ndarray) -> np.ndarray:
    """Per-landmark (dx, dy) offsets from a centre → absolute points, shape (N, 5, 2)."""
    points = np.empty((len(centers), distances.shape[1] // 2, 2), dtype=np.float32)
    for k in range(points.shape[1]):
        points[:, k, 0] = centers[:, 0] + distances[:, 2 * k]
        points[:, k, 1] = centers[:, 1] + distances[:, 2 * k + 1]
    return points


def decode_scrfd(
    outputs: list[np.ndarray],
    input_height: int,
    input_width: int,
    threshold: float,
    strides: tuple[int, ...] = (8, 16, 32),
    num_anchors: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Turn SCRFD's nine raw outputs into (boxes, scores, landmarks) above threshold.

    Output order is scores×3, boxes×3, landmarks×3, one per stride; box and
    landmark outputs are distances in units of the stride.
    """
    fmc = len(strides)
    boxes_all, scores_all, points_all = [], [], []
    for index, stride in enumerate(strides):
        scores = outputs[index].reshape(-1)
        box_dist = outputs[index + fmc].reshape(-1, 4) * stride
        point_dist = outputs[index + 2 * fmc].reshape(-1, 10) * stride
        centers = anchor_centers(input_height // stride, input_width // stride, stride, num_anchors)
        positive = np.where(scores >= threshold)[0]
        if positive.size == 0:
            continue
        boxes_all.append(distance_to_box(centers, box_dist)[positive])
        scores_all.append(scores[positive])
        points_all.append(distance_to_points(centers, point_dist)[positive])
    if not scores_all:
        return (
            np.zeros((0, 4), np.float32),
            np.zeros(0, np.float32),
            np.zeros((0, 5, 2), np.float32),
        )
    return np.vstack(boxes_all), np.concatenate(scores_all), np.vstack(points_all)


# --------------------------------------------------------------------- SCRFD


class Scrfd:
    """SCRFD-10G with ONNX Runtime, single-threaded."""

    name = "scrfd_10g"

    def __init__(
        self,
        model_path: Path,
        input_size: int = 640,
        score_threshold: float = 0.5,
        nms_threshold: float = 0.4,
    ):
        # ONNX Runtime ships a telemetry component. Nothing private reaches it
        # (it reports runtime events, not inputs), and the lab container has no
        # network anyway, but this project sends nothing anywhere by policy.
        # ORT_DISABLE_TELEMETRY stops it before the runtime environment starts
        # (the image also sets it); without it, environment start-up still
        # tries to persist a device ID even when events are disabled later.
        os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")
        import onnxruntime as ort

        ort.disable_telemetry_events()
        options = ort.SessionOptions()
        # One thread per process (finding: default threading was 14x slower
        # with several workers). Parallelism comes from worker processes.
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.log_severity_level = 3
        self.session = ort.InferenceSession(
            os.fspath(model_path), options, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]
        if len(self.output_names) != 9:
            raise ValueError("expected an SCRFD model with 9 outputs (scores, boxes, landmarks)")
        self.input_size = input_size
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold

    def detect(self, image: np.ndarray) -> list[Face]:
        height, width = image.shape[:2]
        new_w, new_h, scale = letterbox_size(height, width, self.input_size)
        canvas = np.zeros((self.input_size, self.input_size, 3), dtype=np.uint8)
        canvas[:new_h, :new_w] = cv2.resize(image, (new_w, new_h))
        blob = cv2.dnn.blobFromImage(
            canvas,
            1.0 / 128.0,
            (self.input_size, self.input_size),
            (127.5, 127.5, 127.5),
            swapRB=True,
        )
        outputs = self.session.run(self.output_names, {self.input_name: blob})
        boxes, scores, points = decode_scrfd(
            outputs, self.input_size, self.input_size, self.score_threshold
        )
        if len(scores) == 0:
            return []
        boxes, points = boxes / scale, points / scale
        keep = nms(boxes, scores, self.nms_threshold)
        return [
            Face(
                box=tuple(float(v) for v in boxes[i]),
                landmarks=points[i].astype(np.float32),
                score=float(scores[i]),
            )
            for i in keep
        ]


# --------------------------------------------------------------------- YuNet


class YuNet:
    """OpenCV Zoo YuNet through ``cv2.FaceDetectorYN``."""

    name = "yunet_2023mar"

    def __init__(
        self,
        model_path: Path,
        score_threshold: float = 0.5,
        nms_threshold: float = 0.3,
        top_k: int = 50,
    ):
        self.detector = cv2.FaceDetectorYN.create(
            os.fspath(model_path), "", (320, 320), score_threshold, nms_threshold, top_k
        )

    def detect(self, image: np.ndarray) -> list[Face]:
        height, width = image.shape[:2]
        self.detector.setInputSize((width, height))
        _, rows = self.detector.detect(image)
        if rows is None:
            return []
        faces = []
        for row in rows:
            x, y, w, h = (float(v) for v in row[:4])
            faces.append(
                Face(
                    box=(x, y, x + w, y + h),
                    landmarks=np.asarray(row[4:14], dtype=np.float32).reshape(5, 2),
                    score=float(row[14]),
                )
            )
        return faces


# --------------------------------------------------------------------- retry and choice


def pad_image(image: np.ndarray, fraction: float = 0.5) -> tuple[np.ndarray, int]:
    """Surround an image with a black border of ``fraction × longest side``."""
    pad = round(fraction * max(image.shape[:2]))
    padded = cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    return padded, pad


def detect_with_retry(
    detector: Detector, image: np.ndarray, pad_fraction: float = 0.5
) -> tuple[list[Face], bool]:
    """Detect; if nothing is found, retry once on a padded copy.

    Returns ``(faces, used_padding)``. Faces found on the padded copy are shifted
    back into the original image's coordinates.
    """
    faces = detector.detect(image)
    if faces:
        return faces, False
    padded, pad = pad_image(image, pad_fraction)
    faces = detector.detect(padded)
    return [face.shifted(-pad, -pad) for face in faces], True


def select_primary(faces: list[Face]) -> int:
    """Index of the probe face: the largest box, ties broken by score.

    The plan fixes "largest face" as the probe definition (finding E5: one punch
    photo in six contains a second face, usually someone in the background).
    """
    if not faces:
        raise ValueError("no faces to choose from")
    return max(range(len(faces)), key=lambda i: (faces[i].area, faces[i].score))
