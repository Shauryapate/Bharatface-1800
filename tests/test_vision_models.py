"""Smoke tests with the real detector weights on a public-domain photograph.

The photo is NASA's portrait of astronaut Eileen Collins (public domain, as
distributed with scikit-image), verified by SHA-256. No employee image is used.
These tests skip unless the weights are installed and verified, so CI and the
model-free test container skip them; ``make test-vision`` runs them with the
weights mounted read-only and no network.
"""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from bharatface.vision import align as A
from bharatface.vision import registry
from bharatface.vision.detect import Scrfd, YuNet, detect_with_retry, select_primary

# Read at import time: the autouse fixture in conftest.py clears BF_* variables.
MODELS_ROOT = Path(os.environ.get("BF_MODELS_ROOT") or Path.home() / "bharatface-models")


def _verified(name: str) -> Path | None:
    try:
        return registry.require(MODELS_ROOT, name)
    except registry.ModelError:
        return None


SCRFD = _verified("scrfd_10g")
YUNET = _verified("yunet_2023mar")
PHOTO = _verified("astronaut_png")

needs_scrfd = pytest.mark.skipif(SCRFD is None or PHOTO is None, reason="weights not installed")
needs_yunet = pytest.mark.skipif(YUNET is None or PHOTO is None, reason="weights not installed")


@pytest.fixture(scope="module")
def photo():
    image = cv2.imread(str(PHOTO), cv2.IMREAD_COLOR)
    assert image is not None and image.shape == (512, 512, 3)
    return image


@pytest.fixture(scope="module")
def scrfd():
    return Scrfd(SCRFD)


@pytest.fixture(scope="module")
def yunet():
    return YuNet(YUNET)


def _plausible_face(landmarks: np.ndarray) -> None:
    eye_l, eye_r, nose, mouth_l, mouth_r = landmarks
    assert eye_l[0] < eye_r[0], "eyes in image order"
    assert mouth_l[0] < mouth_r[0], "mouth corners in image order"
    assert max(eye_l[1], eye_r[1]) < nose[1] < min(mouth_l[1], mouth_r[1]), "eyes, nose, mouth"


@needs_scrfd
def test_scrfd_finds_the_one_face(scrfd, photo):
    faces = scrfd.detect(photo)
    assert len(faces) == 1
    face = faces[0]
    assert face.score > 0.8
    _plausible_face(face.landmarks)
    x1, y1, x2, y2 = face.box
    assert 0 <= x1 < x2 <= 512 and 0 <= y1 < y2 <= 512


@needs_scrfd
def test_scrfd_is_deterministic(scrfd, photo):
    a, b = scrfd.detect(photo)[0], scrfd.detect(photo)[0]
    assert np.array_equal(a.landmarks, b.landmarks) and a.score == b.score


@needs_scrfd
def test_scrfd_coordinates_follow_resizing(scrfd, photo):
    """Letterbox maths: landmarks on a half-size image are half the original."""
    full = scrfd.detect(photo)[0].landmarks
    half = scrfd.detect(cv2.resize(photo, (256, 256), interpolation=cv2.INTER_AREA))[0].landmarks
    iod = float(np.linalg.norm(full[1] - full[0]))
    assert np.abs(half * 2 - full).max() < 0.08 * iod


@needs_scrfd
def test_alignment_of_a_real_face(scrfd, photo):
    face = scrfd.detect(photo)[0]
    crop = A.align(photo, face.landmarks)
    assert crop.shape == (112, 112, 3) and crop.dtype == np.uint8
    # Five real points fit a face shape: far better than the same points with
    # the nose and a mouth corner swapped, and within a quarter of the
    # template's eye distance (35 px). A smiling face is not template-perfect,
    # so the bound is relative, not a guessed constant.
    scrambled = face.landmarks[[0, 1, 3, 2, 4]]
    template_iod = float(np.linalg.norm(A.ARCFACE_TEMPLATE[1] - A.ARCFACE_TEMPLATE[0]))
    real = A.residual(face.landmarks)
    assert real < 0.25 * template_iod
    assert real < A.residual(scrambled) / 2
    geo = A.geometry(face.landmarks)
    assert abs(geo["roll_deg"]) < 20 and abs(geo["yaw_proxy"]) < 0.3


@needs_scrfd
def test_padded_retry_rescues_a_tight_crop(scrfd, photo):
    """Finding D1 reproduced on public data: cut the photo down to the face box,
    as registration photos are, then upscale it the way 160-px registrations are."""
    x1, y1, x2, y2 = (int(round(v)) for v in scrfd.detect(photo)[0].box)
    tight = cv2.resize(photo[max(0, y1) : y2, max(0, x1) : x2], (160, 160))
    faces, padded = detect_with_retry(scrfd, tight)
    assert faces, "padded retry must find the face"
    face = faces[select_primary(faces)]
    _plausible_face(face.landmarks)
    # Landmarks are reported in the tight image's own coordinates.
    assert (face.landmarks >= -40).all() and (face.landmarks <= 200).all()
    assert isinstance(padded, bool)


@needs_scrfd
def test_no_face_in_a_blank_image(scrfd):
    faces, padded = detect_with_retry(scrfd, np.full((480, 640, 3), 128, np.uint8))
    assert faces == [] and padded is True


@needs_yunet
def test_yunet_finds_the_same_face(yunet, photo):
    faces = yunet.detect(photo)
    assert len(faces) == 1
    _plausible_face(faces[0].landmarks)


@needs_yunet
@needs_scrfd
def test_detectors_agree_on_the_same_face(scrfd, yunet, photo):
    a, b = scrfd.detect(photo)[0], yunet.detect(photo)[0]
    assert A.box_iou(a.box, b.box) > 0.5
    assert A.landmark_nme(a.landmarks, b.landmarks) < 0.15


@needs_scrfd
def test_onnxruntime_telemetry_is_switched_off(monkeypatch):
    import onnxruntime

    calls = []
    original = onnxruntime.disable_telemetry_events
    monkeypatch.setattr(
        onnxruntime, "disable_telemetry_events", lambda: (calls.append(1), original())[1]
    )
    Scrfd(SCRFD)
    assert calls == [1]


@needs_scrfd
def test_runtime_start_up_writes_no_telemetry_identity(tmp_path):
    """Found in the 3a run log: environment start-up tried to persist a device
    ID before ``disable_telemetry_events`` could act. The detector must set the
    opt-out itself, so even a native run (no image ENV) stays silent."""
    import subprocess
    import sys

    home = tmp_path / "home"
    home.mkdir()
    env = {k: v for k, v in os.environ.items() if k != "ORT_DISABLE_TELEMETRY"}
    env["HOME"] = str(home)
    code = "import sys; from bharatface.vision.detect import Scrfd; Scrfd(sys.argv[1])"
    done = subprocess.run(  # noqa: S603 - fixed interpreter and code, no shell
        [sys.executable, "-c", code, str(SCRFD)],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-500:]
    assert "telemetry" not in done.stderr.lower()
    assert not any(home.iterdir()), "nothing written to the home folder"


# --------------------------------------------------------------------- recognition (phase 4)

ARCFACE = _verified("arcface_r50")
SFACE_PATH = _verified("sface_2021dec")
needs_recognizers = pytest.mark.skipif(
    SCRFD is None or PHOTO is None or ARCFACE is None or SFACE_PATH is None,
    reason="weights not installed",
)


@pytest.fixture(scope="module")
def variants(scrfd, photo):
    """Aligned crops: original, mirrored, low-resolution, darkened; noise; misaligned."""

    def crop_of(image):
        return A.align(image, scrfd.detect(image)[0].landmarks)

    crop = crop_of(photo)
    low = cv2.resize(cv2.resize(photo, (128, 128)), (512, 512))
    noise = np.random.default_rng(0).integers(0, 255, (112, 112, 3), dtype=np.uint8)
    return np.stack(
        [
            crop,
            crop_of(cv2.flip(photo, 1)),
            crop_of(low),
            crop_of(np.clip(photo * 0.5, 0, 255).astype(np.uint8)),
            noise,
            np.roll(crop, 30, axis=1),
        ]
    )


@needs_recognizers
@pytest.mark.parametrize("name", ["arcface_r50", "sface"])
def test_recogniser_separates_the_same_face_from_noise(name, variants):
    """Measured on this photo: same face 0.69-0.98, noise 0.03 / -0.17. Bounds keep margin."""
    from bharatface.vision.embed import RECOGNIZERS, load

    path = ARCFACE if name == "arcface_r50" else SFACE_PATH
    model = load(name, path)
    vectors = model.embed(variants)
    assert vectors.shape == (6, RECOGNIZERS[name].dim)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)
    sim = vectors @ vectors[0]
    assert (sim[1:4] > 0.55).all(), sim  # mirrored, low-resolution, darkened
    assert sim[4] < 0.25, sim  # noise
    assert np.array_equal(model.embed(variants[:1]), vectors[:1])  # deterministic


@needs_recognizers
def test_arcface_depends_on_alignment(variants):
    """A 30-pixel shift of the aligned crop destroys the match (measured 0.14)."""
    from bharatface.vision.embed import load

    vectors = load("arcface_r50", ARCFACE).embed(variants)
    assert vectors[5] @ vectors[0] < 0.5


@needs_recognizers
def test_arcface_batches_match_single_images(variants):
    from bharatface.vision.embed import ArcFaceOnnx

    model = ArcFaceOnnx(ARCFACE, batch_size=4)
    together = model.embed(variants)
    alone = np.concatenate([model.embed(variants[i : i + 1]) for i in range(len(variants))])
    assert np.abs(together - alone).max() < 1e-4
