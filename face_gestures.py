"""
Real-time face gesture detection for up to three people at once.

Uses MediaPipe's FaceLandmarker (Tasks API) to extract, per face per frame:
  * 478 face landmarks
  * 52 ARKit-style blendshape scores (already normalised 0..1)
  * a 4x4 facial transformation matrix (head pose in canonical face space)

Detected per person:
  Eyes closed (per eye)  <- 'eyeBlinkLeft' / 'eyeBlinkRight' blendshapes
  Mouth open             <- 'jawOpen' blendshape
  Tongue out             <- HSV colour heuristic inside the inner-lip polygon
  Head roll / pitch / yaw<- decomposed from the transformation matrix
  Apparent gender        <- InsightFace genderage.onnx, voted over the track

Faces are tracked between frames so each person keeps a stable id (#1, #2, #3)
and their own independent gesture states -- MediaPipe itself returns faces in
no guaranteed order.

Usage:
    python face_gestures.py                 # default webcam, up to 3 faces
    python face_gestures.py --camera 1      # pick a camera
    python face_gestures.py --max-faces 1   # single-face mode
    python face_gestures.py --show-mesh     # overlay landmark contours
    python face_gestures.py --no-gender     # skip gender estimation
    python face_gestures.py --no-mirror     # disable selfie mirroring

Keys:
    q / ESC  quit          m    toggle mirror
    d  toggle mesh         TAB  focus the next face
    h  toggle HUD
"""

from __future__ import annotations

import argparse
import math
import sys
import time
import urllib.request
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------

MODEL_FILENAME = "face_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)

# InsightFace's genderage net (from the buffalo_l pack): 96x96 face crop in,
# [female_logit, male_logit, age/100] out. ~1.3 MB.
GENDER_MODEL_FILENAME = "genderage.onnx"
GENDER_MODEL_URL = (
    "https://huggingface.co/public-data/insightface/resolve/main/"
    "models/buffalo_l/genderage.onnx"
)

MAX_FACES_SUPPORTED = 3


def ensure_file(path: Path, url: str, what: str) -> Path:
    """Download a model file on first run. Raises RuntimeError on failure."""
    if path.exists():
        return path
    print(f"Downloading {what} -> {path} ...", file=sys.stderr)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(path)
    except Exception as exc:  # noqa: BLE001 - surface any download failure clearly
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"could not download {what}: {exc}\nFetch it manually from:\n  {url}")
    print(f"{what} ready.", file=sys.stderr)
    return path


# --------------------------------------------------------------------------
# Landmark index sets (MediaPipe canonical face topology, 478 points).
# Left/right are from the SUBJECT's point of view, not the viewer's.
# --------------------------------------------------------------------------

RIGHT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
LEFT_EYE = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466]
OUTER_LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
# Closed ring around the mouth aperture - this is the region searched for a tongue.
INNER_LIPS = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191]
FACE_OVAL = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379,
    378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127,
    162, 21, 54, 103, 67, 109,
]


# --------------------------------------------------------------------------
# Tuning
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Config:
    """Detection thresholds.

    Every gesture uses a two-level (Schmitt trigger) threshold: a gesture turns
    ON above ``on`` and only turns OFF once it drops below ``off``. The gap
    between the two stops states flickering when a score hovers at the boundary.
    """

    # Blendshape scores, 0..1.
    eye_closed_on: float = 0.50
    eye_closed_off: float = 0.35
    mouth_open_on: float = 0.30
    mouth_open_off: float = 0.18

    # Fraction of the mouth aperture that must look like tongue.
    tongue_on: float = 0.14
    tongue_off: float = 0.07
    # The tongue test is meaningless with a shut mouth, so gate it on jawOpen.
    tongue_min_jaw: float = 0.20

    # Head pose, degrees.
    roll_on: float = 12.0
    roll_off: float = 8.0
    pitch_on: float = 15.0
    pitch_off: float = 10.0
    yaw_on: float = 18.0
    yaw_off: float = 12.0

    # Exponential smoothing factor for scores: higher = snappier but noisier.
    smoothing: float = 0.45

    # Frame-to-frame face tracking.
    track_match_dist: float = 0.9   # max centroid jump, in face widths
    track_max_missing: int = 12     # frames a track survives without a match

    # Gender barely changes from frame to frame, so classify every Nth frame of
    # a track and average the result over a window rather than re-deciding it
    # constantly. Cheap, and it stops the label flickering on marginal faces.
    gender_interval: int = 6
    gender_window: int = 30


# --------------------------------------------------------------------------
# Signal helpers
# --------------------------------------------------------------------------


class Smoothed:
    """Exponential moving average, to take the jitter out of per-frame scores."""

    def __init__(self, alpha: float) -> None:
        self.alpha = alpha
        self.value = 0.0
        self._primed = False

    def update(self, sample: float) -> float:
        if not self._primed:
            self.value = sample
            self._primed = True
        else:
            self.value += self.alpha * (sample - self.value)
        return self.value


class Trigger:
    """Two-threshold latch: turns on at ``on``, off only below ``off``."""

    def __init__(self, on: float, off: float) -> None:
        self.on = on
        self.off = off
        self.active = False

    def update(self, value: float) -> bool:
        self.active = value > self.on if not self.active else value >= self.off
        return self.active


@dataclass
class Gesture:
    """One detectable state: its smoothed score, latch, and display text."""

    label: str
    on: float
    off: float
    alpha: float
    unit: str = ""  # "" for 0..1 scores, "deg" for angles
    _smooth: Smoothed = field(init=False)
    _trigger: Trigger = field(init=False)

    def __post_init__(self) -> None:
        self._smooth = Smoothed(self.alpha)
        self._trigger = Trigger(self.on, self.off)

    def update(self, raw: float) -> tuple[bool, float]:
        score = self._smooth.update(raw)
        # Angles latch on magnitude; a -20 deg roll is as much a tilt as +20.
        return self._trigger.update(abs(score)), score

    @property
    def active(self) -> bool:
        return self._trigger.active

    @property
    def score(self) -> float:
        return self._smooth.value

    @property
    def confidence(self) -> float:
        """Score mapped to 0..1 for the HUD bar."""
        if self.unit == "deg":
            # Full bar at twice the trigger angle.
            return min(1.0, abs(self.score) / (self.on * 2.0))
        return min(1.0, max(0.0, self.score))


def make_gestures(config: Config) -> dict[str, Gesture]:
    """Build a fresh gesture set. Every tracked face gets its own."""
    a = config.smoothing
    return {
        "left_eye": Gesture("Left eye closed", config.eye_closed_on, config.eye_closed_off, a),
        "right_eye": Gesture("Right eye closed", config.eye_closed_on, config.eye_closed_off, a),
        "mouth": Gesture("Mouth open", config.mouth_open_on, config.mouth_open_off, a),
        "tongue": Gesture("Tongue out", config.tongue_on, config.tongue_off, a),
        "roll": Gesture("Head roll", config.roll_on, config.roll_off, a, unit="deg"),
        "pitch": Gesture("Head pitch", config.pitch_on, config.pitch_off, a, unit="deg"),
        "yaw": Gesture("Head yaw", config.yaw_on, config.yaw_off, a, unit="deg"),
    }


# --------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------


def decompose_head_pose(matrix: np.ndarray) -> tuple[float, float, float]:
    """Convert a 4x4 facial transformation matrix to (pitch, yaw, roll) degrees.

    The matrix carries scale as well as rotation, so each basis column is
    normalised before the Euler angles are read off (XYZ order).

    Returns angles in the subject's frame:
        pitch  +up   / -down      (nodding)
        yaw    +left / -right     (shaking "no")
        roll   +tilt toward the subject's right shoulder
    """
    rot = np.array(matrix, dtype=np.float64)[:3, :3]

    # Strip scale so the columns form a proper rotation basis.
    for i in range(3):
        norm = np.linalg.norm(rot[:, i])
        if norm > 1e-9:
            rot[:, i] /= norm

    sy = math.hypot(rot[0, 0], rot[1, 0])
    if sy > 1e-6:
        x = math.atan2(rot[2, 1], rot[2, 2])
        y = math.atan2(-rot[2, 0], sy)
        z = math.atan2(rot[1, 0], rot[0, 0])
    else:
        # Gimbal lock: yaw is +/-90 deg and roll cannot be separated from pitch.
        x = math.atan2(-rot[1, 2], rot[1, 1])
        y = math.atan2(-rot[2, 0], sy)
        z = 0.0

    pitch, yaw, roll = math.degrees(x), math.degrees(y), math.degrees(z)
    # Pitch is negated to match the "+ = up" convention; yaw and roll already
    # match. (Verified by feeding in images rotated by known angles and by
    # cross-checking against landmark depth.)
    return -pitch, yaw, roll


def tongue_ratio(frame_bgr: np.ndarray, points: np.ndarray) -> float:
    """Fraction of the mouth aperture whose colour looks like tongue.

    MediaPipe has no tongue landmark or blendshape, so this falls back to
    colour. Inside an open mouth there are three things to tell apart:

        tongue      - pink/red: saturated, mid brightness
        teeth       - white:    desaturated, bright
        oral cavity - shadow:   dark

    Only the first survives the filter below. This is a heuristic: strong
    coloured lighting or a lipstick-heavy frame can fool it, which is why the
    caller gates it on the mouth actually being open.
    """
    height, width = frame_bgr.shape[:2]
    x, y, w, h = cv2.boundingRect(points)
    if w < 8 or h < 8:
        return 0.0

    # Clip the ROI to the frame; landmarks can sit slightly outside it.
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(width, x + w), min(height, y + h)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return 0.0

    mask = np.zeros((height, width), np.uint8)
    cv2.fillPoly(mask, [points], 255)
    # Pull the mask in off the lips, whose own colour would otherwise count.
    mask = cv2.erode(mask, np.ones((5, 5), np.uint8), iterations=1)

    roi_mask = mask[y0:y1, x0:x1]
    total = int(cv2.countNonZero(roi_mask))
    if total < 40:
        return 0.0

    hsv = cv2.cvtColor(frame_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]

    # Red/pink straddles the 0/180 wrap-around of OpenCV's hue scale.
    is_pink = ((hue <= 20) | (hue >= 165)) & (sat >= 70) & (val >= 50)
    matched = int(np.count_nonzero(is_pink & (roi_mask > 0)))
    return matched / total


def face_bbox(points: np.ndarray) -> tuple[float, float, float, float]:
    """Axis-aligned (x0, y0, x1, y1) around a face's landmarks."""
    x0, y0 = points.min(axis=0)
    x1, y1 = points.max(axis=0)
    return float(x0), float(y0), float(x1), float(y1)


# --------------------------------------------------------------------------
# Gender
# --------------------------------------------------------------------------

GENDER_INPUT = 96
# InsightFace crops a square 1.5x the longer bbox side, centred on the face.
GENDER_CROP_SCALE = 1.5


class GenderClassifier:
    """Predicts *apparent* gender from a face crop.

    This is a two-way image classifier: it reports how a face reads to a model
    trained on labelled photographs. It is not a readout of anyone's actual
    gender, and it is least accurate on the people most often misread by such
    models. Treat the output as a guess with a confidence attached -- which is
    why the HUD always shows the probability next to the label.
    """

    LABELS = ("Female", "Male")  # index order fixed by the model's output

    def __init__(self, model_path: Path) -> None:
        self._net = cv2.dnn.readNetFromONNX(str(model_path))

    def predict(self, frame_bgr: np.ndarray, bbox: tuple[float, float, float, float]) -> tuple[int, float]:
        """Returns (label index, probability). Pass the unmirrored frame."""
        x0, y0, x1, y1 = bbox
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        side = max(x1 - x0, y1 - y0) * GENDER_CROP_SCALE
        if side < 1.0:
            return 0, 0.0

        # Map that square onto the model's input. warpAffine zero-pads anything
        # off the edge of the frame, so faces at the border need no clipping.
        scale = GENDER_INPUT / side
        affine = np.array(
            [[scale, 0.0, GENDER_INPUT / 2.0 - scale * cx],
             [0.0, scale, GENDER_INPUT / 2.0 - scale * cy]],
            dtype=np.float32,
        )
        crop = cv2.warpAffine(frame_bgr, affine, (GENDER_INPUT, GENDER_INPUT), borderValue=(0, 0, 0))

        blob = cv2.dnn.blobFromImage(crop, 1.0, (GENDER_INPUT, GENDER_INPUT), (0.0, 0.0, 0.0), swapRB=True)
        self._net.setInput(blob)
        pred = self._net.forward()[0]  # [female_logit, male_logit, age/100]

        logits = pred[:2].astype(np.float64)
        exp = np.exp(logits - logits.max())
        probs = exp / exp.sum()
        index = int(np.argmax(probs))
        return index, float(probs[index])


class GenderEstimate:
    """Averages a track's gender predictions over its recent history.

    A single frame's call is noisy -- a blink or a head turn can flip it. Since
    the attribute doesn't change while someone stays in shot, averaging over the
    track gives a far steadier label than classifying frame by frame.
    """

    def __init__(self, window: int) -> None:
        self._p_male: deque[float] = deque(maxlen=window)

    def add(self, index: int, prob: float) -> None:
        # Store everything as P(male) so the votes average cleanly.
        self._p_male.append(prob if index == 1 else 1.0 - prob)

    @property
    def known(self) -> bool:
        return len(self._p_male) > 0

    @property
    def samples(self) -> int:
        return len(self._p_male)

    @property
    def _mean_male(self) -> float:
        return sum(self._p_male) / len(self._p_male)

    @property
    def label(self) -> str:
        if not self.known:
            return "?"
        return GenderClassifier.LABELS[1 if self._mean_male >= 0.5 else 0]

    @property
    def confidence(self) -> float:
        if not self.known:
            return 0.0
        mean = self._mean_male
        return max(mean, 1.0 - mean)


# --------------------------------------------------------------------------
# Tracking
# --------------------------------------------------------------------------


@dataclass
class Detection:
    """One face as MediaPipe reported it this frame."""

    points: np.ndarray
    blend: dict[str, float]
    matrix: np.ndarray | None
    bbox: tuple[float, float, float, float]
    center: np.ndarray
    width: float


class FaceTrack:
    """One person, followed across frames.

    Holds its own gesture set and gender vote, so two people blinking
    independently never share state.
    """

    def __init__(self, track_id: int, config: Config) -> None:
        self.track_id = track_id
        self.gestures = make_gestures(config)
        self.gender = GenderEstimate(config.gender_window)
        self.points: np.ndarray | None = None
        self.bbox: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
        self.center = np.zeros(2, dtype=np.float32)
        self.width = 0.0
        self.missing = 0
        self.seen = 0
        self._since_gender = 0

    @property
    def visible(self) -> bool:
        return self.missing == 0

    def mark_missing(self) -> None:
        self.missing += 1
        # Decay toward zero so states release when the face is lost, rather
        # than latching on a stale reading.
        for gesture in self.gestures.values():
            gesture.update(0.0)

    def wants_gender(self, interval: int) -> bool:
        """True on the first sighting, then once every ``interval`` frames."""
        due = self._since_gender <= 0
        self._since_gender = interval - 1 if due else self._since_gender - 1
        return due


class FaceTracker:
    """Assigns stable ids to faces across frames.

    MediaPipe returns faces in no guaranteed order, so face[0] this frame need
    not be face[0] the next. Without this, two people's gesture states would
    swap the moment the model reordered them. Matching is nearest-centroid,
    gated by a jump limit scaled to face width, which is plenty for three
    people who aren't teleporting.
    """

    def __init__(self, config: Config) -> None:
        self.config = config
        self._tracks: list[FaceTrack] = []
        self._next_id = 1

    @property
    def tracks(self) -> list[FaceTrack]:
        return self._tracks

    def update(self, detections: list[Detection]) -> list[tuple[FaceTrack, Detection]]:
        """Match detections to tracks. Returns this frame's (track, detection) pairs."""
        pairs: list[tuple[float, int, int]] = []
        for ti, track in enumerate(self._tracks):
            for di, det in enumerate(detections):
                dist = float(np.linalg.norm(det.center - track.center))
                if dist <= self.config.track_match_dist * max(det.width, 1.0):
                    pairs.append((dist, ti, di))

        # Greedy nearest-first assignment. With <=3 faces the optimal matching
        # and the greedy one agree in every case that isn't already ambiguous.
        pairs.sort(key=lambda p: p[0])
        taken_tracks: set[int] = set()
        taken_dets: set[int] = set()
        matched: list[tuple[FaceTrack, Detection]] = []
        for _dist, ti, di in pairs:
            if ti in taken_tracks or di in taken_dets:
                continue
            taken_tracks.add(ti)
            taken_dets.add(di)
            matched.append((self._tracks[ti], detections[di]))

        # Existing tracks nobody matched: this person has gone (or was missed).
        # Run this before adding new tracks, so the indices still line up.
        for ti, track in enumerate(self._tracks):
            if ti not in taken_tracks:
                track.mark_missing()

        # Detections nobody matched: a new person walked in.
        for di, det in enumerate(detections):
            if di in taken_dets:
                continue
            track = FaceTrack(self._next_id, self.config)
            self._next_id += 1
            self._tracks.append(track)
            matched.append((track, det))

        for track, det in matched:
            track.missing = 0
            track.seen += 1
            track.points = det.points
            track.bbox = det.bbox
            track.center = det.center
            track.width = det.width

        self._tracks = [t for t in self._tracks if t.missing <= self.config.track_max_missing]
        # Id order, so the HUD and TAB cycling don't reshuffle as people move.
        matched.sort(key=lambda pair: pair[0].track_id)
        return matched


# --------------------------------------------------------------------------
# Detector
# --------------------------------------------------------------------------


class FaceGestureDetector:
    """Wraps FaceLandmarker and turns one frame into per-person gesture states."""

    def __init__(
        self,
        model_path: Path,
        config: Config,
        max_faces: int = MAX_FACES_SUPPORTED,
        gender: GenderClassifier | None = None,
    ) -> None:
        self.config = config
        self.gender = gender
        options = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=max_faces,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._last_ts = -1
        self._tracker = FaceTracker(config)

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> "FaceGestureDetector":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def detect(self, frame_bgr: np.ndarray) -> list[FaceTrack]:
        """Run the model and update every face. Returns the visible tracks.

        Pass the camera frame *unmirrored*. MediaPipe reads handedness from the
        image, so a mirrored frame makes it label the subject's right eye as the
        left one and flips the sign of yaw and roll. Detecting on the original
        frame keeps every label and angle anatomically true to the person; mirror
        afterwards for display only.
        """
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # VIDEO mode demands strictly increasing timestamps.
        ts = int(time.perf_counter() * 1000)
        if ts <= self._last_ts:
            ts = self._last_ts + 1
        self._last_ts = ts

        result = self._landmarker.detect_for_video(image, ts)
        height, width = frame_bgr.shape[:2]

        detections: list[Detection] = []
        for i, landmarks in enumerate(result.face_landmarks or []):
            points = np.array(
                [(lm.x * width, lm.y * height) for lm in landmarks], dtype=np.float32
            )
            blend = {}
            if result.face_blendshapes and i < len(result.face_blendshapes):
                blend = {c.category_name: c.score for c in result.face_blendshapes[i]}
            matrix = None
            if result.facial_transformation_matrixes and i < len(result.facial_transformation_matrixes):
                matrix = result.facial_transformation_matrixes[i]

            bbox = face_bbox(points)
            detections.append(
                Detection(
                    points=points,
                    blend=blend,
                    matrix=matrix,
                    bbox=bbox,
                    center=np.array([(bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0], np.float32),
                    width=max(bbox[2] - bbox[0], 1.0),
                )
            )

        matched = self._tracker.update(detections)
        for track, det in matched:
            self._update_track(track, det, frame_bgr)
        return [track for track, _det in matched]

    def _update_track(self, track: FaceTrack, det: Detection, frame_bgr: np.ndarray) -> None:
        track.gestures["left_eye"].update(det.blend.get("eyeBlinkLeft", 0.0))
        track.gestures["right_eye"].update(det.blend.get("eyeBlinkRight", 0.0))
        jaw_open = det.blend.get("jawOpen", 0.0)
        track.gestures["mouth"].update(jaw_open)

        # Tongue: only trust the colour test once the mouth is genuinely open.
        if jaw_open >= self.config.tongue_min_jaw:
            aperture = np.round(det.points[INNER_LIPS]).astype(np.int32)
            track.gestures["tongue"].update(tongue_ratio(frame_bgr, aperture))
        else:
            track.gestures["tongue"].update(0.0)

        if det.matrix is not None:
            pitch, yaw, roll = decompose_head_pose(det.matrix)
            track.gestures["pitch"].update(pitch)
            track.gestures["yaw"].update(yaw)
            track.gestures["roll"].update(roll)

        if self.gender is not None and track.wants_gender(self.config.gender_interval):
            index, prob = self.gender.predict(frame_bgr, det.bbox)
            if prob > 0.0:
                track.gender.add(index, prob)


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------

FONT = cv2.FONT_HERSHEY_SIMPLEX
COLOR_ON = (80, 220, 100)     # green  (BGR)
COLOR_OFF = (150, 150, 150)   # grey
COLOR_TEXT = (240, 240, 240)

# One colour per tracked face, so a person's box, label, and mesh agree.
TRACK_COLORS = [
    (90, 220, 110),   # green
    (255, 190, 70),   # blue
    (120, 140, 255),  # salmon
]

PANEL_W = 268
ROW_H = 30
GESTURE_ROWS = len(make_gestures(Config()))  # panel height, incl. the no-face case


def track_color(track: FaceTrack) -> tuple[int, int, int]:
    return TRACK_COLORS[(track.track_id - 1) % len(TRACK_COLORS)]


def mirror_points(points: np.ndarray, width: int) -> np.ndarray:
    flipped = points.copy()
    flipped[:, 0] = width - flipped[:, 0]
    return flipped


def active_labels(track: FaceTrack) -> list[str]:
    """Names of the gestures currently held by this face."""
    names: list[str] = []
    for key, gesture in track.gestures.items():
        if not gesture.active:
            continue
        if gesture.unit == "deg":
            # Spell out the direction rather than showing a bare signed angle.
            directions = {
                "roll": ("TILT RIGHT", "TILT LEFT"),
                "pitch": ("LOOK UP", "LOOK DOWN"),
                "yaw": ("TURN LEFT", "TURN RIGHT"),
            }[key]
            names.append(directions[0] if gesture.score > 0 else directions[1])
        else:
            names.append(gesture.label.upper())
    return names


def draw_mesh(frame: np.ndarray, points: np.ndarray, color: tuple[int, int, int]) -> None:
    """Outline the face, eyes, and lips using the landmark contours."""
    for ring in (FACE_OVAL, LEFT_EYE, RIGHT_EYE, OUTER_LIPS, INNER_LIPS):
        pts = np.round(points[ring]).astype(np.int32)
        cv2.polylines(frame, [pts], True, color, 1, cv2.LINE_AA)


def draw_face(frame: np.ndarray, track: FaceTrack, points: np.ndarray, focused: bool) -> None:
    """Box a face, tag it with id + gender, and list its active gestures."""
    color = track_color(track)
    x0, y0, x1, y1 = (int(v) for v in face_bbox(points))
    cv2.rectangle(frame, (x0, y0), (x1, y1), color, 2 if focused else 1, cv2.LINE_AA)

    tag = f"#{track.track_id}"
    if track.gender.known:
        tag += f"  {track.gender.label} {track.gender.confidence:.2f}"
    (tw, th), _ = cv2.getTextSize(tag, FONT, 0.5, 1)

    # Sit the tag above the box, or inside the top if there's no room.
    ty = y0 - 8 if y0 - th - 12 >= 0 else y0 + th + 8
    cv2.rectangle(frame, (x0, ty - th - 6), (x0 + tw + 10, ty + 5), (30, 30, 30), -1)
    cv2.putText(frame, tag, (x0 + 5, ty), FONT, 0.5, color, 1, cv2.LINE_AA)

    # Active gestures, stacked under the box (or above it near the bottom edge).
    names = active_labels(track)
    if not names:
        return
    step = 17
    below = y1 + 8 + step * len(names) < frame.shape[0]
    gy = y1 + 18 if below else y0 - 14 - step * len(names)
    for name in names:
        cv2.putText(frame, name, (x0 + 2, gy), FONT, 0.42, color, 1, cv2.LINE_AA)
        gy += step


def draw_panel(
    frame: np.ndarray,
    track: FaceTrack | None,
    face_count: int,
    fps: float,
    gender_on: bool,
) -> None:
    """HUD: the focused face's gesture rows in full detail."""
    panel_h = ROW_H * GESTURE_ROWS + 76
    overlay = frame[0:panel_h, 0:PANEL_W].copy()
    overlay[:] = (30, 30, 30)
    cv2.addWeighted(overlay, 0.65, frame[0:panel_h, 0:PANEL_W], 0.35, 0, frame[0:panel_h, 0:PANEL_W])

    if track is None:
        cv2.putText(frame, "NO FACE", (12, 24), FONT, 0.55, (80, 80, 240), 1, cv2.LINE_AA)
    else:
        head = f"FACE #{track.track_id}"
        if face_count > 1:
            head += f"  ({face_count} tracked)"
        cv2.putText(frame, head, (12, 24), FONT, 0.55, track_color(track), 1, cv2.LINE_AA)
    cv2.putText(frame, f"{fps:5.1f} FPS", (PANEL_W - 88, 24), FONT, 0.5, COLOR_TEXT, 1, cv2.LINE_AA)

    # Gender line. Named "apparent" because that is all a pixel classifier can
    # speak to -- see GenderClassifier.
    if not gender_on:
        gender_text = "Apparent gender: off"
    elif track is None or not track.gender.known:
        gender_text = "Apparent gender: --"
    else:
        gender_text = f"Apparent: {track.gender.label} {track.gender.confidence:.2f} (n={track.gender.samples})"
    cv2.putText(frame, gender_text, (12, 46), FONT, 0.42, COLOR_TEXT, 1, cv2.LINE_AA)

    if track is None:
        return

    y = 60
    for gesture in track.gestures.values():
        color = COLOR_ON if gesture.active else COLOR_OFF

        # Status dot + label.
        cv2.circle(frame, (18, y + 8), 5, color, -1 if gesture.active else 1, cv2.LINE_AA)
        cv2.putText(frame, gesture.label, (32, y + 12), FONT, 0.44, color, 1, cv2.LINE_AA)

        # Numeric score: degrees for pose, raw 0..1 otherwise.
        text = f"{gesture.score:+6.1f}d" if gesture.unit == "deg" else f"{gesture.score:5.2f}"
        cv2.putText(frame, text, (PANEL_W - 62, y + 12), FONT, 0.44, color, 1, cv2.LINE_AA)

        # Confidence bar.
        bx, by, bw, bh = 32, y + 18, PANEL_W - 96, 4
        cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (70, 70, 70), -1)
        filled = int(bw * gesture.confidence)
        if filled > 0:
            cv2.rectangle(frame, (bx, by), (bx + filled, by + bh), color, -1)
        y += ROW_H


# --------------------------------------------------------------------------
# Main loop
# --------------------------------------------------------------------------


def open_camera(index: int, width: int, height: int) -> cv2.VideoCapture:
    # CAP_DSHOW avoids the multi-second MSMF open delay on Windows.
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        raise SystemExit(
            f"Could not open camera {index}. Check it is connected and not in use "
            f"by another application, or try --camera 1."
        )
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Real-time face gesture detection for up to three people.")
    p.add_argument("--camera", type=int, default=0, help="camera index (default: 0)")
    p.add_argument("--width", type=int, default=1280, help="capture width")
    p.add_argument("--height", type=int, default=720, help="capture height")
    p.add_argument("--max-faces", type=int, default=MAX_FACES_SUPPORTED,
                   choices=range(1, MAX_FACES_SUPPORTED + 1),
                   help=f"faces to track at once, 1-{MAX_FACES_SUPPORTED} (default: {MAX_FACES_SUPPORTED})")
    p.add_argument("--model", type=Path, default=Path(__file__).parent / MODEL_FILENAME,
                   help="path to face_landmarker.task (downloaded if absent)")
    p.add_argument("--gender-model", type=Path, default=Path(__file__).parent / GENDER_MODEL_FILENAME,
                   help="path to genderage.onnx (downloaded if absent)")
    p.add_argument("--no-gender", action="store_true", help="skip apparent-gender estimation")
    p.add_argument("--show-mesh", action="store_true", help="start with the mesh overlay on")
    p.add_argument("--no-mirror", action="store_true", help="do not mirror the webcam view")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    try:
        model_path = ensure_file(args.model, MODEL_URL, "face landmarker model")
    except RuntimeError as exc:
        raise SystemExit(str(exc))

    # Gender is optional: if its model can't be fetched or read, carry on
    # without it rather than taking the whole program down.
    gender: GenderClassifier | None = None
    if not args.no_gender:
        try:
            gender_path = ensure_file(args.gender_model, GENDER_MODEL_URL, "gender model")
            gender = GenderClassifier(gender_path)
        except (RuntimeError, cv2.error) as exc:
            print(f"Apparent-gender estimation disabled: {exc}", file=sys.stderr)

    mirror = not args.no_mirror
    show_mesh = args.show_mesh
    show_hud = True
    focus_id: int | None = None

    fps_times: deque[float] = deque(maxlen=30)
    window = "Face Gestures"

    with FaceGestureDetector(model_path, Config(), args.max_faces, gender) as detector:
        cap = open_camera(args.camera, args.width, args.height)
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        print("Running. Press q or ESC to quit.", file=sys.stderr)

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("Dropped frame from camera; stopping.", file=sys.stderr)
                    break

                # Detect on the true (unmirrored) frame, then mirror for display
                # only -- see FaceGestureDetector.detect for why.
                tracks = detector.detect(frame)

                if mirror:
                    frame = cv2.flip(frame, 1)

                live_ids = [t.track_id for t in tracks]
                if focus_id not in live_ids:
                    focus_id = live_ids[0] if live_ids else None

                width = frame.shape[1]
                focused: FaceTrack | None = None
                for track in tracks:
                    if track.points is None:
                        continue
                    # Mirror the landmarks alongside the frame so overlays land
                    # on the face; the track's own points stay unmirrored.
                    points = mirror_points(track.points, width) if mirror else track.points
                    if show_mesh:
                        draw_mesh(frame, points, track_color(track))
                    draw_face(frame, track, points, track.track_id == focus_id)
                    if track.track_id == focus_id:
                        focused = track

                if show_hud:
                    now = time.perf_counter()
                    fps_times.append(now)
                    fps = (
                        (len(fps_times) - 1) / (fps_times[-1] - fps_times[0])
                        if len(fps_times) > 1 and fps_times[-1] > fps_times[0]
                        else 0.0
                    )
                    draw_panel(frame, focused, len(tracks), fps, gender is not None)

                cv2.imshow(window, frame)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("m"):
                    mirror = not mirror
                elif key == ord("d"):
                    show_mesh = not show_mesh
                elif key == ord("h"):
                    show_hud = not show_hud
                elif key == 9 and live_ids:  # TAB: focus the next face
                    index = live_ids.index(focus_id) if focus_id in live_ids else -1
                    focus_id = live_ids[(index + 1) % len(live_ids)]
                # Quit if the user closed the window with the title-bar X.
                if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                    break
        finally:
            cap.release()
            cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
