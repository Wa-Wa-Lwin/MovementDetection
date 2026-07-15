# Face Gestures

Real-time webcam detection of face movements — eye closure, mouth opening, tongue
sticking out, and head tilts — for **up to three people at once**, each tracked
independently and tagged with an estimated apparent gender.

Detection is MediaPipe's FaceLandmarker; capture and display are OpenCV.
Everything lives in a single file: `face_gestures.py`.

## Requirements

```
python >= 3.10
mediapipe
opencv-python
numpy
```

```bash
pip install mediapipe opencv-python numpy
```

Verified on Python 3.14.3, mediapipe 0.10.35, OpenCV 5.0.0 (Windows 11).

Two model files are downloaded automatically on first run if they aren't already
next to the script:

| File | Size | Purpose |
|---|---|---|
| `face_landmarker.task` | ~3.7 MB | MediaPipe landmarks, blendshapes, head pose |
| `genderage.onnx` | ~1.3 MB | InsightFace apparent-gender classifier |

## Usage

```bash
python face_gestures.py                 # default webcam, up to 3 faces
python face_gestures.py --camera 1      # pick a camera
python face_gestures.py --max-faces 1   # single-face mode
python face_gestures.py --no-gender     # skip gender estimation
python face_gestures.py --show-mesh     # start with the landmark overlay on
python face_gestures.py --no-mirror     # disable selfie mirroring
```

| Flag | Default | Meaning |
|---|---|---|
| `--camera N` | `0` | Camera index |
| `--width` / `--height` | `1280` / `720` | Requested capture resolution |
| `--max-faces N` | `3` | People to track at once (1–3) |
| `--model PATH` | `./face_landmarker.task` | Landmark model (downloaded if absent) |
| `--gender-model PATH` | `./genderage.onnx` | Gender model (downloaded if absent) |
| `--no-gender` | off | Don't estimate gender at all |
| `--show-mesh` | off | Start with face/eye/lip contours drawn |
| `--no-mirror` | off | Show the raw, unmirrored camera view |

### Keys

| Key | Action |
|---|---|
| `q` / `ESC` | Quit |
| `TAB` | Focus the next face |
| `m` | Toggle mirroring |
| `d` | Toggle mesh overlay |
| `h` | Toggle the HUD panel |

## What you see

Every tracked person gets a coloured box tagged `#id  Gender 0.97`, with their
currently active gestures listed alongside. The HUD panel in the top-left shows
one **focused** face in full detail — a row per gesture with a live score and
confidence bar. `TAB` moves the focus between people.

| Gesture | Signal | Notes |
|---|---|---|
| Left / right eye closed | `eyeBlinkLeft`, `eyeBlinkRight` blendshapes | Left/right are from the **subject's** point of view |
| Mouth open | `jawOpen` blendshape | |
| Tongue out | HSV colour test inside the inner-lip polygon | Heuristic — see below |
| Head roll / pitch / yaw | Decomposed from the 4×4 facial transformation matrix | Reported in degrees |
| Apparent gender | InsightFace `genderage.onnx`, voted over the track | An estimate — see below |

Eyes and mouth ride on ARKit-style blendshapes that MediaPipe already emits
normalised to 0–1, so there's no eye-aspect-ratio geometry to hand-tune.

Head pose comes from the facial transformation matrix. Scale is stripped from each
basis column before the Euler angles are read off (XYZ order), with a gimbal-lock
branch for yaw near ±90°. Sign conventions, in the subject's frame:

```
pitch   + up            / - down       (nodding)
yaw     + left          / - right      (shaking "no")
roll    + toward the subject's right shoulder
```

## Multiple people

`--max-faces` sets how many people are tracked (up to 3). Each person keeps their
own gesture states, so one person blinking never moves anyone else's bars.

**Faces are tracked between frames.** MediaPipe returns faces in no guaranteed
order, so face `[0]` this frame need not be face `[0]` the next. Without tracking,
two people's states would swap the moment the model reordered them. Detections are
matched to existing tracks by nearest centroid, gated by a jump limit scaled to
face width, which gives each person a stable `#id`.

A face that disappears keeps its id for `track_max_missing` frames (12) so a brief
dropout or a head turn doesn't renumber everyone. Past that the track is dropped
and the next new face gets a fresh id — ids are never recycled.

**People need to be reasonably close to the camera.** MediaPipe detects faces on
the whole frame squashed down to 192×192, so a distant face is gone before the
landmarker ever sees it. Measured on a 1278×720 frame with three faces side by
side:

```
face width >= ~12% of frame width  (~150 px at 1280 wide)   all 3 found
face width  = ~10% of frame width  (~128 px)                2 of 3 found
face width <= ~8%  of frame width                           none found
```

If someone isn't picked up, they're most likely too far away. Move them closer or
raise the capture resolution rather than reaching for the thresholds.

## The tongue is a heuristic

MediaPipe has no tongue landmark and no tongue blendshape, so this falls back to
colour. Inside an open mouth there are three things to tell apart:

```
tongue        pink/red   saturated, mid brightness   <- counted
teeth         white      desaturated, bright
oral cavity   shadow     dark
```

The detector measures what fraction of the mouth aperture passes a pink/red HSV
filter (the mask is eroded first so the lips' own colour doesn't count). Because
the test is meaningless with a shut mouth, it's gated on `jawOpen >= 0.20`.

Strong coloured lighting or heavy lipstick can fool it. If you get false
positives, raise `tongue_on` in `Config`; if it misses your tongue, lower it.

## Gender is an estimate, and the label says so

The HUD calls this **apparent** gender deliberately. `genderage.onnx` is a two-way
image classifier: it reports how a face *reads* to a model trained on labelled
photographs. It is not reading anyone's actual gender, which isn't a property of
pixels, and it is least reliable on exactly the people most often misread — so
treat it as a guess with a probability attached, not a fact. The confidence is
always shown next to the label for that reason. `--no-gender` turns it off
entirely, and the rest of the program runs unchanged.

Because gender doesn't change from frame to frame, the classifier runs once every
`gender_interval` frames per person and the result is averaged over the last
`gender_window` samples. That costs almost nothing and stops the label flickering
on marginal faces. The HUD shows the vote count as `n=`.

The model is loaded through OpenCV's ONNX importer. (The Caffe age/gender net most
tutorials use is not an option here — OpenCV 5.0 removed `readNetFromCaffe`.)

## Tuning

All thresholds live in the `Config` dataclass near the top of `face_gestures.py`.

Every gesture runs through exponential smoothing and then a **Schmitt trigger**:
it turns on above `*_on` and only releases below `*_off`. That gap is what stops
states from flickering when a score hovers at the boundary — keep it when you
retune.

```python
eye_closed_on:  0.50    eye_closed_off: 0.35
mouth_open_on:  0.30    mouth_open_off: 0.18
tongue_on:      0.14    tongue_off:     0.07     tongue_min_jaw: 0.20
roll_on:       12.0     roll_off:        8.0     # degrees
pitch_on:      15.0     pitch_off:      10.0
yaw_on:        18.0     yaw_off:        12.0
smoothing:      0.45    # higher = snappier but noisier

track_match_dist: 0.9   # max centroid jump between frames, in face widths
track_max_missing: 12   # frames a track survives unseen before its id is dropped
gender_interval:  6     # classify gender every Nth frame of a track
gender_window:   30     # samples averaged into the gender vote
```

## Design notes

**Detection runs on the unmirrored frame.** MediaPipe reads handedness from the
image, so feeding it a mirrored frame makes it label the subject's right eye as
the left one and flips the sign of yaw and roll. The frame is detected as-is and
mirrored for display only; landmarks are mirrored alongside it so overlays still
land on the face.

**Timestamps must strictly increase.** The landmarker runs in `VIDEO` mode, so the
millisecond timestamp is forced upward if two frames land in the same tick.

**Losing a face releases its gestures.** When a tracked face isn't found, its
scores are updated toward zero rather than frozen, so states don't latch on a
stale reading.

**A missing gender model isn't fatal.** If `genderage.onnx` can't be fetched or
read, the program prints a note and runs without gender rather than dying.

On Windows the camera opens through `CAP_DSHOW`, which avoids a multi-second MSMF
open delay.

## Troubleshooting

**"Could not open camera 0"** — the camera is in use by another application, or
it's on a different index; try `--camera 1`.

**Window opens but no face is ever tracked** — check the camera isn't covered by a
privacy shutter and that the room is lit. A blacked-out frame produces exactly the
same "NO FACE" result as an empty chair.

**Only some people are detected** — they're probably too far from the camera; see
[Multiple people](#multiple-people) for the size threshold.

**Ids keep changing** — people are moving further between frames than
`track_match_dist` allows, or dropping out for longer than `track_max_missing`.
Raise either in `Config`.

**Model download fails** — fetch them manually and pass `--model` / `--gender-model`:

```
https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
https://huggingface.co/public-data/insightface/resolve/main/models/buffalo_l/genderage.onnx
```
# MovementDetection
