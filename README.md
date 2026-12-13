# Hand Gesture Voxel Builder

Build with blocks in the air using only a webcam. MediaPipe tracks 21 hand landmarks in real time, a pinch between thumb and index finger places a block, and OpenCV draws the result over the live video.

## Scripts

| Script | What it does |
|---|---|
| `voxel_builder_3d.py` | Places blocks in an isometric 3D grid. Finger depth (MediaPipe's z value) picks the layer, and blocks are drawn back to front so nearer blocks cover farther ones. |
| `voxel_builder_2d.py` | The first version: places blocks on a flat 2D grid. |
| `finger_counter.py` | Counts raised fingers (0–5) from landmark positions. |
| `hand_tracking.py` | Draws all 21 hand landmarks on the video. |
| `gesture_detector.py` | `is_pinch()` helper: thumb tip to index tip distance. |

## How it works

- **Pinch detection:** the distance between landmark 4 (thumb tip) and landmark 8 (index tip) in normalized coordinates; below 0.05 counts as a pinch. A state flag places only one block per pinch.
- **Smoothing:** the cursor follows the fingertip with exponential smoothing (factor 0.3–0.35), which removes jitter without much lag.
- **Grid snapping:** the smoothed position is divided by the cell size to get block coordinates.

## Run

Tested on Python 3.10 with MediaPipe 0.10.8 (these scripts use the `mp.solutions` API).

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python voxel_builder_3d.py
```

Pinch to place a block. Press Esc to quit (`q` in `finger_counter.py`).
