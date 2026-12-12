# Air Swipe

Scroll any Mac app by swiping your finger in front of the webcam. Python, MediaPipe and OpenCV, with touchscreen-style momentum.

Point with your index finger and swipe up or down. The page scrolls like a touchscreen: the faster the flick, the farther it goes, then it coasts and fades. Everything runs locally and no video leaves your machine.

## Features

- **Touchscreen-style swipes.** Swipe your fingertip up or down; the page follows with momentum. Slow movements are ignored.
- **Return-stroke protection.** After a swipe, motion the opposite way is ignored for a moment (2 seconds after a scroll-down swipe, 1 second after a scroll-up swipe), so bringing your hand back doesn't scroll the wrong way. A deliberate hard stroke still reverses right away. Swiping the same way again is never delayed.
- **Safe on/off.** Show **both open palms** to enable and **both fists** to disable. Each plays a different sound. It starts disabled, and one hand alone never toggles it.
- **Mac camera by default.** It picks the built-in camera and skips an iPhone's Continuity Camera.
- **Optional pinch-to-zoom.** Off by default; turn it on with `--zoom`.

## Requirements

- macOS
- Python 3.12
- A webcam

## Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Download the MediaPipe gesture model and save it as `models/gesture_recognizer.task`:

```bash
mkdir -p models
curl -L -o models/gesture_recognizer.task \
  https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/latest/gesture_recognizer.task
```

Grant permissions the first time you run it:

- **Camera:** allow your terminal app when macOS asks.
- **Accessibility:** System Settings > Privacy & Security > Accessibility, then add your terminal app. Without it, scroll events are not delivered.

## Usage

```bash
source .venv/bin/activate
python scroller.py
```

1. Show **both open palms** to the camera to enable it.
2. Point with one index finger, other fingers curled.
3. Swipe the fingertip up or down quickly. Swiping up scrolls the page down, and swiping down scrolls it up, like a touchscreen.
4. Show **both fists** to disable it. Stop the program with **Ctrl+C**.

### Options

| Flag | What it does |
|---|---|
| `--camera N` | Use camera index N. Default: the Mac's built-in camera. |
| `--list-cameras` | Print the available cameras and exit. |
| `--speed-scale F` | Multiply scroll distance. Default `1.4`. |
| `--invert` | Flip the scroll direction. |
| `--zoom` | Turn on pinch zoom (Cmd+= and Cmd+-). |
| `--no-sound` | Turn off the enable and disable sounds. |
| `--model PATH` | Use a model file at another path. |
| `--verbose` | Log when a hand is found or lost. |
| `--debug` | Print hand pose and swipe speeds, for tuning. |

The log prints the peak speed of each swipe, ignored return strokes, and slow movements that missed the minimum, which makes it easy to tune.

## Tuning

All numbers are named constants at the top of `scroller.py`, for example:

- `SWIPE_MIN_SPEED` and `SWIPE_MIN_SPEED_UP`: how fast a swipe must be.
- `SWIPE_RETURN_LOCKOUT`, `SWIPE_LOCKOUT_AFTER_DOWN` and `SWIPE_OVERRIDE_SPEED`: how long the opposite direction is ignored after a swipe, and how hard a stroke must be to reverse early.
- `FLICK_GAIN`, `FLICK_MAX_VELOCITY` and `MOMENTUM_TAU`: scroll speed and coasting.

See [SPEC.md](SPEC.md) for the full design.

## Tests

```bash
python -m unittest -v
```

## License

[MIT](LICENSE)
