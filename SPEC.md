# Auto-Scroller — Spec

Hand-gesture control for macOS. A webcam watches up to two hands but only one *active* hand controls the tool: thumb up / thumb down scroll the frontmost app, a thumb-index pinch-and-spread zooms, a closed fist disables the tool, an open palm re-enables it.

## 1. Stack and constraints
- Python 3.12 in a venv. macOS only.
- `mediapipe` (Tasks API, `GestureRecognizer`) with the pre-trained `gesture_recognizer.task` bundle. No custom training.
- `opencv-python` for capture only.
- `pyobjc-framework-Quartz` for scroll events (`CGEventCreateScrollWheelEvent2`, `CGEventPost`).
- Single script `scroller.py`, plus `requirements.txt` (pinned) and `.gitignore` (`.venv/`, `models/`).
- The user runs the script from Terminal. Claude never runs it.
- The script makes **no network calls**.

## 2. Gestures used
Category names from the pre-trained bundle:

| Category | Meaning |
|---|---|
| `Thumb_Up` | scroll up (view moves toward earlier content) |
| `Thumb_Down` | scroll down |
| `Closed_Fist` | disable |
| `Open_Palm` | enable |
| `Pinch` (landmark-based, see 6b) | zoom: spread = in, close = out |
| anything else, `None`, no hand | idle (never scrolls or zooms) |

Score filtering is **not** used; debouncing is frame-based only. Which hand supplies the gesture is decided by section 4b.

## 3. Capture and inference
- Default camera index 0, overridable with `--camera N`. Request 640x480 @ 30 fps.
- Each frame is mirrored (`cv2.flip(frame, 1)`) before inference, converted BGR→RGB, wrapped in `mp.Image`.
- `num_hands=2`. Recognizer in `VIDEO` running mode, `recognize_for_video` with strictly increasing millisecond timestamps from `time.monotonic()`. Synchronous; one frame in, one result out.
- Headless: no preview window, no OpenCV GUI calls.

## 4. Debounce (frame-based)
A small state tracker consumes one label per frame (the gesture category, or `None` when no hand).
- **Confirm:** a label becomes the *confirmed gesture* after `CONFIRM_FRAMES = 4` consecutive identical frames (~130 ms at 30 fps).
- **Release:** the confirmed gesture is dropped after `RELEASE_FRAMES = 2` consecutive frames that differ from it, so a one-frame detection flicker does not stop scrolling or reset acceleration. (This is the only deviation from "stop immediately"; it is a named constant and can be set to 1.)
- A confirmed gesture of a different label replaces the old one only after it is itself confirmed (4 frames); in between, state is idle.

## 4b. Active hand (multi-hand priority)
Only one hand is ever fed to the debouncer; the other hand's position and gesture are ignored.
- **Candidates:** hands showing a control gesture (`Thumb_Up`, `Thumb_Down`, `Closed_Fist`, `Open_Palm`, or a pinch pose). Hands showing anything else (e.g. a hand resting on the face reading `None`) are never candidates.
- **Ranking while no hand is active:** action gestures (thumbs, pinch) outrank mode gestures (fist, palm); ties broken by recognizer score. A candidate that matches the previous frame's candidate by wrist position is preferred to avoid flip-flopping.
- **Ownership:** when the debouncer confirms a gesture, the hand that produced it becomes the *owner*. While an owner exists only that hand (matched frame to frame by nearest wrist position, within `MATCH_DIST = 0.3` in normalized image coordinates) is fed; the other hand is fully ignored even if it shows a fist or palm.
- **Release:** ownership clears when the confirmed gesture returns to idle (owner hand lost or showing a non-control gesture, per the section 4 release rule).

## 5. Enable / disable
- Starts **disabled**.
- Confirmed `Open_Palm` → enabled. Confirmed `Closed_Fist` → disabled, and any active scroll stops immediately.
- Thumbs and pinch are ignored while disabled. State changes only on a *newly confirmed* fist/palm (no repeated toggling while held).
- Losing the hand or showing any other gesture keeps the current enabled/disabled state.

## 6. Scrolling behavior
Active only when enabled and confirmed gesture is `Thumb_Up` or `Thumb_Down`.
- **Nudge:** on the frame the gesture is confirmed, emit one immediate scroll of `NUDGE_PX = 60`.
- **Continuous:** while held, emit scroll events at `EMIT_HZ = 60` from a dedicated thread reading shared state under a lock. Each tick scrolls `speed * dt` pixels (carry the fractional remainder so slow speeds don't round to 0).
- **Acceleration:** `speed` ramps linearly from `SPEED_MIN = 150` px/s to `SPEED_MAX = 1200` px/s over `RAMP_SECONDS = 3.0` of continuous hold, then stays at the cap. (Lowered from 400 / 3000 / 2.0 after first real use.) `--speed-scale F` multiplies both speeds and the nudge.
- **Reset:** when the gesture is released, switches direction, no hand is confirmed, or the tool is disabled, scrolling stops at once and the ramp resets to `SPEED_MIN` for the next hold. No momentum/deceleration.
- Events are `kCGScrollEventUnitPixel`, posted to `kCGHIDEventTap`, delivered to whatever app is under the pointer/frontmost per normal macOS behavior.
- All numbers are named constants at the top of `scroller.py`.

## 6b. Zoom (pinch)
The pre-trained bundle has no pinch gesture, so it is detected from the hand landmarks of the active hand (2D only):
- `scale` = distance wrist(0) → middle-finger MCP(9). `d` = dist(thumb tip 4, index tip 8) / `scale`. `ext` = dist(index tip 8, wrist 0) / `scale`.
- **Pinch pose** (per frame, overrides the recognizer's label): `d < PINCH_TOUCH = 0.25` and `ext > PINCH_INDEX_MIN_EXT = 1.25`. The `ext` test is there so a closed fist (thumb resting near a curled index) is not mistaken for a pinch. Both thresholds are unverified guesses; tune with `--debug-pinch`.
- A confirmed `Pinch` (4 frames of pinch pose) starts zoom mode. Zoom acts only while enabled.
- **Zoom mode persists** while the fingers spread: as long as the active hand is visible and shows no control gesture (spread fingers usually read as `None`), it stays in zoom mode. It ends when the hand is lost, or a fist/palm/thumb label lasts `ZOOM_EXIT_FRAMES = 6` consecutive frames. Short thumb/fist-looking flickers while spreading don't leave zoom mode.
- **Steps:** reference distance starts at the touching `d`; `d` is smoothed (EMA 0.5). Each time smoothed `d` moves `ZOOM_STEP = 0.20` above the reference → one zoom-in step (reference += step); below → one zoom-out step. At most one step per `ZOOM_MIN_INTERVAL = 0.12` s; reference never lags more than 3 steps behind `d` (no runaway zoom).
- **Output:** zoom in = Cmd+`=` (key code 24), zoom out = Cmd+`-` (key code 27), ANSI key codes, posted to `kCGHIDEventTap`. Works in browsers and most apps.
- While in zoom mode, scrolling is off.

## 7. Direction
- Intent: Thumb_Up always moves the view toward earlier content, Thumb_Down toward later content, independent of the user's "natural scrolling" setting.
- Implementation must establish empirically how synthetic Quartz wheel events interact with the natural-scrolling preference (`defaults read -g com.apple.swipescrolldirection`) rather than assume; the user verifies on first run.
- `--invert` flag flips direction as a manual escape hatch.

## 8. Shutdown
- Kill switch is **Ctrl+C** in the Terminal. Install `SIGINT`/`SIGTERM` handlers that set a stop flag.
- The main loop and scroll thread exit; `finally` releases the camera, closes the recognizer, and ensures no scroll is left in flight. Exit code 0 on a requested stop.
- No global hotkey, no preview-window key, no quit gesture.

## 9. Startup checks and errors
Fail fast with a one-line actionable message and non-zero exit:
- Model missing at `./models/gesture_recognizer.task` (or `--model PATH`): print the official download URL from the MediaPipe docs and the target path. **Do not download.**
- Camera cannot open or returns no frames: mention `--camera N` and Terminal's Camera permission in System Settings → Privacy & Security.
- Accessibility not granted (events silently ignored otherwise): detect with `AXIsProcessTrusted()` (ApplicationServices) and warn that the terminal app needs Accessibility permission; continue only if the user passes `--ignore-accessibility-check` (optional; may be dropped).
- Camera drop mid-run (read fails repeatedly): stop scrolling, log, exit non-zero.

## 10. Logging
Plain lines to stdout, state changes only (not per frame): startup config, `ENABLED`/`DISABLED`, `SCROLL up|down started`, `SCROLL stopped`, hand lost/found, shutdown. A `--verbose` flag may add per-confirmation detail. No images or video are saved or transmitted.

## 11. CLI
`python scroller.py [--camera N] [--model PATH] [--invert] [--speed-scale F] [--verbose] [--debug-pinch]`

`--debug-pinch` prints `d`, `ext` and the labels about 3 times a second while a hand is visible, for tuning the pinch thresholds.

## 12. Code structure (for testability)
Keep camera/MediaPipe/Quartz at the edges. Pure, dependency-free pieces:
- `GestureDebouncer`: label stream → confirmed gesture + change events.
- `hand_from_landmarks`, `HandSelector`: raw hands → the single active hand (4b).
- `ZoomTracker`: pinch distance stream → +1 / -1 / 0 zoom steps.
- `ScrollRamp`: hold duration → speed.
- `Controller`: debounced events → enabled flag + scroll intent (direction or none).
These can be unit-tested with fake frame sequences (no camera). Tests are written only if asked, and are run only with the user's OK.

## 13. Out of scope
Horizontal scroll, two-handed gestures, custom gestures/training, preview UI, config files, sounds/notifications, auto-download of the model, launch-at-login, packaging.

## 14. Manual acceptance (performed by the user)
1. Start: logs `DISABLED`; thumbs do nothing.
2. Open palm ~0.15 s → `ENABLED`.
3. Thumb up/down → nudge then smooth ramp; releasing stops it immediately; holding ≥2 s reaches the cap.
4. Brief hand dropout (<2 frames) does not interrupt scrolling; hand leaving frame stops it.
5. Fist → `DISABLED`, scroll stops; thumbs ignored until palm.
6. Ctrl+C exits cleanly, camera light turns off.
7. Direction is correct under both natural-scrolling settings (or `--invert` fixes it).
8. Rest the other hand on your face (or anywhere) while using thumbs/fist/palm with the gesture hand: control still works, and the resting hand never disables or enables the tool while the gesture hand is active.
9. Touch thumb and index tips ~0.15 s, then spread: page zooms in; bring them back together: zooms out. Letting go of the pinch (drop the hand) ends zoom mode.
10. Scroll speed feels slow enough to read at the start and reaches the cap after ~3 s.

## 15. Open items to tune on first run (not blockers)
`CONFIRM_FRAMES`, `RELEASE_FRAMES`, speed range, `RAMP_SECONDS`, `PINCH_TOUCH`, `PINCH_INDEX_MIN_EXT`, `ZOOM_STEP` and `ZOOM_EXIT_FRAMES` are expected to need tuning with real use. Known risk: a pinch with the other fingers curled can read as `Closed_Fist` from the recognizer; the `ext` override is meant to prevent that but is untested.
