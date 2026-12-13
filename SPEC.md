# Auto-Scroller — Spec

Hand-gesture control for macOS. A webcam watches up to two hands but only one *active* hand controls the tool: swiping a pointing index finger up or down scrolls the frontmost app like flicking a touchscreen, a thumb-index pinch-and-spread zooms, **both hands** showing closed fists disables the tool, **both hands** showing open palms re-enables it, and each plays its own sound.

## 1. Stack and constraints
- Python 3.12 in a venv. macOS only.
- `mediapipe` (Tasks API, `GestureRecognizer`) with the pre-trained `gesture_recognizer.task` bundle. No custom training.
- `opencv-python` for capture only.
- `pyobjc-framework-Quartz` for scroll events (`CGEventCreateScrollWheelEvent2`, `CGEventPost`).
- Single script `scroller.py`, plus `requirements.txt` (pinned) and `.gitignore` (`.venv/`, `models/`).
- The user runs the script from Terminal. Claude never runs it.
- The script makes **no network calls**.

## 2. Gestures used
`Point` and `Pinch` are detected from hand landmarks (the recognizer's label is not used for them); `Closed_Fist` / `Open_Palm` come from the pre-trained bundle's categories:

| Category | Meaning |
|---|---|
| `Point` (landmark-based, see 6) | swipe the fingertip up/down to scroll |
| `Closed_Fist` on **both** hands | disable (see 5) |
| `Open_Palm` on **both** hands | enable (see 5) |
| `Pinch` (landmark-based, see 6b) | zoom: spread = in, close = out |
| a single fist or palm, anything else, `None`, no hand | idle (never scrolls, zooms, enables or disables) |

Score filtering is **not** used; debouncing is frame-based only. Which hand supplies the gesture is decided by section 4b.

## 3. Capture and inference
- **Camera choice:** by default the script lists video devices through AVFoundation (`pyobjc-framework-AVFoundation`) and picks the Mac's own camera: a device named like `FaceTime`/`Built-in`, else the first device that is not an iPhone/iPad/Continuity/Desk View camera. It never picks an iPhone automatically, and logs `camera N: <name>`. `--camera N` overrides; `--list-cameras` prints the devices and indexes and exits. The index is the device's position in AVFoundation's list, which is assumed to match OpenCV's index order (unverified; use `--camera N` if the wrong camera opens). If AVFoundation is missing it warns and uses index 0. Request 640x480 @ 30 fps.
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
- **Candidates:** hands showing an *action* pose (`Point` or `Pinch`). Fist and palm are **never** candidates: they only matter when both hands show them (section 5). Hands showing anything else (e.g. a hand resting on the face) are never candidates either.
- **Ranking while no hand is active:** highest recognizer score wins. A candidate that matches the previous frame's candidate by wrist position is preferred to avoid flip-flopping.
- **Ownership:** when the debouncer confirms a gesture, the hand that produced it becomes the *owner*. While an owner exists only that hand (matched frame to frame by nearest wrist position, within `MATCH_DIST = 0.3` in normalized image coordinates) is fed; the other hand is fully ignored.
- **Release:** ownership clears when the confirmed gesture returns to idle (owner hand lost or showing a non-control gesture, per the section 4 release rule).

## 5. Enable / disable
- Starts **disabled**.
- **Enable:** exactly two hands visible, both `Open_Palm` (and not in pinch pose). **Disable:** exactly two hands visible, both `Closed_Fist`. A single fist/palm, mixed gestures, or any other pose does nothing.
- Uses its own debouncer, separate from the one in section 4, with `MODE_CONFIRM_FRAMES = 6` (~0.2 s) to confirm and the usual `RELEASE_FRAMES`. Both hands must show the pose on the same frames; if either flickers, the count restarts.
- Disabling stops any active scroll and exits zoom handling immediately. Thumbs and pinch are ignored while disabled.
- State changes only on a *newly confirmed* mode gesture (no repeated toggling while held). Enabling while already enabled, or disabling while already disabled, does nothing and plays no sound.
- Losing a hand or showing any other pose keeps the current enabled/disabled state.

## 5b. Sounds
- On every actual state change, play a macOS system sound with `afplay` (fire-and-forget on a background thread, never blocks the vision loop): **enable** → `/System/Library/Sounds/Glass.aiff` (bright chime), **disable** → `/System/Library/Sounds/Basso.aiff` (low thud).
- The two sounds are deliberately different so the state is audible without looking. They fire even when a toggle was a false positive.
- No sound at startup. If a sound file is missing or `afplay` fails, silently skip. `--no-sound` turns sounds off.

## 6. Swipe scrolling
Scrolling follows a **fingertip swipe** (a "flick"), like a touchscreen. It is active only when enabled and the active hand's confirmed gesture is `Point`.

**Point pose** (per frame, from landmarks, 2D): with `scale` = wrist(0) → middle MCP(9) distance, the index tip(8) is `POINT_INDEX_MIN_EXT = 1.5` palms or more from the wrist, and the middle(12), ring(16) and pinky(20) tips are all less than `POINT_OTHERS_MAX_EXT = 1.3` palms from the wrist. The thumb is ignored. A pinch pose (thumb and index tips touching) takes priority over `Point`. Debounced like any other gesture (4 frames to confirm, 2 to release). Thresholds are unverified guesses; tune with `--debug`.

**Fingertip velocity:** while `Point` is confirmed, the index fingertip's vertical speed is measured each frame in *palm lengths per second* (so it does not depend on distance from the camera), smoothed with an EMA of `SWIPE_EMA = 0.5`. The image is mirrored left-right only, so up is still up. A gap of more than `SWIPE_MAX_GAP = 0.2` s in samples restarts tracking.

**Swipe detection:**
- A swipe **starts** when the smoothed speed reaches the minimum for its direction: `SWIPE_MIN_SPEED = 3.0` palms/s for a fingertip moving **down** (scrolls up), `SWIPE_MIN_SPEED_UP = 2.0` for a fingertip moving **up** (scrolls down). The asymmetry exists because raising a finger quickly is harder than letting it drop; with one shared bar, scroll-down swipes were often too slow to register while the fast return stroke registered as scroll-up. A swipe **continues** while the speed stays above `0.6 x` its minimum in the same direction (`SWIPE_HOLD_RATIO`). It records the **peak** speed.
- Slower movement, including bringing the finger back after a swipe, is **ignored**: no scroll, and it does not cancel the coasting already in progress. This replaces a "lift" gesture.
- **Return-stroke lockout:** after a swipe, the hand comes back the other way, often quickly (lowering a hand is faster than raising it), and that return must not scroll the opposite direction. After the last frame of a swipe, motion in the *opposite* direction is ignored for a while. The length depends on which way the swipe went, because the returns differ: after a fingertip-up swipe (scroll down) the return is a fast drop, so the lock is `SWIPE_RETURN_LOCKOUT = 2.0` s; after a fingertip-down swipe (scroll up) the return is a slow lift, so it is the shorter `SWIPE_LOCKOUT_AFTER_DOWN = 1.0` s, which lets an intentional scroll-down follow sooner. One exception: a deliberate hard stroke of at least `SWIPE_OVERRIDE_SPEED = 10` palms/s made at least `SWIPE_OVERRIDE_MIN_AGE = 0.5` s after the last swipe frame breaks through as a real reversal (the immediate return, even a fast one, does not). Turning around during a swipe simply ends it. Swiping the *same* direction again is never restricted. After the lockout, the normal minimum applies in either direction, so reversing without a hard stroke means pausing for the lockout first (1 to 2 s). The lockout is time-based and survives the pointing pose dropping out for a moment (the pose often flickers during a fast return stroke); only the motion in progress is forgotten then. (An earlier version let a 2x-faster return through, and a later one erased the lockout whenever the pose dropped; real return strokes got through both.)

**Natural touchscreen direction:** the page follows the finger. Fingertip moving **down** → the view moves toward earlier content (scroll up); fingertip moving **up** → the view moves toward later content (scroll down). `--invert` flips this.

**Momentum:** during a swipe the scroll velocity is `peak x FLICK_GAIN` (125 px/s per palm/s), capped at `FLICK_MAX_VELOCITY = 1250` px/s. A new swipe in the same direction as the coasting only ever speeds it up (one stroke can split into two swipes, and the weaker half must not cut the scroll short); a swipe the other way replaces it. A new swipe replaces the current velocity (it does not add). After the swipe ends, a scroll thread at `EMIT_HZ = 60` lets the velocity decay as `exp(-t / MOMENTUM_TAU)` with `MOMENTUM_TAU = 0.35` s until it falls below `MOMENTUM_STOP = 30` px/s, then stops. Per-tick distance is the exact integral of the decay, so total scroll does not depend on the tick rate; fractional pixels carry over. A typical swipe coasts about `velocity x 0.35` px (about 260 px for the weakest swipe, 875 px at the cap).
- Dropping the hand or relaxing the pose does **not** stop coasting; the momentum finishes naturally.
- **Disabling** (both fists) stops any coasting immediately.
- Events are `kCGScrollEventUnitPixel`, posted to `kCGHIDEventTap`, delivered to whatever app is under the pointer/frontmost per normal macOS behavior.
- `--speed-scale F` multiplies the distance scrolled (default 1.4, picked by feel; 1.0 is the raw constants). All numbers are named constants at the top of `scroller.py`.
- There is no thumb up / thumb down scrolling any more.

## 6a. Two-hand mode (`--two-hand`, optional)

An alternative to one-hand swiping that removes the up/down ambiguity: each hand scrolls one way only. Default is off; one-hand mode is unchanged.

- **Right hand scrolls down, left hand scrolls up.** `--swap-hands` reverses it (and fixes it if the hands are being reported the wrong way round). The side is MediaPipe's handedness for the mirrored image, so it is the user's own hand.
- Each hand has its own pose debouncer and swipe tracker, and needs the same pointing pose (index out, others curled).
- Only a hand's **natural stroke** counts: fingertip up for the right (scroll-down) hand, fingertip down for the left (scroll-up) hand. The opposite stroke, the hand returning, is ignored by direction however fast, so there is **no timing lockout** and no return-stroke rule in this mode. Repeated swipes with the same hand need no wait.
- Thresholds are the usual per-direction minimums (`SWIPE_MIN_SPEED`, `SWIPE_MIN_SPEED_UP`).
- If both hands swipe at once, the swipe that started last wins. A swipe by the other hand replaces any coasting; the same hand only ever speeds coasting up.
- Enable/disable (both palms / both fists), sounds, momentum and speed scale are unchanged. The one-hand swipe path is switched off, so a single pointing hand does nothing unless it is on its own side. Pinch zoom (`--zoom`) still uses the one-hand active-hand rules.
- A hand whose side is unknown is ignored.

## 6b. Zoom (pinch)
**Currently switched off by default**: it only acts when the script is started with `--zoom`. The pinch pose is still detected without it (so a pinch can't be mistaken for a swipe), but no keystrokes are sent and no `ZOOM` lines are logged. Everything below describes behavior with `--zoom`.

The pre-trained bundle has no pinch gesture, so it is detected from the hand landmarks of the active hand (2D only):
- `scale` = distance wrist(0) → middle-finger MCP(9). `d` = dist(thumb tip 4, index tip 8) / `scale`. `ext` = dist(index tip 8, wrist 0) / `scale`.
- **Pinch pose** (per frame, overrides the recognizer's label): `d < PINCH_TOUCH = 0.25` and `ext > PINCH_INDEX_MIN_EXT = 1.25`. The `ext` test is there so a closed fist (thumb resting near a curled index) is not mistaken for a pinch. Both thresholds are unverified guesses; tune with `--debug-pinch`.
- A confirmed `Pinch` (4 frames of pinch pose) starts zoom mode. Swipe tracking is off while in zoom mode. Zoom acts only while enabled.
- **Zoom mode persists** while the fingers spread: as long as the active hand is visible and shows no control gesture (spread fingers usually read as `None`), it stays in zoom mode. It ends when the hand is lost, or the `Point` pose lasts `ZOOM_EXIT_FRAMES = 6` consecutive frames. Short pointing-looking flickers while spreading don't leave zoom mode. (A fist or palm on the active hand is just "no action pose" and doesn't end it; those only matter with both hands.)
- **Steps:** reference distance starts at the touching `d`; `d` is smoothed (EMA 0.5). Each time smoothed `d` moves `ZOOM_STEP = 0.20` above the reference → one zoom-in step (reference += step); below → one zoom-out step. At most one step per `ZOOM_MIN_INTERVAL = 0.12` s; reference never lags more than 3 steps behind `d` (no runaway zoom).
- **Output:** zoom in = Cmd+`=` (key code 24), zoom out = Cmd+`-` (key code 27), ANSI key codes, posted to `kCGHIDEventTap`. Works in browsers and most apps.
- While in zoom mode, new swipes are not detected (momentum already in progress still coasts).

**Always-on log lines** (so tuning needs no special flag): `SCROLL up|down (swipe)` at the start, `swipe peak X palms/s (fingertip moving down|up)` at the end, `ignored return stroke (+/-v palms/s)` when the lockout blocks one, and `slow down|up movement ignored: peak X palms/s, needs Y` when a deliberate-looking motion (peak at least 1.5 palms/s) never reached its minimum.

## 7. Direction
- Natural touchscreen semantics (see 6): the page moves the way the fingertip moves.
- A positive scroll velocity means a positive wheel delta (view toward earlier content). Whether macOS "natural scrolling" flips synthetic events is not assumed; the user verifies on first run.
- `--invert` flips direction as a manual escape hatch.

## 8. Shutdown
- Kill switch is **Ctrl+C** in the Terminal. Install `SIGINT`/`SIGTERM` handlers that set a stop flag.
- The main loop and scroll thread exit; `finally` releases the camera, closes the recognizer, and ensures no scroll is left in flight. Exit code 0 on a requested stop.
- No global hotkey, no preview-window key, no quit gesture.

## 9. Startup checks and errors
Fail fast with a one-line actionable message and non-zero exit:
- Model missing at `./models/gesture_recognizer.task` (or `--model PATH`): print the official download URL from the MediaPipe docs and the target path. **Do not download.**
- Camera cannot open or returns no frames: mention `--list-cameras`, `--camera N`, other apps using the camera, and Terminal's Camera permission in System Settings → Privacy & Security.
- No built-in camera found (only iPhone cameras): list what was seen and ask for `--camera N`.
- Accessibility not granted (events silently ignored otherwise): detect with `AXIsProcessTrusted()` (ApplicationServices) and warn that the terminal app needs Accessibility permission; continue only if the user passes `--ignore-accessibility-check` (optional; may be dropped).
- Camera drop mid-run (read fails repeatedly): stop scrolling, log, exit non-zero.

## 10. Logging
Plain lines to stdout, state changes only (not per frame): startup config, `ENABLED`/`DISABLED`, `ZOOM in|out`, `SCROLL up|down (swipe)` once per swipe, hand lost/found, shutdown. A `--verbose` flag may add per-confirmation detail. No images or video are saved or transmitted.

## 11. CLI
`python scroller.py [--camera N | --list-cameras] [--model PATH] [--invert] [--speed-scale F] [--two-hand [--swap-hands]] [--zoom] [--no-sound] [--verbose] [--debug]`

`--debug` (alias `--debug-pinch`) prints, about 3 times a second while a hand is visible, each hand's `d`, `ext`, `others` (largest curled-finger extension), its resulting pose and fist/palm mode; and while pointing, the live fingertip speed against the swipe threshold and the number of return strokes ignored; plus one line per swipe with its peak speed and direction. For tuning.

## 12. Code structure (for testability)
Keep camera/MediaPipe/Quartz at the edges. Pure, dependency-free pieces:
- `GestureDebouncer`: label stream → confirmed gesture + change events.
- `hand_from_landmarks`, `HandSelector`: raw hands → the single active hand (4b).
- `both_hands_mode`: both hands → `BOTH_FISTS` / `BOTH_PALMS` / none (5).
- `ZoomTracker`: pinch distance stream → +1 / -1 / 0 zoom steps.
- `SwipeTracker`: fingertip position stream → signed swipe speed (ignores slow motion).
- `Controller`: debounced events (active-hand label + both-hands mode) → enabled flag + scroll velocity / zoom intent. The scroll thread (Quartz) only decays and emits the shared velocity.
These can be unit-tested with fake frame sequences (no camera). Tests are written only if asked, and are run only with the user's OK.

## 13. Out of scope
Horizontal scroll, thumb up/down scrolling, two-handed scroll/zoom gestures, custom gestures/training, preview UI, config files, visual notifications, custom sounds, auto-download of the model, launch-at-login, packaging.

## 14. Manual acceptance (performed by the user)
1. Start: logs `DISABLED`; thumbs do nothing.
2. Both open palms in view ~0.2 s → `ENABLED` and the chime plays. A single open palm does nothing.
3. Point with one index finger, others curled (hold ~0.15 s), then swipe the fingertip up quickly: the page moves like a touchscreen drag, coasts, and stops within about a second. Swipe down: the other way. A harder/faster swipe scrolls further.
4. After a swipe, bring the finger back slowly: nothing scrolls. Swipe again: it scrolls again. Dropping the hand mid-coast lets the coast finish.
5. Both fists ~0.2 s → `DISABLED` and the low thud plays; scroll stops; thumbs ignored until both palms. A single fist does nothing.
6. Ctrl+C exits cleanly, camera light turns off.
7. Direction is correct under both natural-scrolling settings (or `--invert` fixes it).
8. Rest the other hand on your face (or anywhere) while swiping or pinching with the gesture hand: control still works, and the resting hand never disables or enables the tool (it can't: a lone fist/palm is ignored).
9. Touch thumb and index tips ~0.15 s, then spread: page zooms in; bring them back together: zooms out. Letting go of the pinch (drop the hand) ends zoom mode.
10. A gentle swipe moves roughly a screen third; a hard one at most about a screen. Adjust with `--speed-scale` or the constants if not.

## 15. Open items to tune on first run (not blockers)
`CONFIRM_FRAMES`, `RELEASE_FRAMES`, `SWIPE_MIN_SPEED`, `SWIPE_MIN_SPEED_UP`, `SWIPE_RETURN_LOCKOUT`, `SWIPE_LOCKOUT_AFTER_DOWN`, `SWIPE_OVERRIDE_SPEED`, `SWIPE_OVERRIDE_MIN_AGE`, `FLICK_GAIN`, `FLICK_MAX_VELOCITY`, `MOMENTUM_TAU`, `POINT_INDEX_MIN_EXT`, `POINT_OTHERS_MAX_EXT`, `PINCH_TOUCH`, `PINCH_INDEX_MIN_EXT`, `ZOOM_STEP`, `ZOOM_EXIT_FRAMES` and `MODE_CONFIRM_FRAMES` are expected to need tuning with real use. Known risk: a pinch with the other fingers curled can read as `Closed_Fist` from the recognizer; the `ext` override is meant to prevent that but is untested.
