#!/usr/bin/env python3
"""Hand-gesture scroller for macOS. See SPEC.md.

Thumb_Up / Thumb_Down scroll, thumb-index pinch + spread zooms,
Closed_Fist disables, Open_Palm enables. Stop with Ctrl+C.

    python scroller.py [--camera N] [--model PATH] [--invert]
                       [--speed-scale F] [--verbose] [--debug-pinch]
"""

from __future__ import annotations

import argparse
import math
import signal
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------------------
# Tunables (SPEC.md sections 4 and 6)
# ---------------------------------------------------------------------------
CONFIRM_FRAMES = 4      # identical consecutive frames to confirm a gesture
RELEASE_FRAMES = 2      # consecutive differing frames to drop a confirmed gesture
NUDGE_PX = 60           # immediate scroll when a thumb gesture is confirmed
EMIT_HZ = 60            # scroll event rate while held
SPEED_MIN = 150.0       # px/s at the start of a hold
SPEED_MAX = 1200.0      # px/s cap
RAMP_SECONDS = 3.0      # time to ramp from SPEED_MIN to SPEED_MAX

MATCH_DIST = 0.3        # max wrist movement (normalized) between frames to be "the same hand"
PINCH_TOUCH = 0.25      # thumb-index tip distance / palm length below which tips "touch"
PINCH_INDEX_MIN_EXT = 1.25   # index tip must be this far from wrist / palm length (rules out a fist)
ZOOM_STEP = 0.20        # change in normalized pinch distance per zoom step
ZOOM_MIN_INTERVAL = 0.12   # seconds between zoom steps
ZOOM_EMA = 0.5          # smoothing for the pinch distance
ZOOM_MAX_LAG_STEPS = 3  # reference never trails the live distance by more than this many steps
ZOOM_EXIT_FRAMES = 6    # consecutive non-pinch frames before zoom mode ends
KEY_EQUAL = 24          # ANSI '=' virtual key code (Cmd+= zooms in)
KEY_MINUS = 27          # ANSI '-' virtual key code (Cmd+- zooms out)
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 30
MAX_CONSECUTIVE_READ_FAILURES = 30

DEFAULT_MODEL = Path(__file__).resolve().parent / "models" / "gesture_recognizer.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/"
    "gesture_recognizer/float16/latest/gesture_recognizer.task"
)

NONE = "NONE"           # label for "no hand"; also the idle confirmed state
THUMB_UP = "Thumb_Up"
THUMB_DOWN = "Thumb_Down"
FIST = "Closed_Fist"
PALM = "Open_Palm"
PINCH = "Pinch"         # synthetic label from landmarks, not from the recognizer

ACTION_LABELS = {THUMB_UP, THUMB_DOWN, PINCH}
MODE_LABELS = {FIST, PALM}
CONTROL_LABELS = ACTION_LABELS | MODE_LABELS


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Pure logic (no camera / MediaPipe / Quartz imports): unit-testable
# ---------------------------------------------------------------------------
class GestureDebouncer:
    """Turns a per-frame label stream into a stable confirmed gesture.

    - A label different from the confirmed one becomes confirmed after
      `confirm` consecutive identical frames.
    - A confirmed gesture falls back to NONE (idle) after `release`
      consecutive frames that differ from it.
    """

    def __init__(self, confirm: int = CONFIRM_FRAMES, release: int = RELEASE_FRAMES):
        self.confirm = confirm
        self.release = release
        self.confirmed = NONE
        self._differing = 0
        self._candidate: str | None = None
        self._candidate_n = 0

    def update(self, label: str) -> str:
        if label == self.confirmed:
            self._differing = 0
            self._candidate = None
            self._candidate_n = 0
            return self.confirmed

        self._differing += 1
        if label == self._candidate:
            self._candidate_n += 1
        else:
            self._candidate = label
            self._candidate_n = 1

        if self._candidate_n >= self.confirm:
            self.confirmed = label
            self._differing = 0
            self._candidate = None
            self._candidate_n = 0
        elif self.confirmed != NONE and self._differing >= self.release:
            self.confirmed = NONE
            self._differing = 0
            if self._candidate == NONE:  # NONE is now the confirmed state
                self._candidate = None
                self._candidate_n = 0
        return self.confirmed


class ScrollRamp:
    """Hold duration (s) -> scroll speed (px/s)."""

    def __init__(self, v_min: float = SPEED_MIN, v_max: float = SPEED_MAX,
                 seconds: float = RAMP_SECONDS):
        self.v_min, self.v_max, self.seconds = v_min, v_max, seconds

    def speed(self, held: float) -> float:
        frac = 0.0 if self.seconds <= 0 else min(1.0, max(0.0, held / self.seconds))
        return self.v_min + (self.v_max - self.v_min) * frac


@dataclass
class Hand:
    """One detected hand, reduced to what the controller needs."""
    label: str                          # raw recognizer category
    score: float
    wrist: tuple[float, float]          # normalized image coordinates
    pinch_d: float | None = None        # thumb-tip/index-tip distance / palm length
    index_ext: float | None = None      # index-tip/wrist distance / palm length

    def control_label(self) -> str:
        """The label this hand contributes: PINCH pose beats the recognizer's
        label; non-control gestures collapse to NONE."""
        if (self.pinch_d is not None and self.index_ext is not None
                and self.pinch_d < PINCH_TOUCH and self.index_ext > PINCH_INDEX_MIN_EXT):
            return PINCH
        return self.label if self.label in CONTROL_LABELS else NONE


def hand_from_landmarks(label: str, score: float, lms) -> Hand:
    """Build a Hand from 21 landmarks (objects with .x and .y). 2D only."""
    def dist(a, b):
        return math.hypot(a.x - b.x, a.y - b.y)

    wrist = (lms[0].x, lms[0].y)
    scale = dist(lms[0], lms[9])
    if scale < 1e-6:
        return Hand(label, score, wrist)
    return Hand(label, score, wrist,
                pinch_d=dist(lms[4], lms[8]) / scale,
                index_ext=dist(lms[8], lms[0]) / scale)


class HandSelector:
    """Picks the single hand that controls the tool; the other is ignored.

    No owner yet: candidates are hands showing a control gesture (action
    gestures outrank fist/palm, then recognizer score; a candidate near last
    frame's candidate is preferred). Once the debouncer confirms a gesture,
    the hand that produced it becomes the owner and is the only hand fed until
    the confirmed gesture returns to idle.
    """

    def __init__(self):
        self._owner: tuple[float, float] | None = None
        self._last_candidate: tuple[float, float] | None = None

    @staticmethod
    def _nearest(hands, pos):
        best, best_d = None, MATCH_DIST
        for h in hands:
            d = math.hypot(h.wrist[0] - pos[0], h.wrist[1] - pos[1])
            if d <= best_d:
                best, best_d = h, d
        return best

    def pick(self, hands: list[Hand]) -> Hand | None:
        if self._owner is not None:
            return self._nearest(hands, self._owner)
        cands = [h for h in hands if h.control_label() != NONE]
        if not cands:
            return None
        if self._last_candidate is not None:
            near = self._nearest(cands, self._last_candidate)
            if near is not None:
                return near
        return max(cands, key=lambda h: (h.control_label() in ACTION_LABELS, h.score))

    def commit(self, picked: Hand | None, confirmed: str) -> None:
        """Call after the controller has consumed this frame."""
        if confirmed == NONE:
            self._owner = None
        elif picked is not None:
            self._owner = picked.wrist
        self._last_candidate = picked.wrist if picked is not None else None


class ZoomTracker:
    """Pinch distance stream -> +1 (zoom in) / -1 (zoom out) / 0 per update."""

    def __init__(self, step: float = ZOOM_STEP, min_interval: float = ZOOM_MIN_INTERVAL,
                 ema: float = ZOOM_EMA, max_lag_steps: int = ZOOM_MAX_LAG_STEPS):
        self.step, self.min_interval = step, min_interval
        self.ema, self.max_lag = ema, max_lag_steps * step
        self.reset()

    def reset(self) -> None:
        self._ref: float | None = None
        self._smooth: float | None = None
        self._last_emit = -math.inf

    def update(self, d: float, now: float) -> int:
        self._smooth = d if self._smooth is None else self.ema * d + (1 - self.ema) * self._smooth
        s = self._smooth
        if self._ref is None:
            self._ref = s
            return 0
        self._ref = min(max(self._ref, s - self.max_lag), s + self.max_lag)
        if now - self._last_emit < self.min_interval:
            return 0
        delta = s - self._ref
        if delta >= self.step:
            self._ref += self.step
            self._last_emit = now
            return 1
        if delta <= -self.step:
            self._ref -= self.step
            self._last_emit = now
            return -1
        return 0


@dataclass
class ScrollState:
    """Shared between the main (vision) thread and the scroll thread."""
    lock: threading.Lock = field(default_factory=threading.Lock)
    direction: int = 0              # +1 = up, -1 = down, 0 = not scrolling
    started_at: float = 0.0         # monotonic time the current hold began
    pending_nudge: int = 0          # signed px to emit once, then cleared


class Controller:
    """Confirmed gestures -> enabled flag + scroll/zoom intent. Starts disabled.

    After step(), `last_zoom` is +1 / -1 / 0 for the caller to act on.
    """

    def __init__(self, state: ScrollState):
        self.state = state
        self.debouncer = GestureDebouncer()
        self.zoom = ZoomTracker()
        self.enabled = False
        self.last_zoom = 0
        self._pinch_exit_n = 0

    def step(self, label: str, now: float, pinch_d: float | None = None) -> list[str]:
        """Feed one frame's label (and the active hand's pinch distance, if
        known); returns human-readable events to log."""
        events: list[str] = []
        self.last_zoom = 0

        # Zoom mode survives while the fingers spread: the hand is still there
        # (pinch_d known) but shows no control gesture. Other labels (hand lost,
        # or a stable fist/palm/thumb) end it after ZOOM_EXIT_FRAMES frames.
        if self.debouncer.confirmed == PINCH:
            if label == PINCH or (label == NONE and pinch_d is not None):
                label = PINCH
                self._pinch_exit_n = 0
            else:
                self._pinch_exit_n += 1
                if self._pinch_exit_n < ZOOM_EXIT_FRAMES:
                    label = PINCH
        else:
            self._pinch_exit_n = 0

        prev = self.debouncer.confirmed
        confirmed = self.debouncer.update(label)

        if confirmed != prev:
            events.append(f"gesture confirmed: {confirmed}")
            if confirmed == PALM and not self.enabled:
                self.enabled = True
                events.append("ENABLED")
            elif confirmed == FIST and self.enabled:
                self.enabled = False
                events.append("DISABLED")

        if self.enabled and confirmed == PINCH:
            if pinch_d is not None:
                self.last_zoom = self.zoom.update(pinch_d, now)
                if self.last_zoom:
                    events.append("ZOOM in" if self.last_zoom > 0 else "ZOOM out")
        else:
            self.zoom.reset()

        desired = 0
        if self.enabled:
            desired = {THUMB_UP: 1, THUMB_DOWN: -1}.get(confirmed, 0)

        with self.state.lock:
            if desired != self.state.direction:
                self.state.direction = desired
                if desired:
                    self.state.started_at = now
                    self.state.pending_nudge = desired * NUDGE_PX
                    events.append(f"SCROLL {'up' if desired > 0 else 'down'} started")
                else:
                    self.state.pending_nudge = 0
                    events.append("SCROLL stopped")
        return events


# ---------------------------------------------------------------------------
# Edges: Quartz output, scroll thread, camera + MediaPipe
# ---------------------------------------------------------------------------
def post_scroll(Quartz, pixels: int) -> None:
    """Post one vertical pixel-unit scroll event. Positive = wheel up."""
    if pixels == 0:
        return
    ev = Quartz.CGEventCreateScrollWheelEvent(
        None, Quartz.kCGScrollEventUnitPixel, 1, int(pixels)
    )
    Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)


def post_zoom(Quartz, direction: int) -> None:
    """Post Cmd+= (direction > 0) or Cmd+- (direction < 0)."""
    key = KEY_EQUAL if direction > 0 else KEY_MINUS
    for down in (True, False):
        ev = Quartz.CGEventCreateKeyboardEvent(None, key, down)
        Quartz.CGEventSetFlags(ev, Quartz.kCGEventFlagMaskCommand)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)


def hands_from_result(result) -> list[Hand]:
    hands = []
    for i, lms in enumerate(result.hand_landmarks or []):
        if not lms:
            continue
        cats = result.gestures[i] if i < len(result.gestures or []) else []
        cat = cats[0] if cats else None
        hands.append(hand_from_landmarks(
            (cat.category_name if cat else NONE) or NONE,
            cat.score if cat else 0.0,
            lms,
        ))
    return hands


def scroll_loop(state: ScrollState, stop: threading.Event, invert: bool,
                speed_scale: float = 1.0) -> None:
    import Quartz

    sign = -1 if invert else 1
    ramp = ScrollRamp(SPEED_MIN * speed_scale, SPEED_MAX * speed_scale)
    period = 1.0 / EMIT_HZ
    carry = 0.0
    last = time.monotonic()
    last_dir = 0

    while not stop.wait(period):
        now = time.monotonic()
        dt = min(now - last, 0.1)
        last = now

        with state.lock:
            direction = state.direction
            started = state.started_at
            nudge = state.pending_nudge
            state.pending_nudge = 0

        if direction != last_dir:
            carry = 0.0
            last_dir = direction
        if direction == 0:
            continue

        carry += ramp.speed(now - started) * dt * direction
        whole = int(carry)  # truncates toward zero; remainder carries over
        carry -= whole
        post_scroll(Quartz, sign * (whole + int(nudge * speed_scale)))


def check_accessibility() -> bool:
    try:
        from ApplicationServices import AXIsProcessTrusted
    except ImportError:
        log("WARNING: could not import ApplicationServices; skipping Accessibility check")
        return True
    return bool(AXIsProcessTrusted())


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Hand-gesture scroller for macOS")
    p.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL,
                   help=f"path to gesture_recognizer.task (default {DEFAULT_MODEL})")
    p.add_argument("--invert", action="store_true", help="flip scroll direction")
    p.add_argument("--speed-scale", type=float, default=1.0,
                   help="multiply scroll speeds and nudge (default 1.0; 0.5 = half speed)")
    p.add_argument("--verbose", action="store_true", help="log hand found/lost")
    p.add_argument("--debug-pinch", action="store_true",
                   help="print pinch metrics ~3x/s while a hand is visible (for tuning)")
    p.add_argument("--ignore-accessibility-check", action="store_true",
                   help="continue even if Accessibility permission looks missing")
    return p.parse_args()


def main() -> int:
    args = parse_args()

    if not args.model.is_file():
        log(f"ERROR: model not found at {args.model}")
        log(f"Download it from {MODEL_URL}")
        log(f"and save it as {args.model} (or pass --model PATH).")
        return 2

    if not args.ignore_accessibility_check and not check_accessibility():
        log("ERROR: Accessibility permission is missing, so scroll events would be ignored.")
        log("Grant it to your terminal app in System Settings > Privacy & Security > "
            "Accessibility, then restart the terminal. "
            "(Override with --ignore-accessibility-check.)")
        return 2

    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    cap = cv2.VideoCapture(args.camera, cv2.CAP_AVFOUNDATION)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)
    ok, _ = cap.read() if cap.isOpened() else (False, None)
    if not ok:
        cap.release()
        log(f"ERROR: cannot read from camera {args.camera}. Try --camera N, and check "
            "Camera permission for your terminal in System Settings > Privacy & Security.")
        return 3

    recognizer = vision.GestureRecognizer.create_from_options(
        vision.GestureRecognizerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(args.model)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
        )
    )
    import Quartz

    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGTERM, lambda *_: stop.set())

    state = ScrollState()
    controller = Controller(state)
    selector = HandSelector()
    scroller = threading.Thread(target=scroll_loop,
                                args=(state, stop, args.invert, args.speed_scale),
                                daemon=True, name="scroll")
    scroller.start()

    log(f"started: camera={args.camera} model={args.model.name} invert={args.invert} "
        f"speed_scale={args.speed_scale}")
    log("DISABLED (show an open palm to enable; Ctrl+C to quit)")

    exit_code = 0
    failures = 0
    last_ts_ms = -1
    hand_present = False
    last_debug = 0.0
    try:
        while not stop.is_set():
            ok, frame = cap.read()
            if not ok:
                failures += 1
                if failures >= MAX_CONSECUTIVE_READ_FAILURES:
                    log("ERROR: camera stopped delivering frames")
                    exit_code = 3
                    break
                continue
            failures = 0

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            ts_ms = max(int(time.monotonic() * 1000), last_ts_ms + 1)
            last_ts_ms = ts_ms
            result = recognizer.recognize_for_video(image, ts_ms)

            hands = hands_from_result(result)
            picked = selector.pick(hands)
            label = picked.control_label() if picked else NONE

            if args.verbose and bool(hands) != hand_present:
                hand_present = bool(hands)
                log("hand found" if hand_present else "hand lost")

            now = time.monotonic()
            if args.debug_pinch and hands and now - last_debug >= 0.33:
                last_debug = now
                for h in hands:
                    d = "n/a" if h.pinch_d is None else f"{h.pinch_d:.2f}"
                    e = "n/a" if h.index_ext is None else f"{h.index_ext:.2f}"
                    mark = "*" if h is picked else " "
                    log(f"{mark}hand label={h.label} d={d} ext={e} -> {h.control_label()}")

            events = controller.step(label, now, picked.pinch_d if picked else None)
            selector.commit(picked, controller.debouncer.confirmed)
            if controller.last_zoom:
                post_zoom(Quartz, controller.last_zoom)

            for event in events:
                if args.verbose or not event.startswith("gesture confirmed"):
                    log(event)
    finally:
        with state.lock:
            state.direction = 0
            state.pending_nudge = 0
        stop.set()
        scroller.join(timeout=1.0)
        cap.release()
        recognizer.close()
        log("stopped")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
