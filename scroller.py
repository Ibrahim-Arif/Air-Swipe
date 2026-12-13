#!/usr/bin/env python3
"""Air Swipe: hand-gesture scroller for macOS. See SPEC.md.

Point with one index finger (other fingers curled) and swipe it up or down
in front of the camera to scroll, like flicking a touchscreen: the page
coasts and slows to a stop; swipe again to continue. Slow movements (such as
bringing the finger back) are ignored. Thumb-index pinch + spread zooms
(currently off by default; enable with --zoom).
BOTH hands showing closed fists disables; BOTH showing open palms enables
(each plays a different sound). Stop with Ctrl+C.

    python scroller.py [--camera N | --list-cameras] [--model PATH] [--invert] [--speed-scale F]
                       [--two-hand [--swap-hands]] [--zoom] [--no-sound] [--verbose] [--debug]

With --two-hand, each hand scrolls one way: the right hand scrolls down (swipe
the fingertip up), the left hand scrolls up (swipe the fingertip down).
"""

from __future__ import annotations

import argparse
import math
import signal
import subprocess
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
EMIT_HZ = 60            # scroll event rate while coasting

# Swipe scrolling. Speeds are in palm lengths per second so they don't depend
# on how far the hand is from the camera.
POINT_INDEX_MIN_EXT = 1.5    # index tip this far from wrist / palm length = extended
POINT_OTHERS_MAX_EXT = 1.3   # middle/ring/pinky tips closer than this = curled
SWIPE_MIN_SPEED = 3.0        # fingertip-DOWN speed that counts as a swipe (scroll up)
SWIPE_MIN_SPEED_UP = 2.0     # fingertip-UP speed that counts (scroll down); raising a finger is slower
SWIPE_HOLD_RATIO = 0.6       # a swipe lasts while speed stays above this fraction of the minimum
SWIPE_EMA = 0.5              # smoothing of the fingertip velocity
SWIPE_MAX_GAP = 0.2          # s without a fingertip sample before tracking restarts
SWIPE_RETURN_LOCKOUT = 2.0   # s after a fingertip-UP swipe (scroll down) when fingertip-down motion is ignored
SWIPE_LOCKOUT_AFTER_DOWN = 1.0  # s after a fingertip-DOWN swipe (scroll up) when fingertip-up motion is ignored
SWIPE_OVERRIDE_SPEED = 10.0  # a stroke this fast breaks through a lockout...
SWIPE_OVERRIDE_MIN_AGE = 0.5  # ...but only this long after the previous swipe (not its immediate return)
FLICK_GAIN = 125.0           # scroll px/s per (palm length/s) of swipe speed
FLICK_MAX_VELOCITY = 1250.0  # px/s cap
MOMENTUM_TAU = 0.35          # s; coasting speed decays as exp(-t / tau)
MOMENTUM_STOP = 30.0         # px/s below which coasting stops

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
FIST = "Closed_Fist"
PALM = "Open_Palm"
PINCH = "Pinch"         # synthetic label from landmarks, not from the recognizer
POINT = "Point"         # synthetic: index finger out, others curled -> swipe scroll
BOTH_FISTS = "BothFists"    # synthetic: two hands, both closed fists -> disable
BOTH_PALMS = "BothPalms"    # synthetic: two hands, both open palms -> enable

# One hand can only perform these. Fist/palm only count when BOTH hands show them.
ACTION_LABELS = {POINT, PINCH}
MODE_LABELS = {FIST, PALM}

MODE_CONFIRM_FRAMES = 6     # both-hands enable/disable must hold this long (~0.2 s)
SOUND_ENABLE = "/System/Library/Sounds/Glass.aiff"    # bright chime
SOUND_DISABLE = "/System/Library/Sounds/Basso.aiff"   # low thud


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


class SwipeTracker:
    """Fingertip vertical position stream -> flick speed.

    update() returns the signed peak swipe speed (palm lengths/s, positive =
    fingertip moving DOWN the image) while a swipe is in progress, else 0.0.
    A swipe starts when the smoothed speed reaches the minimum for its
    direction (`min_speed` for fingertip-down, `min_speed_up` for fingertip-up;
    raising a finger fast is harder than dropping it, so the latter may be
    lower), continues while it stays above `hold_ratio` of that in the same
    direction, and ends otherwise. Slower motion is ignored.

    Return-stroke lockout: after a swipe the hand naturally comes back the
    other way, often quickly. For a while after the last frame of a swipe
    (`lockout` after a fingertip-up swipe, whose return is a fast drop;
    `lockout_after_down` after a fingertip-down swipe, whose return is a slow
    lift), motion in the *opposite* direction is ignored, and turning around
    during a swipe just ends it. The one exception is a deliberate hard
    stroke (>= `override_speed`) made at least `override_age` after the last
    swipe frame: that is a real reversal and goes through. Swiping the same
    way again is never restricted; once the lockout has passed, either
    direction works at its normal minimum.

    For tuning, `suppressed` counts ignored return strokes and `near_miss` is
    set (and should be cleared by the caller) to the peak speed of a slow
    movement that never became a swipe.
    """

    NEAR_MISS_MIN = 1.5     # palms/s: slower movements are not worth reporting

    def __init__(self, min_speed: float = SWIPE_MIN_SPEED, hold_ratio: float = SWIPE_HOLD_RATIO,
                 ema: float = SWIPE_EMA, max_gap: float = SWIPE_MAX_GAP,
                 lockout: float = SWIPE_RETURN_LOCKOUT, min_speed_up: float | None = None,
                 lockout_after_down: float = SWIPE_LOCKOUT_AFTER_DOWN,
                 override_speed: float = SWIPE_OVERRIDE_SPEED,
                 override_age: float = SWIPE_OVERRIDE_MIN_AGE, direction: int = 0):
        self.direction = direction      # +1 / -1: only swipe that way (two-hand mode); 0: both
        self.min_speed, self.hold_ratio = min_speed, hold_ratio
        self.lockout_after_down = lockout_after_down
        self.override_speed, self.override_age = override_speed, override_age
        self.min_speed_up = min_speed if min_speed_up is None else min_speed_up
        self.ema, self.max_gap = ema, max_gap
        self.lockout = lockout
        self.suppressed = 0
        self.near_miss: float | None = None
        self._lock_dir = 0          # sign of the return stroke being guarded against
        self._lock_until = -math.inf
        self._lock_len = lockout
        self._last_swipe = -math.inf    # time of the last frame of a swipe
        self.reset()

    def reset(self) -> None:
        """Forget the motion in progress (call when the fingertip is no longer
        tracked). The return-stroke lockout is deliberately kept: it is
        time-based, and the pointing pose often drops for a moment during the
        fast return stroke, which must not cancel it."""
        self._prev: tuple[float, float] | None = None
        self._v = 0.0
        self._peak = 0.0
        self._counted = False       # already counted this suppressed episode
        self._near = 0.0            # peak of the current slow movement

    @property
    def speed(self) -> float:
        """Current smoothed signed fingertip speed (for debugging)."""
        return self._v

    def min_for(self, v: float) -> float:
        """Minimum speed that starts a swipe in the direction of `v`."""
        return self.min_speed_up if v < 0 else self.min_speed

    def _locked(self, v: float, now: float) -> bool:
        if not (self._lock_dir and v * self._lock_dir > 0 and now < self._lock_until):
            return False
        # A deliberate, hard stroke made after the hand has had a moment to
        # settle is a real reversal, not the immediate return.
        if abs(v) >= self.override_speed and now - self._last_swipe >= self.override_age:
            return False
        return True

    def _note_slow(self, v: float) -> None:
        """Track slow movements that stayed below the swipe minimum."""
        if abs(v) >= self.NEAR_MISS_MIN and abs(v) < self.min_for(v):
            if self._near * v < 0:                       # direction flipped: new movement
                self._near = 0.0
            if abs(v) > abs(self._near):
                self._near = v
        elif self._near and abs(v) < self.NEAR_MISS_MIN * 0.7:
            self.near_miss, self._near = self._near, 0.0

    def update(self, y: float, scale: float, now: float) -> float:
        prev, self._prev = self._prev, (y, now)
        if prev is None or scale <= 1e-6 or now - prev[1] > self.max_gap or now <= prev[1]:
            self._v = 0.0
            self._peak = 0.0
            self._near = 0.0
            return 0.0
        inst = (y - prev[0]) / scale / (now - prev[1])
        self._v = self.ema * inst + (1 - self.ema) * self._v
        v = self._v
        if self._peak == 0.0:
            if self.direction and v * self.direction < 0:
                self._counted = False   # one-way tracker: the other way is just the hand returning
            elif abs(v) >= self.min_for(v):
                self._near = 0.0
                if self._locked(v, now):
                    if not self._counted:       # a guarded return stroke
                        self._counted = True
                        self.suppressed += 1
                else:
                    self._peak = v
                    self._lock_dir = -1 if v > 0 else 1
                    self._lock_len = self.lockout_after_down if v > 0 else self.lockout
                    self._lock_until = now + self._lock_len
                    self._last_swipe = now
            else:
                self._counted = False
                if not self._locked(v, now):
                    self._note_slow(v)
        elif v * self._peak > 0:                      # same direction
            if abs(v) >= self.min_for(v) * self.hold_ratio:
                if abs(v) > abs(self._peak):
                    self._peak = v
                self._lock_until = now + self._lock_len
                self._last_swipe = now
            else:
                self._peak = 0.0
        else:                                          # turned around: swipe over
            self._peak = 0.0
        return self._peak


@dataclass
class Hand:
    """One detected hand, reduced to what the controller needs."""
    label: str                          # raw recognizer category
    score: float
    wrist: tuple[float, float]          # normalized image coordinates
    pinch_d: float | None = None        # thumb-tip/index-tip distance / palm length
    index_ext: float | None = None      # index-tip/wrist distance / palm length
    others_ext: float | None = None     # largest of middle/ring/pinky tip/wrist / palm length
    tip_y: float | None = None          # index fingertip y (normalized, 0 = top)
    scale: float | None = None          # palm length in normalized image units
    side: str = ""                      # "Left" / "Right" (the user's own hand), if known

    def control_label(self) -> str:
        """The action pose this hand shows, from landmarks: PINCH (thumb and
        index tips touching, index extended), POINT (index extended, other
        fingers curled), else NONE. The recognizer's label is not used."""
        if self.pinch_d is None or self.index_ext is None:
            return NONE
        if self.pinch_d < PINCH_TOUCH and self.index_ext > PINCH_INDEX_MIN_EXT:
            return PINCH
        if (self.others_ext is not None and self.index_ext > POINT_INDEX_MIN_EXT
                and self.others_ext < POINT_OTHERS_MAX_EXT):
            return POINT
        return NONE

    def mode_label(self) -> str:
        """FIST / PALM if this hand shows one (and is not in an action pose),
        else NONE. Only meaningful when combined across both hands."""
        if self.control_label() != NONE:
            return NONE
        return self.label if self.label in MODE_LABELS else NONE


def both_hands_mode(hands: list[Hand]) -> str:
    """BOTH_FISTS / BOTH_PALMS only when exactly two hands show the same
    mode gesture; anything else (one hand, mixed, thumbs...) is NONE."""
    if len(hands) != 2:
        return NONE
    labels = {h.mode_label() for h in hands}
    if labels == {FIST}:
        return BOTH_FISTS
    if labels == {PALM}:
        return BOTH_PALMS
    return NONE


def hand_from_landmarks(label: str, score: float, lms, side: str = "") -> Hand:
    """Build a Hand from 21 landmarks (objects with .x and .y). 2D only."""
    def dist(a, b):
        return math.hypot(a.x - b.x, a.y - b.y)

    wrist = (lms[0].x, lms[0].y)
    scale = dist(lms[0], lms[9])
    if scale < 1e-6:
        return Hand(label, score, wrist, side=side)
    return Hand(label, score, wrist, side=side,
                pinch_d=dist(lms[4], lms[8]) / scale,
                index_ext=dist(lms[8], lms[0]) / scale,
                others_ext=max(dist(lms[i], lms[0]) for i in (12, 16, 20)) / scale,
                tip_y=lms[8].y,
                scale=scale)


class HandSelector:
    """Picks the single hand that controls the tool; the other is ignored.

    No owner yet: candidates are hands showing an action pose (pointing or
    pinch). Fist and palm are never candidates: they only matter when
    both hands show them (see both_hands_mode). Highest recognizer score wins,
    and a candidate near last frame's candidate is preferred. Once the
    debouncer confirms a gesture, the hand that produced it becomes the owner
    and is the only hand fed until the confirmed gesture returns to idle.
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
        return max(cands, key=lambda h: h.score)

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
    velocity: float = 0.0   # px/s; positive = scroll up. Set by swipes, decayed by the scroll thread


def apply_flick(state: "ScrollState", flick: float, was_swiping: bool) -> float:
    """Set the shared scroll velocity from a swipe's peak speed. A new swipe the
    same way the page is still coasting only ever speeds it up (one stroke can
    split in two, and the weaker half must not cut the scroll short); a swipe
    the other way replaces it. Returns the velocity that is now set."""
    velocity = max(-FLICK_MAX_VELOCITY, min(FLICK_MAX_VELOCITY, flick * FLICK_GAIN))
    with state.lock:
        cur = state.velocity
        if not was_swiping and cur * velocity > 0 and abs(cur) > abs(velocity):
            velocity = cur
        state.velocity = velocity
    return velocity


class Controller:
    """Confirmed gestures -> enabled flag + scroll/zoom intent. Starts disabled.

    Two independent gesture streams:
    - `label` (active hand: point / pinch) -> swipe scroll and zoom
    - `both` (BOTH_FISTS / BOTH_PALMS, from both_hands_mode) -> disable / enable,
      held for MODE_CONFIRM_FRAMES.

    After step(), `last_zoom` is +1 / -1 / 0 for the caller to act on, and the
    returned events contain "ENABLED" / "DISABLED" when the state flips.
    """

    def __init__(self, state: ScrollState, zoom_enabled: bool = True, swipe_enabled: bool = True):
        self.state = state
        self.zoom_enabled = zoom_enabled    # False: pinch is still recognized but does nothing
        self.swipe_enabled = swipe_enabled  # False in two-hand mode: TwoHandScroll does the swiping
        self.debouncer = GestureDebouncer()
        self.mode_debouncer = GestureDebouncer(confirm=MODE_CONFIRM_FRAMES)
        self.zoom = ZoomTracker()
        self.swipe = SwipeTracker(min_speed_up=SWIPE_MIN_SPEED_UP)
        self.enabled = False
        self.last_zoom = 0
        self._pinch_exit_n = 0
        self._swiping = False
        self._swipe_peak = 0.0
        self.finished_swipe: float | None = None   # peak speed of a swipe that ended this step

    def step(self, label: str, now: float, pinch_d: float | None = None,
             both: str = NONE, tip: tuple[float, float] | None = None) -> list[str]:
        """Feed one frame: the active hand's label (and its pinch distance, if
        known), the both-hands mode, and the active index fingertip as
        (y, palm_length); returns human-readable events."""
        events: list[str] = []
        self.last_zoom = 0
        self.finished_swipe = None

        # Zoom mode survives while the fingers spread: the hand is still there
        # (pinch_d known) but shows no action pose. Other labels (hand lost, or
        # a stable pointing pose) end it after ZOOM_EXIT_FRAMES frames.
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

        mode_prev = self.mode_debouncer.confirmed
        mode = self.mode_debouncer.update(both)
        if mode != mode_prev:
            events.append(f"gesture confirmed: {mode}")
            if mode == BOTH_PALMS and not self.enabled:
                self.enabled = True
                events.append("ENABLED")
            elif mode == BOTH_FISTS and self.enabled:
                self.enabled = False
                events.append("DISABLED")

        if self.enabled and self.zoom_enabled and confirmed == PINCH:
            if pinch_d is not None:
                self.last_zoom = self.zoom.update(pinch_d, now)
                if self.last_zoom:
                    events.append("ZOOM in" if self.last_zoom > 0 else "ZOOM out")
        else:
            self.zoom.reset()

        flick = 0.0
        if self.enabled and self.swipe_enabled and confirmed == POINT and tip is not None:
            ignored_before = self.swipe.suppressed
            flick = self.swipe.update(tip[0], tip[1], now)
            if self.swipe.suppressed > ignored_before:
                events.append(f"ignored return stroke ({self.swipe.speed:+.1f} palms/s)")
            if self.swipe.near_miss is not None:
                nm, self.swipe.near_miss = self.swipe.near_miss, None
                events.append(f"slow {'down' if nm > 0 else 'up'} movement ignored: peak "
                              f"{abs(nm):.1f} palms/s, needs {self.swipe.min_for(nm):.1f}")
        else:
            self.swipe.reset()

        if flick:
            # Finger moving down drags the page down: the view moves toward
            # earlier content, i.e. scroll up (positive velocity).
            velocity = apply_flick(self.state, flick, self._swiping)
            self._swipe_peak = flick
            if not self._swiping:
                self._swiping = True
                events.append(f"SCROLL {'up' if velocity > 0 else 'down'} (swipe)")
        else:
            if self._swiping:
                self.finished_swipe = self._swipe_peak
                events.append(f"  swipe peak {abs(self._swipe_peak):.1f} palms/s "
                              f"(fingertip moving {'down' if self._swipe_peak > 0 else 'up'})")
            self._swiping = False

        if not self.enabled:
            with self.state.lock:
                self.state.velocity = 0.0   # disabling stops any coasting at once
        return events


class _Lane:
    """One hand's scroll lane in two-hand mode: its own pose debouncer and a
    swipe tracker that only reacts to one direction."""

    def __init__(self, side: str, direction: int):
        self.side = side
        self.name = "down" if direction < 0 else "up"       # what this hand scrolls
        self.debouncer = GestureDebouncer()
        self.swipe = SwipeTracker(min_speed_up=SWIPE_MIN_SPEED_UP, direction=direction)
        self.swiping = False
        self.was_swiping = False
        self.peak = 0.0
        self.started = -math.inf


class TwoHandScroll:
    """Two-hand mode: the right hand only scrolls down, the left hand only
    scrolls up (swap_hands reverses that). Each hand needs the pointing pose
    and only its natural stroke counts (fingertip up for the down hand,
    fingertip down for the up hand); the return stroke is ignored by
    direction, so no timing lockout is needed. If both hands swipe at once the
    one that started last wins. Enable/disable stays with the Controller."""

    def __init__(self, state: ScrollState, swap_hands: bool = False):
        self.state = state
        down_side, up_side = ("Left", "Right") if swap_hands else ("Right", "Left")
        self.lanes = [_Lane(down_side, -1), _Lane(up_side, +1)]

    def step(self, hands: list[Hand], enabled: bool, now: float) -> list[str]:
        events: list[str] = []
        active = []
        for lane in self.lanes:
            mine = [h for h in hands if h.side == lane.side]
            hand = max(mine, key=lambda h: h.score) if mine else None
            confirmed = lane.debouncer.update(hand.control_label() if hand else NONE)
            flick = 0.0
            if (enabled and confirmed == POINT and hand is not None
                    and hand.tip_y is not None and hand.scale is not None):
                flick = lane.swipe.update(hand.tip_y, hand.scale, now)
            else:
                lane.swipe.reset()
            lane.was_swiping = lane.swiping
            if flick:
                if not lane.swiping:
                    lane.swiping = True
                    lane.started = now
                    events.append(f"SCROLL {lane.name} (swipe, {lane.side.lower()} hand)")
                lane.peak = flick
                active.append(lane)
            else:
                if lane.swiping:
                    events.append(f"  swipe peak {abs(lane.peak):.1f} palms/s "
                                  f"({lane.side.lower()} hand)")
                lane.swiping = False
        if active:
            lead = max(active, key=lambda l: l.started)
            apply_flick(self.state, lead.peak, lead.was_swiping)
        return events


REMOTE_CAMERA_WORDS = ("iphone", "ipad", "continuity", "desk view")
BUILTIN_CAMERA_WORDS = ("facetime", "built-in", "builtin")


def choose_camera(cameras: list[tuple[int, str]]) -> int | None:
    """Pick the Mac's own camera from (index, name) pairs. Prefers a device
    named like a built-in camera; otherwise the first one that is not an
    iPhone/iPad (Continuity Camera) or Desk View. None if nothing qualifies."""
    local = [(i, n) for i, n in cameras
             if not any(w in n.lower() for w in REMOTE_CAMERA_WORDS)]
    for i, n in local:
        if any(w in n.lower() for w in BUILTIN_CAMERA_WORDS):
            return i
    return local[0][0] if local else None


# ---------------------------------------------------------------------------
# Edges: Quartz output, scroll thread, camera + MediaPipe
# ---------------------------------------------------------------------------
def list_cameras() -> list[tuple[int, str]] | None:
    """(OpenCV index, name) for each video device, in the order OpenCV's
    AVFoundation backend enumerates them. None if AVFoundation is unavailable."""
    try:
        import AVFoundation as AVF
    except ImportError:
        return None
    devices = list(AVF.AVCaptureDevice.devicesWithMediaType_(AVF.AVMediaTypeVideo) or [])
    devices += list(AVF.AVCaptureDevice.devicesWithMediaType_(AVF.AVMediaTypeMuxed) or [])
    return [(i, str(d.localizedName())) for i, d in enumerate(devices)]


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


def play_sound(path: str) -> None:
    """Fire-and-forget macOS system sound; never blocks or raises."""
    if not Path(path).is_file():
        return

    def run():
        try:
            subprocess.run(["afplay", path], stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, check=False)
        except OSError:
            pass

    threading.Thread(target=run, daemon=True, name="sound").start()


def hands_from_result(result) -> list[Hand]:
    hands = []
    for i, lms in enumerate(result.hand_landmarks or []):
        if not lms:
            continue
        cats = result.gestures[i] if i < len(result.gestures or []) else []
        cat = cats[0] if cats else None
        sides = result.handedness[i] if i < len(getattr(result, "handedness", None) or []) else []
        side = (sides[0].category_name if sides else "") or ""
        hands.append(hand_from_landmarks(
            (cat.category_name if cat else NONE) or NONE,
            cat.score if cat else 0.0,
            lms,
            side,
        ))
    return hands


def scroll_loop(state: ScrollState, stop: threading.Event, invert: bool,
                speed_scale: float = 1.0) -> None:
    """Emit scroll events for the shared velocity, which decays exponentially
    (momentum). The distance per tick is the exact integral of the decay, so
    the total scrolled does not depend on the tick rate."""
    import Quartz

    sign = -1 if invert else 1
    period = 1.0 / EMIT_HZ
    carry = 0.0
    last = time.monotonic()

    while not stop.wait(period):
        now = time.monotonic()
        dt = min(now - last, 0.1)
        last = now

        decay = math.exp(-dt / MOMENTUM_TAU)
        with state.lock:
            v = state.velocity
            if v != 0.0:
                nv = v * decay
                state.velocity = 0.0 if abs(nv) < MOMENTUM_STOP else nv
        if v == 0.0:
            carry = 0.0
            continue

        carry += v * MOMENTUM_TAU * (1.0 - decay) * speed_scale
        whole = int(carry)  # truncates toward zero; remainder carries over
        carry -= whole
        post_scroll(Quartz, sign * whole)


def check_accessibility() -> bool:
    try:
        from ApplicationServices import AXIsProcessTrusted
    except ImportError:
        log("WARNING: could not import ApplicationServices; skipping Accessibility check")
        return True
    return bool(AXIsProcessTrusted())


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Hand-gesture scroller for macOS")
    p.add_argument("--camera", type=int, default=None,
                   help="camera index (default: auto-pick the Mac's built-in camera, "
                        "never an iPhone; see --list-cameras)")
    p.add_argument("--list-cameras", action="store_true",
                   help="print the available cameras and their indexes, then exit")
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL,
                   help=f"path to gesture_recognizer.task (default {DEFAULT_MODEL})")
    p.add_argument("--invert", action="store_true", help="flip scroll direction")
    p.add_argument("--speed-scale", type=float, default=1.4,
                   help="multiply scroll distance (default 1.4; 0.5 = half as far)")
    p.add_argument("--two-hand", action="store_true",
                   help="one hand per direction: right hand scrolls down, left hand scrolls up")
    p.add_argument("--swap-hands", action="store_true",
                   help="with --two-hand: left hand scrolls down, right hand scrolls up "
                        "(also fixes it if your hands are being reported the wrong way round)")
    p.add_argument("--zoom", action="store_true",
                   help="turn on pinch zoom (Cmd+= / Cmd+-); off by default for now")
    p.add_argument("--no-sound", action="store_true",
                   help="do not play the enable/disable sounds")
    p.add_argument("--verbose", action="store_true", help="log hand found/lost")
    p.add_argument("--debug", "--debug-pinch", dest="debug", action="store_true",
                   help="print hand pose / swipe metrics ~3x/s while a hand is visible (for tuning)")
    p.add_argument("--ignore-accessibility-check", action="store_true",
                   help="continue even if Accessibility permission looks missing")
    return p.parse_args()


def main() -> int:
    args = parse_args()

    cameras = list_cameras()
    if args.list_cameras:
        if cameras is None:
            log("ERROR: AVFoundation is not installed; run: pip install -r requirements.txt")
            return 2
        for i, name in cameras:
            log(f"camera {i}: {name}")
        if not cameras:
            log("no cameras found")
        return 0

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

    if args.camera is None:
        if cameras is None:
            log("WARNING: AVFoundation not installed, so cameras can't be told apart; "
                "using index 0 (run: pip install -r requirements.txt)")
            args.camera = 0
        else:
            args.camera = choose_camera(cameras)
            if args.camera is None:
                log("ERROR: no built-in camera found. Cameras seen: "
                    + (", ".join(f"{i}={n}" for i, n in cameras) or "none")
                    + ". Pass --camera N to pick one anyway.")
                return 3
    names = dict(cameras or [])
    log(f"camera {args.camera}: {names.get(args.camera, 'unknown')}")

    cap = cv2.VideoCapture(args.camera, cv2.CAP_AVFOUNDATION)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)
    ok, _ = cap.read() if cap.isOpened() else (False, None)
    if not ok:
        cap.release()
        log(f"ERROR: cannot read from camera {args.camera}. See --list-cameras and --camera N, "
            "check that no other app is using it, and check Camera permission for your "
            "terminal in System Settings > Privacy & Security.")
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
    controller = Controller(state, zoom_enabled=args.zoom, swipe_enabled=not args.two_hand)
    two_hand = TwoHandScroll(state, args.swap_hands) if args.two_hand else None
    selector = HandSelector()
    scroller = threading.Thread(target=scroll_loop,
                                args=(state, stop, args.invert, args.speed_scale),
                                daemon=True, name="scroll")
    scroller.start()

    log(f"started: camera={args.camera} model={args.model.name} invert={args.invert} "
        f"speed_scale={args.speed_scale} zoom={'on' if args.zoom else 'off'} "
        f"two_hand={'on' if args.two_hand else 'off'}")
    if two_hand is not None:
        down, up = (l.side.lower() for l in two_hand.lanes)
        log(f"two-hand mode: {down} hand scrolls down, {up} hand scrolls up "
            "(point with one finger, swipe)")
    log("DISABLED (show BOTH open palms to enable, BOTH fists to disable; Ctrl+C to quit)")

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
            debug_now = args.debug and bool(hands) and now - last_debug >= 0.33
            if debug_now:
                last_debug = now
                for h in hands:
                    fmt = lambda v: "n/a" if v is None else f"{v:.2f}"
                    mark = "*" if h is picked else " "
                    log(f"{mark}hand side={h.side or '?'} label={h.label} d={fmt(h.pinch_d)} ext={fmt(h.index_ext)} "
                        f"others={fmt(h.others_ext)} -> {h.control_label()} "
                        f"(mode {h.mode_label()})")

            tip = (picked.tip_y, picked.scale) if picked and picked.tip_y is not None \
                and picked.scale is not None else None
            events = controller.step(label, now, picked.pinch_d if picked else None,
                                     both_hands_mode(hands), tip)
            if two_hand is not None:
                events += two_hand.step(hands, controller.enabled, now)
            if debug_now and two_hand is not None:
                for lane in two_hand.lanes:
                    log(f" {lane.side.lower()} hand (scrolls {lane.name}): "
                        f"pose={lane.debouncer.confirmed} swipe v={lane.swipe.speed:+.1f} palms/s; "
                        f"velocity={state.velocity:+.0f} px/s")
            if debug_now and controller.debouncer.confirmed == POINT and two_hand is None:
                log(f" swipe v={controller.swipe.speed:+.1f} palms/s "
                    f"(needs {SWIPE_MIN_SPEED} down / {SWIPE_MIN_SPEED_UP} up); velocity={state.velocity:+.0f} px/s; "
                    f"return strokes ignored: {controller.swipe.suppressed}")

            selector.commit(picked, controller.debouncer.confirmed)
            if controller.last_zoom:
                post_zoom(Quartz, controller.last_zoom)
            if not args.no_sound:
                if "ENABLED" in events:
                    play_sound(SOUND_ENABLE)
                elif "DISABLED" in events:
                    play_sound(SOUND_DISABLE)

            for event in events:
                if args.verbose or not event.startswith("gesture confirmed"):
                    log(event)
    finally:
        with state.lock:
            state.velocity = 0.0
        stop.set()
        scroller.join(timeout=1.0)
        cap.release()
        recognizer.close()
        log("stopped")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
