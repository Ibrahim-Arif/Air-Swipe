"""Unit tests for the pure logic in scroller.py (no camera, MediaPipe or Quartz).

Run:  python -m unittest -v
"""

import unittest

import scroller as s
from scroller import (
    BOTH_FISTS, BOTH_PALMS, FIST, NONE, PALM, THUMB_DOWN, THUMB_UP,
    Controller, GestureDebouncer, ScrollRamp, ScrollState,
)


def feed(deb, label, n):
    """Feed `label` n times; return the confirmed gesture after each frame."""
    return [deb.update(label) for _ in range(n)]


class DebouncerTests(unittest.TestCase):
    def test_confirms_after_exactly_confirm_frames(self):
        out = feed(GestureDebouncer(), THUMB_UP, s.CONFIRM_FRAMES)
        self.assertEqual(out[:-1], [NONE] * (s.CONFIRM_FRAMES - 1))
        self.assertEqual(out[-1], THUMB_UP)

    def test_interrupted_run_does_not_confirm(self):
        d = GestureDebouncer()
        feed(d, THUMB_UP, s.CONFIRM_FRAMES - 1)
        d.update(NONE)
        feed(d, THUMB_UP, s.CONFIRM_FRAMES - 1)
        self.assertEqual(d.confirmed, NONE)

    def test_single_frame_flicker_keeps_confirmed(self):
        d = GestureDebouncer()
        feed(d, THUMB_UP, s.CONFIRM_FRAMES)
        self.assertEqual(d.update(NONE), THUMB_UP)
        self.assertEqual(d.update(THUMB_UP), THUMB_UP)
        # the flicker must not leave a half-counted release behind
        self.assertEqual(d.update(NONE), THUMB_UP)

    def test_releases_after_release_frames(self):
        d = GestureDebouncer()
        feed(d, THUMB_UP, s.CONFIRM_FRAMES)
        out = feed(d, NONE, s.RELEASE_FRAMES)
        self.assertEqual(out[:-1], [THUMB_UP] * (s.RELEASE_FRAMES - 1))
        self.assertEqual(out[-1], NONE)

    def test_switch_passes_through_idle_then_confirms(self):
        d = GestureDebouncer()
        feed(d, THUMB_UP, s.CONFIRM_FRAMES)
        out = feed(d, THUMB_DOWN, s.CONFIRM_FRAMES)
        self.assertEqual(out[0], THUMB_UP)      # not replaced immediately
        self.assertEqual(out[s.RELEASE_FRAMES - 1], NONE)  # idle in between
        self.assertEqual(out[-1], THUMB_DOWN)

    def test_none_stays_none(self):
        self.assertEqual(set(feed(GestureDebouncer(), NONE, 20)), {NONE})


class RampTests(unittest.TestCase):
    def setUp(self):
        self.r = ScrollRamp(400.0, 3000.0, 2.0)

    def test_endpoints_and_midpoint(self):
        self.assertAlmostEqual(self.r.speed(0), 400.0)
        self.assertAlmostEqual(self.r.speed(1.0), 1700.0)
        self.assertAlmostEqual(self.r.speed(2.0), 3000.0)

    def test_clamped(self):
        self.assertAlmostEqual(self.r.speed(-5), 400.0)
        self.assertAlmostEqual(self.r.speed(60), 3000.0)

    def test_monotonic(self):
        speeds = [self.r.speed(t / 10) for t in range(0, 31)]
        self.assertEqual(speeds, sorted(speeds))

    def test_zero_length_ramp_does_not_divide_by_zero(self):
        self.assertAlmostEqual(ScrollRamp(1, 9, 0).speed(5), 1.0)  # falls back to min


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.state = ScrollState()
        self.c = Controller(self.state)
        self.t = 100.0

    def feed(self, label, n, both=NONE):
        events = []
        for _ in range(n):
            self.t += 1 / 30
            events += self.c.step(label, self.t, None, both)
        return events

    def enable(self):
        self.feed(NONE, s.MODE_CONFIRM_FRAMES, both=BOTH_PALMS)
        self.assertTrue(self.c.enabled)

    def test_starts_disabled_and_ignores_thumbs(self):
        self.assertFalse(self.c.enabled)
        events = self.feed(THUMB_UP, 10)
        self.assertEqual(self.state.direction, 0)
        self.assertEqual(self.state.pending_nudge, 0)
        self.assertNotIn("SCROLL up started", events)

    def test_both_palms_enable(self):
        events = self.feed(NONE, s.MODE_CONFIRM_FRAMES, both=BOTH_PALMS)
        self.assertTrue(self.c.enabled)
        self.assertEqual(events.count("ENABLED"), 1)

    def test_enable_needs_the_full_hold(self):
        self.feed(NONE, s.MODE_CONFIRM_FRAMES - 1, both=BOTH_PALMS)
        self.assertFalse(self.c.enabled)

    def test_held_both_palms_do_not_re_enable_repeatedly(self):
        events = self.feed(NONE, 40, both=BOTH_PALMS)
        self.assertEqual(events.count("ENABLED"), 1)

    def test_both_fists_while_disabled_do_nothing(self):
        events = self.feed(NONE, 20, both=BOTH_FISTS)
        self.assertFalse(self.c.enabled)
        self.assertNotIn("DISABLED", events)

    def test_flickering_both_palms_never_enable(self):
        for _ in range(5):
            self.feed(NONE, s.MODE_CONFIRM_FRAMES - 1, both=BOTH_PALMS)
            self.feed(NONE, 1, both=NONE)
        self.assertFalse(self.c.enabled)

    def test_flickering_both_fists_never_disable(self):
        self.enable()
        for _ in range(5):
            self.feed(NONE, s.MODE_CONFIRM_FRAMES - 1, both=BOTH_FISTS)
            self.feed(NONE, 1, both=NONE)
        self.assertTrue(self.c.enabled)

    def test_toggles_emit_events_for_sounds(self):
        on = self.feed(NONE, s.MODE_CONFIRM_FRAMES, both=BOTH_PALMS)
        off = self.feed(NONE, s.MODE_CONFIRM_FRAMES + 2, both=BOTH_FISTS)
        self.assertIn("ENABLED", on)
        self.assertNotIn("DISABLED", on)
        self.assertIn("DISABLED", off)
        self.assertNotIn("ENABLED", off)

    def test_thumb_up_scrolls_with_nudge(self):
        self.enable()
        events = self.feed(THUMB_UP, s.CONFIRM_FRAMES)
        self.assertEqual(self.state.direction, 1)
        self.assertEqual(self.state.pending_nudge, s.NUDGE_PX)
        self.assertIn("SCROLL up started", events)

    def test_thumb_down_scrolls_negative(self):
        self.enable()
        events = self.feed(THUMB_DOWN, s.CONFIRM_FRAMES)
        self.assertEqual(self.state.direction, -1)
        self.assertEqual(self.state.pending_nudge, -s.NUDGE_PX)
        self.assertIn("SCROLL down started", events)

    def test_held_thumb_starts_only_once(self):
        self.enable()
        events = self.feed(THUMB_UP, 60)
        self.assertEqual(events.count("SCROLL up started"), 1)

    def test_both_fists_disable_and_stop_scroll(self):
        self.enable()
        self.feed(THUMB_UP, s.CONFIRM_FRAMES)
        # a fist is no action gesture, so the active hand's label goes idle
        events = self.feed(NONE, s.MODE_CONFIRM_FRAMES, both=BOTH_FISTS)
        self.assertFalse(self.c.enabled)
        self.assertEqual(self.state.direction, 0)
        self.assertIn("SCROLL stopped", events)
        self.assertIn("DISABLED", events)

    def test_thumbs_ignored_after_disable_until_both_palms(self):
        self.enable()
        self.feed(NONE, s.MODE_CONFIRM_FRAMES, both=BOTH_FISTS)
        self.feed(THUMB_UP, 10)
        self.assertEqual(self.state.direction, 0)
        self.enable()
        self.feed(THUMB_UP, s.CONFIRM_FRAMES)
        self.assertEqual(self.state.direction, 1)

    def test_hand_loss_stops_scroll_but_keeps_enabled(self):
        self.enable()
        self.feed(THUMB_UP, s.CONFIRM_FRAMES)
        events = self.feed(NONE, s.RELEASE_FRAMES)
        self.assertEqual(self.state.direction, 0)
        self.assertIn("SCROLL stopped", events)
        self.assertTrue(self.c.enabled)

    def test_flicker_does_not_restart_ramp(self):
        self.enable()
        self.feed(THUMB_UP, s.CONFIRM_FRAMES)
        started = self.state.started_at
        self.feed(NONE, 1)
        self.feed(THUMB_UP, 5)
        self.assertEqual(self.state.direction, 1)
        self.assertEqual(self.state.started_at, started)

    def test_direction_switch_resets_ramp_and_flips_nudge(self):
        self.enable()
        self.feed(THUMB_UP, s.CONFIRM_FRAMES)
        first_start = self.state.started_at
        self.state.pending_nudge = 0  # as if the scroll thread consumed it
        self.feed(THUMB_DOWN, s.CONFIRM_FRAMES)
        self.assertEqual(self.state.direction, -1)
        self.assertEqual(self.state.pending_nudge, -s.NUDGE_PX)
        self.assertGreater(self.state.started_at, first_start)

    def test_stop_clears_unconsumed_nudge(self):
        self.enable()
        self.feed(THUMB_UP, s.CONFIRM_FRAMES)
        self.assertNotEqual(self.state.pending_nudge, 0)
        self.feed(NONE, s.RELEASE_FRAMES)
        self.assertEqual(self.state.pending_nudge, 0)


class P:
    """Minimal landmark stand-in with .x / .y."""
    def __init__(self, x, y):
        self.x, self.y = x, y


def make_landmarks(thumb_index_gap, index_reach):
    """21 landmarks: wrist at (0.5, 0.9), middle MCP 0.1 above it (palm = 0.1).
    Index tip is `index_reach` palms from the wrist; thumb tip sits
    `thumb_index_gap` palms to the side of the index tip."""
    lms = [P(0.5, 0.9) for _ in range(21)]
    lms[9] = P(0.5, 0.8)
    lms[8] = P(0.5, 0.9 - 0.1 * index_reach)
    lms[4] = P(0.5 + 0.1 * thumb_index_gap, 0.9 - 0.1 * index_reach)
    return lms


def hand(label="NONE", x=0.5, y=0.5, score=0.9, d=None, ext=None):
    return s.Hand(label, score, (x, y), d, ext)


class HandMetricTests(unittest.TestCase):
    def test_metrics_are_normalized_by_palm_length(self):
        h = s.hand_from_landmarks("None", 0.5, make_landmarks(0.5, 1.6))
        self.assertAlmostEqual(h.pinch_d, 0.5, places=5)
        self.assertAlmostEqual(h.index_ext, 1.6, places=5)

    def test_touching_with_extended_index_is_pinch(self):
        h = s.hand_from_landmarks("Closed_Fist", 0.9, make_landmarks(0.1, 1.5))
        self.assertEqual(h.control_label(), s.PINCH)  # pose beats recognizer label

    def test_touching_with_curled_index_is_not_pinch(self):
        h = s.hand_from_landmarks("Closed_Fist", 0.9, make_landmarks(0.1, 0.9))
        self.assertEqual(h.control_label(), NONE)   # a fist is never an action
        self.assertEqual(h.mode_label(), FIST)

    def test_pinch_pose_is_not_a_fist_for_mode_purposes(self):
        h = s.hand_from_landmarks("Closed_Fist", 0.9, make_landmarks(0.1, 1.5))
        self.assertEqual(h.mode_label(), NONE)

    def test_mode_label_only_for_fist_and_palm(self):
        self.assertEqual(hand("Closed_Fist").mode_label(), FIST)
        self.assertEqual(hand("Open_Palm").mode_label(), PALM)
        for lab in ("Thumb_Up", "Victory", "None"):
            self.assertEqual(hand(lab).mode_label(), NONE)

    def test_fist_and_palm_are_not_actions(self):
        self.assertEqual(hand(FIST).control_label(), NONE)
        self.assertEqual(hand(PALM).control_label(), NONE)

    def test_spread_is_not_pinch(self):
        h = s.hand_from_landmarks("None", 0.9, make_landmarks(0.8, 1.5))
        self.assertEqual(h.control_label(), NONE)

    def test_non_control_labels_collapse_to_none(self):
        for lab in ("Victory", "Pointing_Up", "ILoveYou", "None"):
            self.assertEqual(hand(lab).control_label(), NONE)

    def test_degenerate_hand_has_no_metrics(self):
        lms = [P(0.5, 0.5) for _ in range(21)]
        h = s.hand_from_landmarks("None", 0.5, lms)
        self.assertIsNone(h.pinch_d)


class HandSelectorTests(unittest.TestCase):
    def test_resting_hand_is_never_a_candidate(self):
        sel = s.HandSelector()
        self.assertIsNone(sel.pick([hand("None", x=0.2)]))

    def test_gesture_hand_beats_resting_hand_either_order(self):
        sel = s.HandSelector()
        rest, gest = hand("None", x=0.2), hand(THUMB_UP, x=0.8)
        self.assertIs(sel.pick([rest, gest]), gest)
        self.assertIs(sel.pick([gest, rest]), gest)

    def test_fist_and_palm_are_never_candidates(self):
        sel = s.HandSelector()
        self.assertIsNone(sel.pick([hand(FIST, x=0.2), hand(PALM, x=0.8)]))
        thumb = hand(THUMB_UP, x=0.8, score=0.5)
        self.assertIs(sel.pick([hand(FIST, x=0.2, score=0.99), thumb]), thumb)

    def test_owner_ignores_other_hands_fist(self):
        sel = s.HandSelector()
        gest = hand(THUMB_UP, x=0.8)
        sel.pick([gest])
        sel.commit(gest, THUMB_UP)               # debouncer confirmed -> owner
        rest_fist = hand(FIST, x=0.1, score=0.99)
        gest2 = hand(THUMB_UP, x=0.82)
        self.assertIs(sel.pick([rest_fist, gest2]), gest2)

    def test_owner_follows_moving_hand(self):
        sel = s.HandSelector()
        h = hand(THUMB_UP, x=0.8)
        sel.commit(sel.pick([h]), THUMB_UP)
        for x in (0.7, 0.6, 0.5, 0.4):
            h = hand(THUMB_UP, x=x)
            self.assertIs(sel.pick([hand(FIST, x=0.05), h]), h)
            sel.commit(h, THUMB_UP)

    def test_owner_hand_lost_returns_none_then_releases(self):
        sel = s.HandSelector()
        g = hand(THUMB_UP, x=0.8)
        sel.commit(sel.pick([g]), THUMB_UP)
        self.assertIsNone(sel.pick([hand(FIST, x=0.1)]))   # other hand still ignored
        sel.commit(None, NONE)                              # confirmed gesture ended
        other = hand(THUMB_DOWN, x=0.1)
        self.assertIs(sel.pick([other]), other)             # now it may take over


class BothHandsModeTests(unittest.TestCase):
    def test_two_fists(self):
        self.assertEqual(s.both_hands_mode([hand(FIST, x=0.2), hand(FIST, x=0.8)]), BOTH_FISTS)

    def test_two_palms(self):
        self.assertEqual(s.both_hands_mode([hand(PALM, x=0.2), hand(PALM, x=0.8)]), BOTH_PALMS)

    def test_one_hand_never_counts(self):
        self.assertEqual(s.both_hands_mode([hand(FIST)]), NONE)
        self.assertEqual(s.both_hands_mode([hand(PALM)]), NONE)
        self.assertEqual(s.both_hands_mode([]), NONE)

    def test_mixed_hands_do_not_count(self):
        self.assertEqual(s.both_hands_mode([hand(FIST, x=0.2), hand(PALM, x=0.8)]), NONE)

    def test_fist_plus_other_gesture_does_not_count(self):
        self.assertEqual(s.both_hands_mode([hand(FIST, x=0.2), hand(THUMB_UP, x=0.8)]), NONE)
        self.assertEqual(s.both_hands_mode([hand(FIST, x=0.2), hand("None", x=0.8)]), NONE)

    def test_pinch_pose_does_not_count_as_fist(self):
        pinching = hand(FIST, x=0.8, d=0.1, ext=1.5)   # recognizer says fist, pose says pinch
        self.assertEqual(s.both_hands_mode([hand(FIST, x=0.2), pinching]), NONE)


class ZoomTrackerTests(unittest.TestCase):
    def tracker(self):
        return s.ZoomTracker(step=0.2, min_interval=0.1, ema=1.0, max_lag_steps=3)

    def test_first_sample_only_sets_reference(self):
        self.assertEqual(self.tracker().update(0.1, 0.0), 0)

    def test_spread_zooms_in_one_step_per_step_distance(self):
        z = self.tracker()
        z.update(0.1, 0.0)
        self.assertEqual(z.update(0.2, 1.0), 0)     # below one step
        self.assertEqual(z.update(0.35, 2.0), 1)    # crossed +0.2
        self.assertEqual(z.update(0.35, 3.0), 0)    # reference moved up

    def test_closing_zooms_out(self):
        z = self.tracker()
        z.update(0.8, 0.0)
        self.assertEqual(z.update(0.55, 1.0), -1)

    def test_rate_limited(self):
        z = self.tracker()
        z.update(0.0, 0.0)
        self.assertEqual(z.update(0.5, 1.0), 1)
        self.assertEqual(z.update(0.5, 1.05), 0)    # within min_interval
        self.assertEqual(z.update(0.5, 1.2), 1)

    def test_lag_is_bounded_so_zoom_stops_soon_after_motion(self):
        z = self.tracker()
        z.update(0.0, 0.0)
        z.update(2.0, 0.5)                          # huge jump, one step now
        steps = sum(z.update(2.0, 1.0 + i) for i in range(20))
        self.assertLessEqual(steps, 3)

    def test_reset_forgets_reference(self):
        z = self.tracker()
        z.update(0.0, 0.0)
        z.reset()
        self.assertEqual(z.update(5.0, 1.0), 0)     # new reference, no step


class PinchControllerTests(unittest.TestCase):
    def setUp(self):
        self.state = ScrollState()
        self.c = Controller(self.state)
        self.c.zoom = ScrollerZoom()
        self.t = 100.0

    def feed(self, label, n, d=None, dt=1 / 30):
        events = []
        zooms = []
        for _ in range(n):
            self.t += dt
            events += self.c.step(label, self.t, d)
            zooms.append(self.c.last_zoom)
        return events, zooms

    def enable(self):
        for _ in range(s.MODE_CONFIRM_FRAMES):
            self.t += 1 / 30
            self.c.step(NONE, self.t, None, BOTH_PALMS)
        self.assertTrue(self.c.enabled)

    def test_pinch_ignored_while_disabled(self):
        _, zooms = self.feed(s.PINCH, 10, d=0.1)
        _, zooms = self.feed(s.PINCH, 10, d=0.9)
        self.assertEqual(sum(abs(z) for z in zooms), 0)

    def test_pinch_then_spread_zooms_in(self):
        self.enable()
        self.feed(s.PINCH, s.CONFIRM_FRAMES, d=0.05)
        self.assertEqual(self.c.debouncer.confirmed, s.PINCH)
        total = 0
        for d in (0.2, 0.4, 0.6, 0.8):
            _, zooms = self.feed(NONE, 3, d=d)       # spread fingers read as NONE
            total += sum(zooms)
        self.assertGreaterEqual(total, 2)
        self.assertEqual(self.c.debouncer.confirmed, s.PINCH)  # zoom mode held

    def test_closing_after_spread_zooms_out(self):
        self.enable()
        self.feed(s.PINCH, s.CONFIRM_FRAMES, d=0.05)
        for d in (0.3, 0.6, 0.9):
            self.feed(NONE, 3, d=d)
        total = 0
        for d in (0.7, 0.5, 0.3, 0.1):
            _, zooms = self.feed(s.PINCH if d < s.PINCH_TOUCH else NONE, 3, d=d)
            total += sum(zooms)
        self.assertLessEqual(total, -2)

    def test_pinch_mode_stops_scrolling_and_survives_short_flicker(self):
        self.enable()
        self.feed(THUMB_UP, s.CONFIRM_FRAMES)
        self.assertEqual(self.state.direction, 1)
        self.feed(s.PINCH, s.CONFIRM_FRAMES + 2, d=0.05)
        self.assertEqual(self.state.direction, 0)
        self.feed(THUMB_UP, s.ZOOM_EXIT_FRAMES - 1)  # flicker shorter than exit window
        self.assertEqual(self.c.debouncer.confirmed, s.PINCH)
        self.assertEqual(self.state.direction, 0)

    def test_stable_other_gesture_exits_zoom_mode(self):
        self.enable()
        self.feed(s.PINCH, s.CONFIRM_FRAMES, d=0.05)
        self.feed(THUMB_UP, s.ZOOM_EXIT_FRAMES + s.CONFIRM_FRAMES + 2)
        self.assertEqual(self.c.debouncer.confirmed, THUMB_UP)
        self.assertEqual(self.state.direction, 1)

    def test_hand_loss_exits_zoom_mode(self):
        self.enable()
        self.feed(s.PINCH, s.CONFIRM_FRAMES, d=0.05)
        self.feed(NONE, s.ZOOM_EXIT_FRAMES + s.RELEASE_FRAMES)
        self.assertEqual(self.c.debouncer.confirmed, NONE)
        self.assertTrue(self.c.enabled)

    def test_zoom_emits_log_event(self):
        self.enable()
        self.feed(s.PINCH, s.CONFIRM_FRAMES, d=0.05)
        events, _ = self.feed(NONE, 3, d=0.6)
        self.assertIn("ZOOM in", events)


def ScrollerZoom():
    """Deterministic tracker for controller tests (no smoothing)."""
    return s.ZoomTracker(step=0.2, min_interval=0.0, ema=1.0, max_lag_steps=3)


if __name__ == "__main__":
    unittest.main()
