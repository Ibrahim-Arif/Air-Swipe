"""Unit tests for the pure logic in scroller.py (no camera, MediaPipe or Quartz).

Run:  python -m unittest -v
"""

import unittest
from types import SimpleNamespace

import scroller as s
from scroller import (
    BOTH_FISTS, BOTH_PALMS, FIST, NONE, PALM, POINT,
    Controller, GestureDebouncer, ScrollState, SwipeTracker,
)

FPS_DT = 1 / 30
PALM_LEN = 0.1   # palm length used by the swipe tests (normalized image units)


def feed(deb, label, n):
    """Feed `label` n times; return the confirmed gesture after each frame."""
    return [deb.update(label) for _ in range(n)]


class DebouncerTests(unittest.TestCase):
    def test_confirms_after_exactly_confirm_frames(self):
        out = feed(GestureDebouncer(), POINT, s.CONFIRM_FRAMES)
        self.assertEqual(out[:-1], [NONE] * (s.CONFIRM_FRAMES - 1))
        self.assertEqual(out[-1], POINT)

    def test_interrupted_run_does_not_confirm(self):
        d = GestureDebouncer()
        feed(d, POINT, s.CONFIRM_FRAMES - 1)
        d.update(NONE)
        feed(d, POINT, s.CONFIRM_FRAMES - 1)
        self.assertEqual(d.confirmed, NONE)

    def test_single_frame_flicker_keeps_confirmed(self):
        d = GestureDebouncer()
        feed(d, POINT, s.CONFIRM_FRAMES)
        self.assertEqual(d.update(NONE), POINT)
        self.assertEqual(d.update(POINT), POINT)
        # the flicker must not leave a half-counted release behind
        self.assertEqual(d.update(NONE), POINT)

    def test_releases_after_release_frames(self):
        d = GestureDebouncer()
        feed(d, POINT, s.CONFIRM_FRAMES)
        out = feed(d, NONE, s.RELEASE_FRAMES)
        self.assertEqual(out[:-1], [POINT] * (s.RELEASE_FRAMES - 1))
        self.assertEqual(out[-1], NONE)

    def test_switch_passes_through_idle_then_confirms(self):
        d = GestureDebouncer()
        feed(d, POINT, s.CONFIRM_FRAMES)
        out = feed(d, s.PINCH, s.CONFIRM_FRAMES)
        self.assertEqual(out[0], POINT)                    # not replaced immediately
        self.assertEqual(out[s.RELEASE_FRAMES - 1], NONE)  # idle in between
        self.assertEqual(out[-1], s.PINCH)

    def test_none_stays_none(self):
        self.assertEqual(set(feed(GestureDebouncer(), NONE, 20)), {NONE})


class SwipeTrackerTests(unittest.TestCase):
    """ema=1.0 makes the smoothed speed equal the instantaneous speed."""

    def setUp(self):
        self.sw = SwipeTracker(min_speed=3.0, hold_ratio=0.6, ema=1.0, max_gap=0.2)
        self.y = 0.5
        self.t = 10.0

    def move(self, speed):
        """One frame moving the fingertip at `speed` palm lengths/s (+ = down)."""
        self.t += FPS_DT
        self.y += speed * PALM_LEN * FPS_DT
        return self.sw.update(self.y, PALM_LEN, self.t)

    def test_first_sample_never_swipes(self):
        self.assertEqual(self.sw.update(0.5, PALM_LEN, 1.0), 0.0)

    def test_fast_down_is_positive_swipe(self):
        self.move(0)
        self.assertAlmostEqual(self.move(6.0), 6.0, places=5)

    def test_fast_up_is_negative_swipe(self):
        self.move(0)
        self.assertAlmostEqual(self.move(-6.0), -6.0, places=5)

    def test_slow_motion_is_ignored(self):
        self.move(0)
        for sp in (1.0, 1.5, 2.9, -2.9, -1.0):
            self.assertEqual(self.move(sp), 0.0)

    def test_swipe_continues_above_hold_threshold_then_ends(self):
        self.move(0)
        self.assertNotEqual(self.move(6.0), 0.0)
        self.assertNotEqual(self.move(2.0), 0.0)   # below 3.0 but above 0.6 * 3.0 = 1.8
        self.assertEqual(self.move(1.0), 0.0)       # swipe over

    def test_peak_tracks_the_fastest_point(self):
        self.move(0)
        peaks = [self.move(sp) for sp in (4.0, 7.0, 5.0)]
        self.assertAlmostEqual(peaks[0], 4.0, places=5)
        self.assertAlmostEqual(peaks[1], 7.0, places=5)
        self.assertAlmostEqual(peaks[2], 7.0, places=5)   # slowing keeps the peak

    def test_slow_return_after_swipe_is_ignored(self):
        self.move(0)
        self.move(6.0)
        self.assertEqual(self.move(1.0), 0.0)       # swipe ends
        for _ in range(10):
            self.assertEqual(self.move(-1.5), 0.0)  # drifting back: no new swipe

    def test_return_stroke_above_min_speed_is_ignored(self):
        """The bug: hand comes back at 4 palms/s after a swipe and scrolled the other way."""
        self.move(0)
        self.move(-6.0)                      # swipe up (scrolls down)
        self.assertEqual(self.move(1.0), 0.0)
        for _ in range(5):
            self.assertEqual(self.move(4.0), 0.0)
        self.assertEqual(self.sw.suppressed, 1)      # counted once per episode

    def test_even_a_very_fast_return_is_ignored(self):
        self.move(0)
        self.move(-6.0)
        self.move(1.0)
        for sp in (12.0, 20.0, 12.0):
            self.assertEqual(self.move(sp), 0.0)

    def test_hard_stroke_after_a_settle_breaks_through_the_lockout(self):
        self.move(0)
        self.move(-6.0)                                   # swipe up (scrolls down)
        for _ in range(int(s.SWIPE_OVERRIDE_MIN_AGE / FPS_DT) + 2):
            self.move(0.0)                                # hand settles briefly
        self.assertAlmostEqual(self.move(12.0), 12.0, places=5)

    def test_moderate_stroke_after_a_settle_is_still_ignored(self):
        self.move(0)
        self.move(-6.0)
        for _ in range(int(s.SWIPE_OVERRIDE_MIN_AGE / FPS_DT) + 2):
            self.move(0.0)
        self.assertEqual(self.move(6.0), 0.0)             # below the override speed

    def test_hard_stroke_right_after_a_swipe_is_still_ignored(self):
        self.move(0)
        self.move(-6.0)
        self.move(1.0)
        self.assertEqual(self.move(12.0), 0.0)            # the immediate return

    def test_lockout_after_a_fingertip_down_swipe_is_shorter(self):
        self.move(0)
        self.move(6.0)                                    # swipe down (scrolls up)
        for _ in range(int(s.SWIPE_LOCKOUT_AFTER_DOWN / FPS_DT) + 3):
            self.move(0.0)
        self.assertAlmostEqual(self.move(-4.0), -4.0, places=5)   # already free

    def test_lockout_after_a_fingertip_down_swipe_still_guards_at_first(self):
        self.move(0)
        self.move(6.0)
        for _ in range(int(0.4 / FPS_DT)):
            self.move(0.0)
        self.assertEqual(self.move(-4.0), 0.0)

    def test_lockout_after_a_fingertip_up_swipe_is_the_longer_one(self):
        self.move(0)
        self.move(-6.0)
        for _ in range(int(s.SWIPE_LOCKOUT_AFTER_DOWN / FPS_DT) + 3):
            self.move(0.0)                                # past the short lockout only
        self.assertEqual(self.move(4.0), 0.0)

    def test_turnaround_during_swipe_ends_it_and_is_not_a_new_swipe(self):
        self.move(0)
        self.move(-6.0)
        self.assertEqual(self.move(12.0), 0.0)
        self.assertEqual(self.move(12.0), 0.0)

    def test_same_direction_swipe_is_never_restricted(self):
        self.move(0)
        self.move(-6.0)
        self.move(1.0)
        self.assertAlmostEqual(self.move(-3.5), -3.5, places=5)

    def test_opposite_swipe_after_lockout_needs_only_normal_speed(self):
        self.move(0)
        self.move(-6.0)
        self.move(1.0)
        for _ in range(int(s.SWIPE_RETURN_LOCKOUT / FPS_DT) + 3):
            self.move(0.0)                           # hand rests
        self.assertAlmostEqual(self.move(4.0), 4.0, places=5)

    def test_fingertip_up_can_have_a_lower_minimum(self):
        sw = SwipeTracker(min_speed=3.0, min_speed_up=2.0, hold_ratio=0.6, ema=1.0, max_gap=0.2)
        y, t = 0.5, 10.0

        def mv(speed):
            nonlocal y, t
            t += FPS_DT
            y += speed * PALM_LEN * FPS_DT
            return sw.update(y, PALM_LEN, t)

        mv(0)
        self.assertEqual(mv(2.5), 0.0)                       # fingertip down needs 3.0
        self.assertAlmostEqual(mv(-2.5), -2.5, places=5)     # fingertip up needs only 2.0

    def test_slow_movement_is_reported_as_a_near_miss(self):
        self.move(0)
        for sp in (1.0, 2.0, 2.5, 2.0, 0.5, 0.0):
            self.move(sp)
        self.assertIsNotNone(self.sw.near_miss)
        self.assertAlmostEqual(self.sw.near_miss, 2.5, places=5)

    def test_tiny_movement_is_not_reported(self):
        self.move(0)
        for sp in (0.5, 1.0, 1.2, 0.8, 0.0, 0.0):
            self.move(sp)
        self.assertIsNone(self.sw.near_miss)

    def test_real_swipe_is_not_a_near_miss(self):
        self.move(0)
        for sp in (2.0, 6.0, 2.0, 0.5, 0.0, 0.0):
            self.move(sp)
        self.assertIsNone(self.sw.near_miss)

    def test_gap_in_samples_restarts_tracking(self):
        self.move(0)
        self.move(6.0)
        self.t += 1.0                                # hand vanished for a second
        self.assertEqual(self.sw.update(self.y + 0.3, PALM_LEN, self.t), 0.0)
        self.assertEqual(self.sw.speed, 0.0)

    def test_reset_keeps_the_return_stroke_lockout(self):
        self.move(0)
        self.move(-6.0)                      # swipe up: guards against a downward return
        self.sw.reset()                      # pose dropped for a moment
        self.assertEqual(self.move(0), 0.0)
        self.assertEqual(self.move(6.0), 0.0)
        self.assertEqual(self.sw.suppressed, 1)

    def test_reset_forgets_everything(self):
        self.move(0)
        self.move(6.0)
        self.sw.reset()
        self.assertEqual(self.move(0), 0.0)
        self.assertEqual(self.sw.speed, 0.0)


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.state = ScrollState()
        self.c = Controller(self.state)
        self.t = 100.0
        self.y = 0.5

    def feed(self, label, n, both=NONE):
        events = []
        for _ in range(n):
            self.t += FPS_DT
            events += self.c.step(label, self.t, None, both)
        return events

    def point(self, n, speed=0.0):
        """Pointing hand whose fingertip moves at `speed` palm lengths/s (+ = down)."""
        events = []
        for _ in range(n):
            self.t += FPS_DT
            self.y += speed * PALM_LEN * FPS_DT
            events += self.c.step(POINT, self.t, None, NONE, (self.y, PALM_LEN))
        return events

    def enable(self):
        self.feed(NONE, s.MODE_CONFIRM_FRAMES, both=BOTH_PALMS)
        self.assertTrue(self.c.enabled)

    def start_pointing(self):
        self.enable()
        self.point(s.CONFIRM_FRAMES)             # confirm the pose, fingertip still
        self.assertEqual(self.c.debouncer.confirmed, POINT)

    # --- enable / disable (both hands) ---------------------------------
    def test_starts_disabled(self):
        self.assertFalse(self.c.enabled)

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

    # --- swipe scrolling -----------------------------------------------
    def test_fingertip_moving_down_scrolls_up(self):
        self.start_pointing()
        events = self.point(5, speed=8.0)
        self.assertGreater(self.state.velocity, 0)            # positive = scroll up
        self.assertLessEqual(self.state.velocity, s.FLICK_MAX_VELOCITY)
        self.assertIn("SCROLL up (swipe)", events)

    def test_fingertip_moving_up_scrolls_down(self):
        self.start_pointing()
        events = self.point(5, speed=-8.0)
        self.assertLess(self.state.velocity, 0)
        self.assertIn("SCROLL down (swipe)", events)

    def test_faster_swipe_gives_faster_scroll(self):
        self.start_pointing()
        self.point(6, speed=5.0)
        slow = self.state.velocity
        self.setUp()
        self.start_pointing()
        self.point(6, speed=10.0)
        self.assertGreater(self.state.velocity, slow)

    def test_velocity_is_capped(self):
        self.start_pointing()
        self.point(10, speed=60.0)
        self.assertAlmostEqual(self.state.velocity, s.FLICK_MAX_VELOCITY)

    def test_slow_motion_does_not_scroll(self):
        self.start_pointing()
        events = self.point(15, speed=1.5)
        self.assertEqual(self.state.velocity, 0)
        self.assertFalse([e for e in events if e.startswith("SCROLL")])

    def test_swipe_event_logged_once_per_swipe(self):
        self.start_pointing()
        events = self.point(10, speed=8.0)
        self.assertEqual(len([e for e in events if e.startswith("SCROLL")]), 1)

    def test_slow_return_stroke_does_not_undo_the_scroll(self):
        self.start_pointing()
        self.point(5, speed=8.0)
        after_swipe = self.state.velocity
        self.point(10, speed=-1.5)                            # hand drifts back, slowly
        self.assertAlmostEqual(self.state.velocity, after_swipe)

    def test_second_swipe_continues_scrolling(self):
        self.start_pointing()
        self.point(5, speed=8.0)
        self.point(10, speed=-1.5)                            # slow return
        self.state.velocity = 0.0                             # as if momentum finished
        self.point(5, speed=8.0)                              # swipe again
        self.assertGreater(self.state.velocity, 0)

    def test_reversal_within_lockout_is_ignored(self):
        self.start_pointing()
        self.point(5, speed=8.0)
        after_swipe = self.state.velocity
        self.point(6, speed=-8.0)                             # hand comes straight back, fast
        self.assertAlmostEqual(self.state.velocity, after_swipe)
        self.assertGreater(self.state.velocity, 0)

    def test_reversal_works_after_the_lockout(self):
        self.start_pointing()
        self.point(5, speed=8.0)
        self.point(int(s.SWIPE_RETURN_LOCKOUT / FPS_DT) + 15, speed=0.0)   # hand rests past the lockout
        self.state.velocity = 0.0
        self.point(5, speed=-8.0)
        self.assertLess(self.state.velocity, 0)

    def test_normal_log_shows_swipe_speed_and_direction(self):
        self.start_pointing()
        events = self.point(5, speed=8.0)
        for _ in range(10):
            events += self.point(1, speed=0.0)
        peak = [e for e in events if e.strip().startswith("swipe peak")]
        self.assertEqual(len(peak), 1)
        self.assertIn("moving down", peak[0])

    def test_ignored_return_stroke_is_logged(self):
        self.start_pointing()
        self.point(5, speed=-8.0)                             # swipe up
        events = self.point(8, speed=5.0)                     # hand comes straight back
        self.assertTrue([e for e in events if e.startswith("ignored return stroke")])
        self.assertLess(self.state.velocity, 0)               # still scrolling the first way

    def test_finger_up_scrolls_down_at_the_lower_minimum(self):
        self.start_pointing()
        self.point(8, speed=-2.6)                             # slower than 3.0, above 2.0
        self.assertLess(self.state.velocity, 0)

    def test_finger_down_still_needs_the_higher_minimum(self):
        self.start_pointing()
        self.point(8, speed=2.6)
        self.assertEqual(self.state.velocity, 0)

    def test_pose_dropout_does_not_cancel_the_lockout(self):
        """Regression: the pointing pose flickers during the fast return stroke."""
        self.start_pointing()
        self.point(5, speed=-8.0)                             # swipe up (scrolls down)
        scrolling = self.state.velocity
        self.feed(NONE, 3)                                    # pose lost -> tracker reset
        self.point(s.CONFIRM_FRAMES)                          # pose back, fingertip still
        events = self.point(6, speed=8.0)                     # hand comes straight back down
        self.assertTrue([e for e in events if e.startswith("ignored return stroke")])
        self.assertEqual(self.state.velocity, scrolling)      # still the first swipe's scroll

    def test_weaker_follow_up_swipe_does_not_slow_the_coasting(self):
        """One stroke can split in two; the weak second half must not cut the scroll."""
        self.start_pointing()
        self.point(5, speed=-9.0)                             # strong swipe (scrolls down)
        strong = self.state.velocity
        self.point(4, speed=0.0)                              # swipe ends...
        self.point(2, speed=-3.0)                             # ...and a weak one starts at once
        self.assertAlmostEqual(self.state.velocity, strong, places=3)

    def test_stronger_follow_up_swipe_speeds_it_up(self):
        self.start_pointing()
        self.point(5, speed=-3.5)
        weak = self.state.velocity
        self.point(4, speed=0.0)
        self.point(5, speed=-9.0)
        self.assertLess(self.state.velocity, weak)

    def test_finished_swipe_reports_its_peak(self):
        self.start_pointing()
        self.point(5, speed=8.0)
        done = None
        for _ in range(10):
            self.point(1, speed=0.0)
            if self.c.finished_swipe is not None:
                done = self.c.finished_swipe
                break
        self.assertIsNotNone(done)
        self.assertGreater(done, 5.0)

    def test_dropping_the_hand_keeps_coasting(self):
        self.start_pointing()
        self.point(5, speed=8.0)
        coasting = self.state.velocity
        self.feed(NONE, 5)
        self.assertEqual(self.state.velocity, coasting)       # decay is the scroll thread's job

    def test_swipe_ignored_while_disabled(self):
        self.point(s.CONFIRM_FRAMES)
        self.point(8, speed=8.0)
        self.assertEqual(self.state.velocity, 0)

    def test_disabling_stops_coasting_at_once(self):
        self.start_pointing()
        self.point(5, speed=8.0)
        self.assertNotEqual(self.state.velocity, 0)
        self.feed(NONE, s.MODE_CONFIRM_FRAMES, both=BOTH_FISTS)
        self.assertFalse(self.c.enabled)
        self.assertEqual(self.state.velocity, 0)

    def test_swipe_needs_the_pose_to_be_confirmed(self):
        self.enable()
        self.point(s.CONFIRM_FRAMES - 1, speed=8.0)           # not confirmed yet
        self.assertEqual(self.state.velocity, 0)

    def test_no_fingertip_no_swipe(self):
        self.start_pointing()
        for _ in range(6):
            self.t += FPS_DT
            self.c.step(POINT, self.t, None, NONE, None)
        self.assertEqual(self.state.velocity, 0)


class OneWayTrackerTests(unittest.TestCase):
    def setUp(self):
        self.sw = SwipeTracker(min_speed=3.0, hold_ratio=0.6, ema=1.0, max_gap=0.2, direction=-1)
        self.y, self.t = 0.5, 10.0

    def move(self, speed):
        self.t += FPS_DT
        self.y += speed * PALM_LEN * FPS_DT
        return self.sw.update(self.y, PALM_LEN, self.t)

    def test_swipes_its_own_way(self):
        self.move(0)
        self.assertAlmostEqual(self.move(-5.0), -5.0, places=5)

    def test_ignores_the_other_way_however_fast(self):
        self.move(0)
        for sp in (5.0, 12.0, 20.0):
            self.assertEqual(self.move(sp), 0.0)
        self.assertEqual(self.sw.suppressed, 0)
        self.assertIsNone(self.sw.near_miss)

    def test_no_lockout_after_a_swipe(self):
        self.move(0)
        self.move(-6.0)
        for _ in range(4):
            self.assertEqual(self.move(8.0), 0.0)         # return stroke
        self.assertAlmostEqual(self.move(-4.0), -4.0, places=5)   # next swipe at once


class TwoHandScrollTests(unittest.TestCase):
    def setUp(self):
        self.state = ScrollState()
        self.th = s.TwoHandScroll(self.state)
        self.t = 10.0
        self.y = {"Right": 0.5, "Left": 0.5}

    def run_frames(self, n, right=None, left=None, enabled=True):
        """n frames; right/left = fingertip speed in palms/s (+ = down), None = hand absent."""
        events = []
        for _ in range(n):
            self.t += FPS_DT
            hands = []
            for side, sp in (("Right", right), ("Left", left)):
                if sp is None:
                    continue
                self.y[side] += sp * PALM_LEN * FPS_DT
                x = 0.7 if side == "Right" else 0.3
                hands.append(s.Hand("None", 0.9, (x, 0.5), 0.8, 1.9, 0.9,
                                    tip_y=self.y[side], scale=PALM_LEN, side=side))
            events += self.th.step(hands, enabled, self.t)
        return events

    def confirm(self, **hands):
        self.run_frames(s.CONFIRM_FRAMES, **{k: 0.0 for k in hands})

    def test_right_hand_fingertip_up_scrolls_down(self):
        self.confirm(right=0)
        events = self.run_frames(5, right=-8.0)
        self.assertLess(self.state.velocity, 0)
        self.assertIn("SCROLL down (swipe, right hand)", events)

    def test_left_hand_fingertip_down_scrolls_up(self):
        self.confirm(left=0)
        events = self.run_frames(5, left=8.0)
        self.assertGreater(self.state.velocity, 0)
        self.assertIn("SCROLL up (swipe, left hand)", events)

    def test_right_hand_never_scrolls_up(self):
        self.confirm(right=0)
        self.run_frames(8, right=8.0)                      # fingertip down, fast
        self.assertEqual(self.state.velocity, 0)

    def test_left_hand_never_scrolls_down(self):
        self.confirm(left=0)
        self.run_frames(8, left=-8.0)
        self.assertEqual(self.state.velocity, 0)

    def test_repeated_swipes_work_with_no_lockout(self):
        self.confirm(right=0)
        events = []
        for _ in range(3):
            events += self.run_frames(5, right=-8.0)       # swipe
            self.assertLessEqual(self.state.velocity, 0)
            events += self.run_frames(6, right=8.0)        # fast return
            self.assertLessEqual(self.state.velocity, 0)
        self.assertEqual(events.count("SCROLL down (swipe, right hand)"), 3)

    def test_other_hand_replaces_the_coasting(self):
        self.confirm(right=0, left=0)
        self.run_frames(5, right=-8.0, left=0.0)
        self.assertLess(self.state.velocity, 0)
        self.run_frames(5, right=0.0, left=8.0)
        self.assertGreater(self.state.velocity, 0)

    def test_needs_the_pointing_pose(self):
        # the pose is only confirmed on the 4th frame, which also gives the
        # tracker its first sample, so motion during those frames scrolls nothing
        self.run_frames(s.CONFIRM_FRAMES, right=-8.0)
        self.assertEqual(self.state.velocity, 0)

    def test_does_nothing_while_disabled(self):
        self.confirm(right=0)
        events = self.run_frames(6, right=-8.0, enabled=False)
        self.assertEqual(self.state.velocity, 0)
        self.assertEqual(events, [])

    def test_swap_hands(self):
        self.th = s.TwoHandScroll(self.state, swap_hands=True)
        self.confirm(left=0)
        self.run_frames(5, left=-8.0)
        self.assertLess(self.state.velocity, 0)            # left hand now scrolls down

    def test_hand_with_unknown_side_is_ignored(self):
        self.confirm(right=0)
        self.run_frames(4, right=-8.0)
        v = self.state.velocity
        self.state.velocity = 0.0
        hand = s.Hand("None", 0.9, (0.5, 0.5), 0.8, 1.9, 0.9, tip_y=0.5, scale=PALM_LEN, side="")
        for _ in range(8):
            self.t += FPS_DT
            hand.tip_y -= 8.0 * PALM_LEN * FPS_DT
            self.th.step([hand], True, self.t)
        self.assertEqual(self.state.velocity, 0)
        self.assertLess(v, 0)

    def test_controller_does_not_scroll_itself_in_two_hand_mode(self):
        c = Controller(self.state, swipe_enabled=False)
        for _ in range(s.MODE_CONFIRM_FRAMES):
            self.t += FPS_DT
            c.step(NONE, self.t, None, BOTH_PALMS)
        self.assertTrue(c.enabled)
        y = 0.5
        for _ in range(12):
            self.t += FPS_DT
            y += -8.0 * PALM_LEN * FPS_DT
            c.step(POINT, self.t, None, NONE, (y, PALM_LEN))
        self.assertEqual(self.state.velocity, 0)


class HandsFromResultTests(unittest.TestCase):
    def result(self, handedness):
        return SimpleNamespace(
            hand_landmarks=[make_landmarks(0.5, 1.6, 1.1)],
            gestures=[[SimpleNamespace(category_name="None", score=0.9)]],
            handedness=handedness)

    def test_reads_the_side(self):
        hands = s.hands_from_result(self.result([[SimpleNamespace(category_name="Right")]]))
        self.assertEqual(hands[0].side, "Right")

    def test_missing_handedness_gives_empty_side(self):
        self.assertEqual(s.hands_from_result(self.result(None))[0].side, "")
        self.assertEqual(s.hands_from_result(self.result([]))[0].side, "")


class ChooseCameraTests(unittest.TestCase):
    def test_prefers_builtin_over_iphone_even_when_iphone_is_first(self):
        cams = [(0, "Ibrahim's iPhone Camera"), (1, "FaceTime HD Camera")]
        self.assertEqual(s.choose_camera(cams), 1)

    def test_skips_desk_view_and_continuity(self):
        cams = [(0, "Desk View Camera"), (1, "Continuity Camera"), (2, "FaceTime HD Camera")]
        self.assertEqual(s.choose_camera(cams), 2)

    def test_builtin_name_beats_other_local_cameras(self):
        cams = [(0, "Logitech C920"), (1, "FaceTime HD Camera")]
        self.assertEqual(s.choose_camera(cams), 1)

    def test_falls_back_to_first_non_iphone_camera(self):
        cams = [(0, "iPad Camera"), (1, "Logitech C920")]
        self.assertEqual(s.choose_camera(cams), 1)

    def test_only_iphone_means_no_choice(self):
        self.assertIsNone(s.choose_camera([(0, "Ibrahim's iPhone Camera")]))

    def test_no_cameras(self):
        self.assertIsNone(s.choose_camera([]))


class P:
    """Minimal landmark stand-in with .x / .y."""
    def __init__(self, x, y):
        self.x, self.y = x, y


def make_landmarks(thumb_index_gap, index_reach, others_reach=0.9):
    """21 landmarks: wrist at (0.5, 0.9), middle MCP 0.1 above it (palm = 0.1).
    Index tip is `index_reach` palms from the wrist; thumb tip sits
    `thumb_index_gap` palms to the side of the index tip; middle/ring/pinky
    tips are `others_reach` palms from the wrist."""
    lms = [P(0.5, 0.9) for _ in range(21)]
    lms[9] = P(0.5, 0.8)
    lms[8] = P(0.5, 0.9 - 0.1 * index_reach)
    lms[4] = P(0.5 + 0.1 * thumb_index_gap, 0.9 - 0.1 * index_reach)
    for i in (12, 16, 20):
        lms[i] = P(0.5, 0.9 - 0.1 * others_reach)
    return lms


def hand(label="NONE", x=0.5, y=0.5, score=0.9, d=None, ext=None, others=None):
    return s.Hand(label, score, (x, y), d, ext, others)


def pointer(x=0.5, score=0.9):
    """A hand in the pointing pose (index out, others curled, thumb away)."""
    return hand("None", x=x, score=score, d=0.8, ext=1.9, others=0.9)


class HandMetricTests(unittest.TestCase):
    def test_metrics_are_normalized_by_palm_length(self):
        h = s.hand_from_landmarks("None", 0.5, make_landmarks(0.5, 1.6, 1.1))
        self.assertAlmostEqual(h.pinch_d, 0.5, places=5)
        self.assertAlmostEqual(h.index_ext, 1.6, places=5)
        self.assertAlmostEqual(h.others_ext, 1.1, places=5)
        self.assertAlmostEqual(h.scale, 0.1, places=5)
        self.assertAlmostEqual(h.tip_y, 0.9 - 0.16, places=5)

    def test_index_out_others_curled_is_point(self):
        h = s.hand_from_landmarks("None", 0.9, make_landmarks(0.8, 1.9, 0.9))
        self.assertEqual(h.control_label(), POINT)

    def test_point_does_not_depend_on_recognizer_label(self):
        for lab in ("None", "Pointing_Up", "Closed_Fist", "Thumb_Up"):
            h = s.hand_from_landmarks(lab, 0.9, make_landmarks(0.8, 1.9, 0.9))
            self.assertEqual(h.control_label(), POINT, lab)

    def test_open_hand_is_not_point(self):
        h = s.hand_from_landmarks("Open_Palm", 0.9, make_landmarks(0.8, 1.9, 1.9))
        self.assertEqual(h.control_label(), NONE)

    def test_half_curled_other_finger_is_not_point(self):
        h = s.hand_from_landmarks("None", 0.9, make_landmarks(0.8, 1.9, 1.5))
        self.assertEqual(h.control_label(), NONE)

    def test_curled_index_is_not_point(self):
        h = s.hand_from_landmarks("None", 0.9, make_landmarks(0.8, 1.2, 0.9))
        self.assertEqual(h.control_label(), NONE)

    def test_touching_with_extended_index_is_pinch_not_point(self):
        h = s.hand_from_landmarks("Closed_Fist", 0.9, make_landmarks(0.1, 1.6, 0.9))
        self.assertEqual(h.control_label(), s.PINCH)

    def test_touching_with_curled_index_is_neither(self):
        h = s.hand_from_landmarks("Closed_Fist", 0.9, make_landmarks(0.1, 0.9))
        self.assertEqual(h.control_label(), NONE)
        self.assertEqual(h.mode_label(), FIST)

    def test_spread_without_point_pose_is_none(self):
        h = s.hand_from_landmarks("None", 0.9, make_landmarks(0.8, 1.5, 1.5))
        self.assertEqual(h.control_label(), NONE)

    def test_action_pose_is_never_a_fist_or_palm_for_mode_purposes(self):
        pinch = s.hand_from_landmarks("Closed_Fist", 0.9, make_landmarks(0.1, 1.6))
        point = s.hand_from_landmarks("Closed_Fist", 0.9, make_landmarks(0.8, 1.9))
        self.assertEqual(pinch.mode_label(), NONE)
        self.assertEqual(point.mode_label(), NONE)

    def test_mode_label_only_for_fist_and_palm(self):
        self.assertEqual(hand("Closed_Fist").mode_label(), FIST)
        self.assertEqual(hand("Open_Palm").mode_label(), PALM)
        for lab in ("Thumb_Up", "Victory", "None"):
            self.assertEqual(hand(lab).mode_label(), NONE)

    def test_recognizer_labels_alone_are_never_actions(self):
        for lab in ("Thumb_Up", "Thumb_Down", "Pointing_Up", "Closed_Fist", "Open_Palm"):
            self.assertEqual(hand(lab).control_label(), NONE)

    def test_degenerate_hand_has_no_metrics(self):
        lms = [P(0.5, 0.5) for _ in range(21)]
        h = s.hand_from_landmarks("None", 0.5, lms)
        self.assertIsNone(h.pinch_d)
        self.assertEqual(h.control_label(), NONE)


class HandSelectorTests(unittest.TestCase):
    def test_resting_hand_is_never_a_candidate(self):
        sel = s.HandSelector()
        self.assertIsNone(sel.pick([hand("None", x=0.2)]))

    def test_gesture_hand_beats_resting_hand_either_order(self):
        sel = s.HandSelector()
        rest, gest = hand("None", x=0.2), pointer(x=0.8)
        self.assertIs(sel.pick([rest, gest]), gest)
        self.assertIs(sel.pick([gest, rest]), gest)

    def test_fist_and_palm_are_never_candidates(self):
        sel = s.HandSelector()
        self.assertIsNone(sel.pick([hand("Closed_Fist", x=0.2), hand("Open_Palm", x=0.8)]))
        p = pointer(x=0.8, score=0.5)
        self.assertIs(sel.pick([hand("Closed_Fist", x=0.2, score=0.99), p]), p)

    def test_owner_ignores_other_hand(self):
        sel = s.HandSelector()
        gest = pointer(x=0.8)
        sel.pick([gest])
        sel.commit(gest, POINT)                  # debouncer confirmed -> owner
        other = pointer(x=0.1, score=0.99)       # even a perfect pointer on the other side
        gest2 = pointer(x=0.82)
        self.assertIs(sel.pick([other, gest2]), gest2)

    def test_owner_follows_moving_hand(self):
        sel = s.HandSelector()
        h = pointer(x=0.8)
        sel.commit(sel.pick([h]), POINT)
        for x in (0.7, 0.6, 0.5, 0.4):
            h = pointer(x=x)
            self.assertIs(sel.pick([hand("Closed_Fist", x=0.05), h]), h)
            sel.commit(h, POINT)

    def test_owner_hand_lost_returns_none_then_releases(self):
        sel = s.HandSelector()
        g = pointer(x=0.8)
        sel.commit(sel.pick([g]), POINT)
        self.assertIsNone(sel.pick([pointer(x=0.1)]))      # other hand still ignored
        sel.commit(None, NONE)                              # confirmed gesture ended
        other = pointer(x=0.1)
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
        self.assertEqual(s.both_hands_mode([hand(FIST, x=0.2), pointer(x=0.8)]), NONE)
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


def ScrollerZoom():
    """Deterministic tracker for controller tests (no smoothing)."""
    return s.ZoomTracker(step=0.2, min_interval=0.0, ema=1.0, max_lag_steps=3)


class PinchControllerTests(unittest.TestCase):
    def setUp(self):
        self.state = ScrollState()
        self.c = Controller(self.state)
        self.c.zoom = ScrollerZoom()
        self.t = 100.0

    def feed(self, label, n, d=None, dt=FPS_DT):
        events = []
        zooms = []
        for _ in range(n):
            self.t += dt
            events += self.c.step(label, self.t, d)
            zooms.append(self.c.last_zoom)
        return events, zooms

    def enable(self):
        for _ in range(s.MODE_CONFIRM_FRAMES):
            self.t += FPS_DT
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

    def test_pinch_mode_does_not_swipe_and_survives_short_flicker(self):
        self.enable()
        for _ in range(s.CONFIRM_FRAMES):
            self.t += FPS_DT
            self.c.step(POINT, self.t, None, NONE, (0.5, PALM_LEN))
        self.assertEqual(self.c.debouncer.confirmed, POINT)
        self.feed(s.PINCH, s.CONFIRM_FRAMES + 2, d=0.05)
        self.assertEqual(self.c.debouncer.confirmed, s.PINCH)
        self.assertEqual(self.c.swipe.speed, 0.0)
        self.feed(POINT, s.ZOOM_EXIT_FRAMES - 1)     # flicker shorter than exit window
        self.assertEqual(self.c.debouncer.confirmed, s.PINCH)
        self.assertEqual(self.state.velocity, 0)

    def test_stable_other_gesture_exits_zoom_mode(self):
        self.enable()
        self.feed(s.PINCH, s.CONFIRM_FRAMES, d=0.05)
        self.feed(POINT, s.ZOOM_EXIT_FRAMES + s.CONFIRM_FRAMES + 2)
        self.assertEqual(self.c.debouncer.confirmed, POINT)

    def test_hand_loss_exits_zoom_mode(self):
        self.enable()
        self.feed(s.PINCH, s.CONFIRM_FRAMES, d=0.05)
        self.feed(NONE, s.ZOOM_EXIT_FRAMES + s.RELEASE_FRAMES)
        self.assertEqual(self.c.debouncer.confirmed, NONE)
        self.assertTrue(self.c.enabled)

    def test_zoom_off_does_nothing_but_still_claims_the_pinch(self):
        c = Controller(ScrollState(), zoom_enabled=False)
        c.zoom = ScrollerZoom()
        t = 100.0
        for _ in range(s.MODE_CONFIRM_FRAMES):
            t += FPS_DT
            c.step(NONE, t, None, BOTH_PALMS)
        self.assertTrue(c.enabled)
        events = []
        for label, d in [(s.PINCH, 0.05)] * s.CONFIRM_FRAMES + [(NONE, 0.6)] * 6:
            t += FPS_DT
            events += c.step(label, t, d)
            self.assertEqual(c.last_zoom, 0)
        self.assertEqual(c.debouncer.confirmed, s.PINCH)      # pose still recognized
        self.assertFalse([e for e in events if e.startswith("ZOOM")])

    def test_zoom_emits_log_event(self):
        self.enable()
        self.feed(s.PINCH, s.CONFIRM_FRAMES, d=0.05)
        events, _ = self.feed(NONE, 3, d=0.6)
        self.assertIn("ZOOM in", events)


if __name__ == "__main__":
    unittest.main()
