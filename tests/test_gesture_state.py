import unittest

from hand_controlled_pc.geometry import Point2D
from hand_controlled_pc.gesture_state import GestureConfig, GestureFrame, GestureStateMachine


class GestureStateMachineTests(unittest.TestCase):
    def test_index_flick_emits_left_click_after_delay(self) -> None:
        machine = GestureStateMachine(
            GestureConfig(
                motion_threshold=4.0,
                motion_reset_threshold=1.6,
                decision_delay_ms=140,
                drag_join_window_ms=120,
                drag_release_idle_ms=240,
            )
        )

        self.assertFalse(
            machine.update(
                GestureFrame(0, Point2D(0.50, 0.50), Point2D(0.20, 0.20), 0.10)
            ).left_click
        )

        self.assertFalse(
            machine.update(
                GestureFrame(30, Point2D(0.515, 0.50), Point2D(0.20, 0.20), 0.10)
            ).left_click
        )

        result = machine.update(GestureFrame(180, Point2D(0.515, 0.50), Point2D(0.20, 0.20), 0.10))
        self.assertTrue(result.left_click)
        self.assertFalse(result.right_click)
        self.assertFalse(result.drag_start)
        self.assertFalse(result.drag_stop)

    def test_thumb_flick_emits_right_click_after_delay(self) -> None:
        machine = GestureStateMachine()

        machine.update(GestureFrame(0, Point2D(0.50, 0.50), Point2D(0.20, 0.20), 0.10))
        machine.update(GestureFrame(30, Point2D(0.50, 0.50), Point2D(0.20, 0.215), 0.10))

        result = machine.update(GestureFrame(180, Point2D(0.50, 0.50), Point2D(0.20, 0.215), 0.10))
        self.assertTrue(result.right_click)
        self.assertFalse(result.left_click)
        self.assertFalse(result.drag_start)

    def test_simultaneous_index_and_thumb_motion_becomes_drag(self) -> None:
        machine = GestureStateMachine()

        machine.update(GestureFrame(0, Point2D(0.50, 0.50), Point2D(0.20, 0.20), 0.10))
        self.assertFalse(
            machine.update(GestureFrame(30, Point2D(0.515, 0.50), Point2D(0.215, 0.20), 0.10)).left_click
        )

        result = machine.update(GestureFrame(180, Point2D(0.515, 0.50), Point2D(0.220, 0.20), 0.10))
        self.assertTrue(result.drag_start)
        self.assertTrue(result.dragging)
        self.assertFalse(result.left_click)
        self.assertFalse(result.right_click)

        result = machine.update(GestureFrame(450, Point2D(0.515, 0.50), Point2D(0.215, 0.20), 0.10))
        self.assertTrue(result.drag_stop)

    def test_index_then_thumb_within_delay_prefers_drag_over_click(self) -> None:
        machine = GestureStateMachine()

        machine.update(GestureFrame(0, Point2D(0.50, 0.50), Point2D(0.20, 0.20), 0.10))
        machine.update(GestureFrame(30, Point2D(0.515, 0.50), Point2D(0.20, 0.20), 0.10))
        result = machine.update(GestureFrame(70, Point2D(0.515, 0.50), Point2D(0.215, 0.20), 0.10))

        self.assertFalse(result.left_click)
        self.assertFalse(result.right_click)
        self.assertFalse(result.drag_start)

        result = machine.update(GestureFrame(70, Point2D(0.515, 0.50), Point2D(0.220, 0.20), 0.10))

        result = machine.update(GestureFrame(180, Point2D(0.515, 0.50), Point2D(0.215, 0.20), 0.10))
        self.assertTrue(result.drag_start)


if __name__ == "__main__":
    unittest.main()
