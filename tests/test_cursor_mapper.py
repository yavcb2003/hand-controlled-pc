import unittest

from hand_controlled_pc.cursor_mapper import CursorMapper, CursorMapperConfig
from hand_controlled_pc.geometry import Point2D


class CursorMapperTests(unittest.TestCase):
    def test_small_jitter_stays_inside_deadzone(self) -> None:
        mapper = CursorMapper(
            CursorMapperConfig(
                screen_width=1000,
                screen_height=800,
                smoothing=0.25,
                deadzone_px=8.0,
                history_size=5,
                reference_hand_scale=0.10,
                mirror_x=False,
            )
        )

        first = mapper.map_point(Point2D(0.5, 0.5), hand_scale=0.10)
        jitter = mapper.map_point(Point2D(0.502, 0.499), hand_scale=0.10)

        self.assertEqual(first, jitter)

    def test_larger_move_advances_cursor(self) -> None:
        mapper = CursorMapper(
            CursorMapperConfig(
                screen_width=1000,
                screen_height=800,
                smoothing=0.25,
                deadzone_px=8.0,
                history_size=5,
                reference_hand_scale=0.10,
                mirror_x=False,
            )
        )

        first = mapper.map_point(Point2D(0.5, 0.5), hand_scale=0.10)
        moved = mapper.map_point(Point2D(0.8, 0.5), hand_scale=0.10)

        self.assertGreater(moved.x, first.x)
        self.assertEqual(moved.y, first.y)


if __name__ == "__main__":
    unittest.main()