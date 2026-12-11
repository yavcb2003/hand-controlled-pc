from __future__ import annotations

import argparse
import time

from .camera import CameraStream
from .cursor_mapper import CursorMapper, CursorMapperConfig
from .gesture_state import GestureConfig, GestureFrame, GestureStateMachine
from .hand_tracking import MediaPipeHandTracker
from .mouse_controller import create_mouse_controller


WINDOW_NAME = "Hand Controlled PC"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Use your hand as a mouse")
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--smoothing", type=float, default=0.35)
    parser.add_argument("--mirror-x", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--mirror-video", action=argparse.BooleanOptionalAction, default=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        import cv2
    except ImportError as exc:
        raise SystemExit("Install the vision extra first: pip install -e .[vision]") from exc

    camera = CameraStream(args.camera_index).open()
    tracker = None
    mouse = create_mouse_controller()
    screen_width, screen_height = mouse.screen_size()
    cursor = CursorMapper(
        CursorMapperConfig(
            screen_width=screen_width,
            screen_height=screen_height,
            smoothing=args.smoothing,
            mirror_x=args.mirror_x,
        )
    )
    gestures = GestureStateMachine(GestureConfig())
    mouse_enabled = True
    last_timestamp_ms = 0

    try:
        tracker = MediaPipeHandTracker(max_num_hands=2)
        while True:
            ok, frame = camera.read()
            if not ok:
                continue

            timestamp_ms = int(time.monotonic() * 1000)
            if timestamp_ms <= last_timestamp_ms:
                timestamp_ms = last_timestamp_ms + 1
            last_timestamp_ms = timestamp_ms

            tracking = tracker.track(frame, timestamp_ms)
            right_hand = tracking.hand("Right")
            left_hand = tracking.hand("Left")

            if args.mirror_video:
                display = cv2.flip(frame, 1)
            else:
                display = frame.copy()
            gesture = gestures.update(
                GestureFrame(
                    timestamp_ms=timestamp_ms,
                    index_tip=left_hand.index_tip if left_hand is not None else None,
                    thumb_tip=left_hand.thumb_tip if left_hand is not None else None,
                    hand_scale=left_hand.hand_scale if left_hand is not None else 1.0,
                    hand_present=left_hand is not None,
                )
            )

            if right_hand is not None and mouse_enabled:
                cursor_point = cursor.map_point(right_hand.index_tip, hand_scale=right_hand.hand_scale)
                mouse.move_to(cursor_point.x, cursor_point.y)

            if gesture.left_click:
                mouse.left_click()
            if gesture.right_click:
                mouse.right_click()
            if gesture.drag_start:
                mouse.left_down()
            if gesture.drag_stop:
                mouse.left_up()

            if tracking.has_hands:
                tracker.draw_landmarks(display, tracking, mirror_x=args.mirror_video)

            status = "idle"
            if gesture.dragging:
                status = "dragging"
            elif left_hand is not None and right_hand is not None:
                status = "R mouse / L actions"
            elif right_hand is not None:
                status = "mouse hand"
            elif left_hand is not None:
                status = "action hand"

            cv2.putText(
                display,
                f"Status: {status}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                display,
                "q or Esc to quit | m to toggle mouse",
                (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

            cv2.imshow(WINDOW_NAME, display)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):
                break
            if key == ord("m"):
                mouse_enabled = not mouse_enabled
    finally:
        camera.release()
        if tracker is not None:
            tracker.close()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
