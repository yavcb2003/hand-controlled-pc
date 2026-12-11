from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from urllib.error import URLError
from urllib.request import urlopen
import shutil

from .geometry import Point2D


DEFAULT_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (13, 17),
    (17, 18),
    (18, 19),
    (19, 20),
    (0, 17),
)


@dataclass(frozen=True)
class TrackedHand:
    handedness: str
    landmarks: tuple[Point2D, ...]
    index_tip: Point2D
    thumb_tip: Point2D
    wrist: Point2D
    hand_scale: float


@dataclass(frozen=True)
class HandTrackingFrame:
    hands: tuple[TrackedHand, ...]

    def hand(self, handedness: str) -> TrackedHand | None:
        target = handedness.casefold()
        for hand in self.hands:
            if hand.handedness.casefold() == target:
                return hand
        return None

    @property
    def has_hands(self) -> bool:
        return bool(self.hands)


@dataclass(frozen=True)
class HandTrackingResult:
    hand_present: bool
    pinch_ratio: Optional[float]
    index_tip: Optional[Point2D]
    thumb_tip: Optional[Point2D]
    raw_landmarks: tuple[Point2D, ...] | None = None
    handedness: Optional[str] = None


class MediaPipeHandTracker:
    def __init__(
        self,
        max_num_hands: int = 2,
        detection_confidence: float = 0.6,
        tracking_confidence: float = 0.6,
        model_path: str | Path | None = None,
    ) -> None:
        try:
            import cv2
            import mediapipe as mp
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision
        except ImportError as exc:
            raise RuntimeError("Install the vision extra to use MediaPipeHandTracker") from exc

        self._cv2 = cv2
        self._mp = mp
        self._vision = vision
        self._model_path = self._ensure_model_file(model_path)
        base_options = python.BaseOptions(model_asset_path=str(self._model_path))
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=max_num_hands,
            min_hand_detection_confidence=detection_confidence,
            min_hand_presence_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)

    def track(self, frame_bgr, timestamp_ms: int) -> HandTrackingFrame:
        frame_rgb = self._cv2.cvtColor(frame_bgr, self._cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=frame_rgb)
        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)

        if not result.hand_landmarks:
            return HandTrackingFrame(())

        hands: list[TrackedHand] = []
        handedness_list = getattr(result, "handedness", None) or []

        for index, hand_landmarks in enumerate(result.hand_landmarks):
            points = tuple(Point2D(landmark.x, landmark.y) for landmark in hand_landmarks)
            handedness = "Unknown"
            if index < len(handedness_list) and handedness_list[index]:
                handedness = handedness_list[index][0].category_name

            wrist = points[0]
            index_tip = points[8]
            thumb_tip = points[4]
            hand_scale = max(wrist.distance_to(points[9]), 1e-6)

            hands.append(
                TrackedHand(
                    handedness=handedness,
                    landmarks=points,
                    index_tip=index_tip,
                    thumb_tip=thumb_tip,
                    wrist=wrist,
                    hand_scale=hand_scale,
                )
            )

        return HandTrackingFrame(tuple(hands))

    def draw_landmarks(self, frame_bgr, tracking_frame: HandTrackingFrame, mirror_x: bool = False):
        if not tracking_frame.hands:
            return frame_bgr

        frame_height, frame_width = frame_bgr.shape[:2]
        label_y = 28

        def to_pixel(point: Point2D) -> tuple[int, int]:
            x = 1.0 - point.x if mirror_x else point.x
            return (int(x * (frame_width - 1)), int(point.y * (frame_height - 1)))

        for hand in tracking_frame.hands:
            if hand.handedness.casefold() == "right":
                line_color = (0, 220, 120)
                point_color = (0, 255, 0)
            elif hand.handedness.casefold() == "left":
                line_color = (0, 170, 255)
                point_color = (255, 128, 0)
            else:
                line_color = (200, 200, 200)
                point_color = (255, 255, 255)

            for start_index, end_index in HAND_CONNECTIONS:
                start_point = hand.landmarks[start_index]
                end_point = hand.landmarks[end_index]
                self._cv2.line(
                    frame_bgr,
                    to_pixel(start_point),
                    to_pixel(end_point),
                    line_color,
                    2,
                )

            for index, point in enumerate(hand.landmarks):
                radius = 7 if index in (4, 8) else 4
                color = point_color if index in (4, 8) else (255, 255, 255)
                self._cv2.circle(
                    frame_bgr,
                    to_pixel(point),
                    radius,
                    color,
                    -1,
                )

            self._cv2.putText(
                frame_bgr,
                hand.handedness,
                (20, label_y),
                self._cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
                self._cv2.LINE_AA,
            )
            label_y += 28
        return frame_bgr

    def close(self) -> None:
        self._landmarker.close()

    def _ensure_model_file(self, model_path: str | Path | None) -> Path:
        if model_path is None:
            project_root = Path(__file__).resolve().parents[2]
            model_path = project_root / "models" / "hand_landmarker.task"

        resolved_path = Path(model_path)
        if resolved_path.exists():
            return resolved_path

        resolved_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            with urlopen(DEFAULT_MODEL_URL, timeout=30) as response, resolved_path.open("wb") as target:
                shutil.copyfileobj(response, target)
        except (URLError, OSError) as exc:
            if resolved_path.exists():
                resolved_path.unlink(missing_ok=True)
            raise RuntimeError(
                "Unable to download the MediaPipe hand model automatically. "
                f"Download it manually from {DEFAULT_MODEL_URL} and save it as {resolved_path}."
            ) from exc

        return resolved_path
