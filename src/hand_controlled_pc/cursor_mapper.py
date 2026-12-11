from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from statistics import median
from typing import Optional

from .geometry import Point2D, clamp


@dataclass(frozen=True)
class CursorMapperConfig:
    screen_width: int
    screen_height: int
    smoothing: float = 0.35
    deadzone_px: float = 7.0
    history_size: int = 5
    reference_hand_scale: float = 0.10
    mirror_x: bool = True


class CursorMapper:
    def __init__(self, config: CursorMapperConfig) -> None:
        if config.screen_width <= 0:
            raise ValueError("screen_width must be positive")
        if config.screen_height <= 0:
            raise ValueError("screen_height must be positive")
        if not 0.0 <= config.smoothing <= 1.0:
            raise ValueError("smoothing must be between 0 and 1")
        if config.deadzone_px < 0.0:
            raise ValueError("deadzone_px must be non-negative")
        if config.history_size <= 0:
            raise ValueError("history_size must be positive")
        if config.reference_hand_scale <= 0.0:
            raise ValueError("reference_hand_scale must be positive")

        self._config = config
        self._current: Optional[Point2D] = None
        self._history: deque[Point2D] = deque(maxlen=config.history_size)

    def reset(self) -> None:
        self._current = None
        self._history.clear()

    def map_point(self, normalized: Point2D, hand_scale: float | None = None) -> Point2D:
        x = clamp(normalized.x, 0.0, 1.0)
        y = clamp(normalized.y, 0.0, 1.0)

        if self._config.mirror_x:
            x = 1.0 - x

        target = Point2D(
            x * (self._config.screen_width - 1),
            y * (self._config.screen_height - 1),
        )

        self._history.append(target)
        filtered_target = self._filter_history()

        scale_factor = 1.0
        if hand_scale is not None and hand_scale > 0.0:
            scale_factor = clamp(self._config.reference_hand_scale / hand_scale, 0.6, 2.5)

        effective_deadzone = self._config.deadzone_px * scale_factor
        effective_smoothing = clamp(self._config.smoothing / scale_factor, 0.12, 0.65)

        if self._current is None:
            self._current = filtered_target
            return filtered_target

        if self._current.distance_to(filtered_target) <= effective_deadzone:
            return self._current

        smoothed = Point2D(
            self._current.x + (filtered_target.x - self._current.x) * effective_smoothing,
            self._current.y + (filtered_target.y - self._current.y) * effective_smoothing,
        )
        self._current = smoothed
        return smoothed

    def _filter_history(self) -> Point2D:
        if len(self._history) == 1:
            return self._history[0]

        return Point2D(
            median(point.x for point in self._history),
            median(point.y for point in self._history),
        )
