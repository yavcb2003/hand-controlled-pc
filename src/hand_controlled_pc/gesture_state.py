from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .geometry import Point2D


@dataclass(frozen=True)
class GestureConfig:
    motion_threshold: float = 4.0
    motion_reset_threshold: float = 1.6
    decision_delay_ms: int = 140
    drag_join_window_ms: int = 120
    drag_release_idle_ms: int = 240
    click_cooldown_ms: int = 200


@dataclass(frozen=True)
class GestureFrame:
    timestamp_ms: int
    index_tip: Optional[Point2D]
    thumb_tip: Optional[Point2D]
    hand_scale: float
    hand_present: bool = True


@dataclass(frozen=True)
class GestureOutput:
    left_click: bool = False
    right_click: bool = False
    drag_start: bool = False
    drag_stop: bool = False
    dragging: bool = False


@dataclass
class _FrameState:
    timestamp_ms: int
    index_tip: Point2D
    thumb_tip: Point2D
    hand_scale: float


class GestureStateMachine:
    def __init__(self, config: GestureConfig | None = None) -> None:
        self._config = config or GestureConfig()
        self.reset()

    def reset(self) -> None:
        self._previous_frame: Optional[_FrameState] = None
        self._index_armed = False
        self._thumb_armed = False
        self._index_candidate_started_ms: Optional[int] = None
        self._thumb_candidate_started_ms: Optional[int] = None
        self._dragging = False
        self._drag_last_motion_ms: Optional[int] = None
        self._last_left_click_ms = -10**12
        self._last_right_click_ms = -10**12

    def update(self, frame: GestureFrame) -> GestureOutput:
        if not frame.hand_present or frame.index_tip is None or frame.thumb_tip is None:
            return self._handle_lost_tracking()

        current = _FrameState(
            timestamp_ms=frame.timestamp_ms,
            index_tip=frame.index_tip,
            thumb_tip=frame.thumb_tip,
            hand_scale=max(frame.hand_scale, 1e-6),
        )

        if self._previous_frame is None:
            self._previous_frame = current
            return GestureOutput(dragging=self._dragging)

        elapsed_ms = max(frame.timestamp_ms - self._previous_frame.timestamp_ms, 1)
        elapsed_seconds = elapsed_ms / 1000.0

        index_speed = current.index_tip.distance_to(self._previous_frame.index_tip) / elapsed_seconds / current.hand_scale
        thumb_speed = current.thumb_tip.distance_to(self._previous_frame.thumb_tip) / elapsed_seconds / current.hand_scale

        index_below_reset = index_speed <= self._config.motion_reset_threshold
        thumb_below_reset = thumb_speed <= self._config.motion_reset_threshold

        if index_below_reset:
            self._index_armed = False
        if thumb_below_reset:
            self._thumb_armed = False

        index_burst = index_speed >= self._config.motion_threshold and not self._index_armed
        thumb_burst = thumb_speed >= self._config.motion_threshold and not self._thumb_armed

        if index_burst:
            self._index_armed = True
            self._index_candidate_started_ms = frame.timestamp_ms

        if thumb_burst:
            self._thumb_armed = True
            self._thumb_candidate_started_ms = frame.timestamp_ms

        output = GestureOutput(dragging=self._dragging)

        if self._dragging:
            if not index_below_reset or not thumb_below_reset:
                self._drag_last_motion_ms = frame.timestamp_ms
            elif self._drag_last_motion_ms is not None and frame.timestamp_ms - self._drag_last_motion_ms >= self._config.drag_release_idle_ms:
                self._dragging = False
                self._drag_last_motion_ms = None
                output = GestureOutput(drag_stop=True)

            self._previous_frame = current
            return output

        if self._drag_candidate_is_ready(frame.timestamp_ms):
            self._start_drag(frame.timestamp_ms)
            self._clear_candidates()
            self._previous_frame = current
            return GestureOutput(drag_start=True, dragging=True)

        if self._should_emit_left_click(frame.timestamp_ms):
            self._index_candidate_started_ms = None
            self._last_left_click_ms = frame.timestamp_ms
            self._previous_frame = current
            return GestureOutput(left_click=True)

        if self._should_emit_right_click(frame.timestamp_ms):
            self._thumb_candidate_started_ms = None
            self._last_right_click_ms = frame.timestamp_ms
            self._previous_frame = current
            return GestureOutput(right_click=True)

        self._previous_frame = current
        return output

    def _drag_candidate_is_ready(self, timestamp_ms: int) -> bool:
        if self._index_candidate_started_ms is None or self._thumb_candidate_started_ms is None:
            return False

        join_window = abs(self._index_candidate_started_ms - self._thumb_candidate_started_ms)
        if join_window > self._config.drag_join_window_ms:
            return False

        index_age = timestamp_ms - self._index_candidate_started_ms
        thumb_age = timestamp_ms - self._thumb_candidate_started_ms
        return index_age >= self._config.decision_delay_ms or thumb_age >= self._config.decision_delay_ms

    def _should_emit_left_click(self, timestamp_ms: int) -> bool:
        if self._index_candidate_started_ms is None:
            return False
        if self._thumb_candidate_started_ms is not None:
            return False
        if timestamp_ms - self._index_candidate_started_ms < self._config.decision_delay_ms:
            return False
        if timestamp_ms - self._last_left_click_ms < self._config.click_cooldown_ms:
            return False
        return True

    def _should_emit_right_click(self, timestamp_ms: int) -> bool:
        if self._thumb_candidate_started_ms is None:
            return False
        if self._index_candidate_started_ms is not None:
            return False
        if timestamp_ms - self._thumb_candidate_started_ms < self._config.decision_delay_ms:
            return False
        if timestamp_ms - self._last_right_click_ms < self._config.click_cooldown_ms:
            return False
        return True

    def _start_drag(self, timestamp_ms: int) -> None:
        self._dragging = True
        self._drag_last_motion_ms = timestamp_ms

    def _clear_candidates(self) -> None:
        self._index_candidate_started_ms = None
        self._thumb_candidate_started_ms = None

    def _handle_lost_tracking(self) -> GestureOutput:
        self._previous_frame = None
        self._index_armed = False
        self._thumb_armed = False
        self._clear_candidates()

        if self._dragging:
            self._dragging = False
            self._drag_last_motion_ms = None
            return GestureOutput(drag_stop=True)

        return GestureOutput()
