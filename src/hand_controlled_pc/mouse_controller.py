from __future__ import annotations

from dataclasses import dataclass
import sys
from typing import Protocol


class MouseController(Protocol):
    def screen_size(self) -> tuple[int, int]:
        ...

    def move_to(self, x: float, y: float) -> None:
        ...

    def left_click(self) -> None:
        ...

    def left_down(self) -> None:
        ...

    def left_up(self) -> None:
        ...

    def right_click(self) -> None:
        ...

    def scroll(self, delta: int) -> None:
        ...


@dataclass
class NoOpMouseController:
    width: int = 1920
    height: int = 1080

    def screen_size(self) -> tuple[int, int]:
        return self.width, self.height

    def move_to(self, x: float, y: float) -> None:
        return None

    def left_click(self) -> None:
        return None

    def left_down(self) -> None:
        return None

    def left_up(self) -> None:
        return None

    def right_click(self) -> None:
        return None

    def scroll(self, delta: int) -> None:
        return None


class WindowsMouseController:
    def __init__(self) -> None:
        if sys.platform != "win32":
            raise RuntimeError("WindowsMouseController requires Windows")

        import ctypes

        self._user32 = ctypes.windll.user32

    def screen_size(self) -> tuple[int, int]:
        return self._user32.GetSystemMetrics(0), self._user32.GetSystemMetrics(1)

    def move_to(self, x: float, y: float) -> None:
        self._user32.SetCursorPos(int(round(x)), int(round(y)))

    def left_click(self) -> None:
        self.left_down()
        self.left_up()

    def left_down(self) -> None:
        self._mouse_event(0x0002, 0)

    def left_up(self) -> None:
        self._mouse_event(0x0004, 0)

    def right_click(self) -> None:
        self._mouse_event(0x0008, 0)
        self._mouse_event(0x0010, 0)

    def scroll(self, delta: int) -> None:
        self._mouse_event(0x0800, delta)

    def _mouse_event(self, flags: int, data: int) -> None:
        self._user32.mouse_event(flags, 0, 0, data, 0)


def create_mouse_controller() -> MouseController:
    if sys.platform == "win32":
        return WindowsMouseController()
    return NoOpMouseController()
