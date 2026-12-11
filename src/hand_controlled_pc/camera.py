from __future__ import annotations

from typing import Optional


class CameraStream:
    def __init__(self, camera_index: int = 0, width: int = 1280, height: int = 720) -> None:
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self._capture: Optional[object] = None
        self._cv2 = None

    def open(self) -> "CameraStream":
        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError("Install the vision extra to use the camera stream") from exc

        self._cv2 = cv2
        self._capture = cv2.VideoCapture(self.camera_index)
        self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)

        if not self._capture.isOpened():
            raise RuntimeError(f"Unable to open camera {self.camera_index}")

        return self

    def read(self):
        if self._capture is None:
            raise RuntimeError("CameraStream.open() must be called before read()")
        return self._capture.read()

    def release(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def __enter__(self) -> "CameraStream":
        return self.open()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()
