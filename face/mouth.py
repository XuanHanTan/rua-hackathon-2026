"""Mouth open/closed from the laptop webcam with MediaPipe. In the sim, use sim.truth.mouth_open()."""

OPEN_RATIO = 0.35
CLOSED_RATIO = 0.2


class MouthWatcher:
    def start(self) -> None:
        raise NotImplementedError("face.mouth.MouthWatcher.start")

    def stop(self) -> None:
        raise NotImplementedError("face.mouth.MouthWatcher.stop")

    @property
    def is_open(self) -> bool:
        raise NotImplementedError("face.mouth.MouthWatcher.is_open")

    def reopened_since(self, since: float) -> bool:
        """True if the mouth went closed then open after time.monotonic() value `since`."""
        raise NotImplementedError("face.mouth.MouthWatcher.reopened_since")

    def latest_frame(self) -> bytes | None:
        """The newest webcam JPEG, for jev.bitten()."""
        raise NotImplementedError("face.mouth.MouthWatcher.latest_frame")
