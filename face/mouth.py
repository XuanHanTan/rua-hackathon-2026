"""Mouth open/closed from the laptop webcam with MediaPipe. In the sim, use sim.truth.mouth_open()."""

from collections import deque
import math
import threading
import time

import cv2

from face._landmarker import detect_landmarks

OPEN_RATIO = 0.35
CLOSED_RATIO = 0.2

# MediaPipe Face Landmarker indices: inner upper/lower lip and inner mouth corners.
_UPPER_LIP = 13
_LOWER_LIP = 14
_LEFT_CORNER = 78
_RIGHT_CORNER = 308


def mouth_aspect_ratio(landmarks) -> float:
    """Vertical inner-lip opening divided by mouth width."""
    upper = landmarks[_UPPER_LIP]
    lower = landmarks[_LOWER_LIP]
    left = landmarks[_LEFT_CORNER]
    right = landmarks[_RIGHT_CORNER]
    vertical = math.hypot(upper.x - lower.x, upper.y - lower.y)
    width = math.hypot(left.x - right.x, left.y - right.y)
    return vertical / max(width, 1e-6)


def annotate_mouth_frame(frame, landmarks, is_open: bool, ratio: float):
    """Draw mouth open/closed status and lip landmarks onto a BGR frame."""
    out = frame.copy()
    h, w = out.shape[:2]
    color = (0, 220, 100) if is_open else (0, 140, 255)
    label = f"MOUTH: {'OPEN' if is_open else 'CLOSED'}  ratio={ratio:.2f}"
    cv2.putText(out, label, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)
    if landmarks is not None:
        for idx in (_UPPER_LIP, _LOWER_LIP, _LEFT_CORNER, _RIGHT_CORNER):
            pt = (int(landmarks[idx].x * w), int(landmarks[idx].y * h))
            cv2.circle(out, pt, 4, color, -1)
    return out


class MouthWatcher:
    """Watches the laptop webcam (or sim truth) for mouth open/close state and transitions."""

    def __init__(self, camera_index: int = 0, *, use_sim: bool = False) -> None:
        self._camera_index = camera_index
        self._use_sim = use_sim
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._cap: cv2.VideoCapture | None = None
        self._is_open = False
        self._ratio = 0.0
        self._events: deque[tuple[float, bool]] = deque(maxlen=256)
        self._latest_jpeg: bytes | None = None
        self._latest_annotated_jpeg: bytes | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        if not self._use_sim:
            cap = cv2.VideoCapture(self._camera_index)
            if not cap.isOpened():
                cap.release()
                raise RuntimeError(f"Could not open laptop webcam (index {self._camera_index})")
            self._cap = cap
        target = self._sim_loop if self._use_sim else self._webcam_loop
        self._thread = threading.Thread(target=target, name="MouthWatcher", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def _record_state(self, new_open: bool) -> None:
        now = time.monotonic()
        with self._lock:
            if new_open != self._is_open:
                self._is_open = new_open
                self._events.append((now, new_open))

    def _sim_loop(self) -> None:
        from sim import truth  # noqa: PLC0415

        while not self._stop_event.is_set():
            try:
                self._record_state(truth.mouth_open())
            except RuntimeError:
                pass
            time.sleep(0.05)

    def _webcam_loop(self) -> None:
        assert self._cap is not None
        while not self._stop_event.is_set():
            ok, frame = self._cap.read()
            if not ok:
                time.sleep(0.05)
                continue
            ok_enc, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if ok_enc:
                with self._lock:
                    self._latest_jpeg = buf.tobytes()
            landmarks = detect_landmarks(frame)
            ratio = self._ratio
            if landmarks is not None:
                ratio = mouth_aspect_ratio(landmarks)
                with self._lock:
                    self._ratio = ratio
                    currently_open = self._is_open
                if not currently_open and ratio >= OPEN_RATIO:
                    self._record_state(True)
                elif currently_open and ratio <= CLOSED_RATIO:
                    self._record_state(False)
            annotated = self._annotate(frame, landmarks, ratio)
            ok_ann, ann_buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if ok_ann:
                with self._lock:
                    self._latest_annotated_jpeg = ann_buf.tobytes()
            time.sleep(0.02)

    def _annotate(self, frame, landmarks, ratio: float):
        with self._lock:
            is_open = self._is_open
        return annotate_mouth_frame(frame, landmarks, is_open, ratio)

    @property
    def is_open(self) -> bool:
        with self._lock:
            return self._is_open

    @property
    def ratio(self) -> float:
        with self._lock:
            return self._ratio

    def latest_annotated_frame(self) -> bytes | None:
        """The newest webcam JPEG with mouth status overlay."""
        with self._lock:
            return self._latest_annotated_jpeg

    def reopened_since(self, since: float) -> bool:
        """True if the mouth went closed then open after time.monotonic() value `since`."""
        with self._lock:
            saw_close = False
            for ts, opened in self._events:
                if ts < since:
                    continue
                if not opened:
                    saw_close = True
                elif saw_close and opened:
                    return True
            return False

    def latest_frame(self) -> bytes | None:
        """The newest webcam JPEG, for jev.bitten()."""
        with self._lock:
            return self._latest_jpeg
