"""Mouth open/closed from the laptop webcam with MediaPipe. In the sim, use sim.truth.mouth_open()."""

from __future__ import annotations

import math
from pathlib import Path
import threading
import time
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision
import numpy as np

# Tuned on webcam (natural bite opening is ~0.15-0.25 MAR).
OPEN_RATIO = 0.15
CLOSED_RATIO = 0.10

_INNER_GAP_PAIRS = ((82, 87), (13, 14), (312, 317))
_LEFT_CORNER_IDX = 61
_RIGHT_CORNER_IDX = 291

_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
_DEFAULT_MODEL_PATHS = (
    Path(__file__).resolve().parent.parent / "models" / "face_landmarker.task",
    Path(__file__).resolve().parent.parent.parent / "feeding" / "models" / "face_landmarker.task",
)


def resolve_face_landmarker_model(model_path: str | Path | None = None) -> Path:
    """Locate face_landmarker.task, downloading it to models/ if absent."""
    if model_path is not None:
        p = Path(model_path)
        if p.exists():
            return p
    for candidate in _DEFAULT_MODEL_PATHS:
        if candidate.exists():
            return candidate
    target = _DEFAULT_MODEL_PATHS[0]
    target.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(_MODEL_URL, target)
    return target


def compute_mar(landmarks_px: np.ndarray) -> float:
    """Compute averaged Mouth Aspect Ratio from 478-point pixel landmarks."""
    left = landmarks_px[_LEFT_CORNER_IDX]
    right = landmarks_px[_RIGHT_CORNER_IDX]
    width = float(math.hypot(right[0] - left[0], right[1] - left[1]))
    if width < 1e-6:
        return 0.0
    gaps = [
        float(math.hypot(landmarks_px[u, 0] - landmarks_px[l, 0], landmarks_px[u, 1] - landmarks_px[l, 1]))
        for u, l in _INNER_GAP_PAIRS
    ]
    return (sum(gaps) / len(gaps)) / width


class MouthWatcher:
    def __init__(
        self,
        camera_index: int = 0,
        open_ratio: float = OPEN_RATIO,
        closed_ratio: float = CLOSED_RATIO,
        border_pad_frac: float = 0.15,
        min_confidence: float = 0.15,
        model_path: str | Path | None = None,
        sim_mode: bool = False,
    ) -> None:
        self.camera_index = camera_index
        self.open_ratio = open_ratio
        self.closed_ratio = closed_ratio
        self.border_pad_frac = border_pad_frac
        self.min_confidence = min_confidence
        self.model_path = model_path
        self.sim_mode = sim_mode

        self._lock = threading.Lock()
        self._is_open = False
        self._mar = 0.0
        self._latest_jpeg: bytes | None = None
        self._open_since_s: float | None = None
        self._closed_since_s: float | None = time.monotonic()
        self._transitions: list[tuple[float, bool]] = []

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_ts_ms = -1
        # Sim: the last sim.truth value seen, and whether set_sim_open() has been called.
        self._last_truth: bool | None = None
        self._manual_set = False

    def start(self) -> None:
        if self.sim_mode or self._thread is not None:
            return
        cap = self._open_camera()
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, args=(cap,), name="MouthWatcher", daemon=True)
        self._thread.start()

    def _open_camera(self, timeout_s: float = 3.0) -> cv2.VideoCapture:
        """Open the webcam on the calling (main) thread so macOS can show its permission prompt."""
        cap = cv2.VideoCapture(self.camera_index)
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if cap.isOpened():
                ok, _ = cap.read()
                if ok:
                    return cap
            time.sleep(0.1)
        cap.release()
        raise RuntimeError(
            f"Webcam {self.camera_index} gave no frames. Check that this terminal has camera access "
            "(System Settings > Privacy & Security > Camera) and that no other app is using it."
        )

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def __enter__(self) -> "MouthWatcher":
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()

    @property
    def is_open(self) -> bool:
        if self.sim_mode:
            try:
                from sim import truth

                truth_open = bool(truth.mouth_open())
            except Exception:
                truth_open = None
            if truth_open is not None:
                with self._lock:
                    # Follow the sim only when its value changes, so keyboard toggles
                    # (set_sim_open) and the viewer's space bar can both drive the state.
                    if truth_open != self._last_truth:
                        if self._last_truth is not None or not self._manual_set:
                            self._apply_open_state(truth_open, time.monotonic())
                        self._last_truth = truth_open
        with self._lock:
            return self._is_open

    def open_duration_s(self, now_s: float | None = None) -> float:
        t = time.monotonic() if now_s is None else now_s
        _ = self.is_open
        with self._lock:
            if not self._is_open or self._open_since_s is None:
                return 0.0
            return max(0.0, t - self._open_since_s)

    def closed_duration_s(self, now_s: float | None = None) -> float:
        t = time.monotonic() if now_s is None else now_s
        _ = self.is_open
        with self._lock:
            if self._is_open or self._closed_since_s is None:
                return 0.0
            return max(0.0, t - self._closed_since_s)

    def reopened_since(self, since: float) -> bool:
        """True if the mouth went closed then open after time.monotonic() value `since`."""
        _ = self.is_open
        with self._lock:
            saw_close = False
            for ts, opened in self._transitions:
                if ts < since:
                    continue
                if not opened:
                    saw_close = True
                elif opened and saw_close:
                    return True
            return False

    def latest_frame(self) -> bytes | None:
        """The newest webcam JPEG, for jev.bitten()."""
        with self._lock:
            return self._latest_jpeg

    def set_sim_open(self, opened: bool, timestamp_s: float | None = None) -> None:
        t = time.monotonic() if timestamp_s is None else timestamp_s
        with self._lock:
            self._manual_set = True
            self._apply_open_state(opened, t)

    def _apply_open_state(self, opened: bool, now_s: float) -> None:
        if opened != self._is_open:
            self._is_open = opened
            self._transitions.append((now_s, opened))
            if len(self._transitions) > 200:
                self._transitions = self._transitions[-100:]
            if opened:
                self._open_since_s = now_s
                self._closed_since_s = None
            else:
                self._closed_since_s = now_s
                self._open_since_s = None

    def process_frame(
        self, bgr_frame: np.ndarray, landmarker: vision.FaceLandmarker, now_s: float | None = None
    ) -> bool:
        t = time.monotonic() if now_s is None else now_s
        ok_enc, buf = cv2.imencode(".jpg", bgr_frame)
        jpeg_bytes = buf.tobytes() if ok_enc else None

        h, w = bgr_frame.shape[:2]
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        pad_y = int(round(h * self.border_pad_frac))
        pad_x = int(round(w * self.border_pad_frac))
        if pad_x > 0 or pad_y > 0:
            rgb = cv2.copyMakeBorder(rgb, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=(128, 128, 128))
        ph, pw = rgb.shape[:2]

        ts_ms = max(self._last_ts_ms + 1, int(t * 1000.0))
        self._last_ts_ms = ts_ms
        result = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts_ms)

        with self._lock:
            if jpeg_bytes is not None:
                self._latest_jpeg = jpeg_bytes
            if not result.face_landmarks:
                return False

            face = result.face_landmarks[0]
            landmarks_px = np.array([[lm.x * pw - pad_x, lm.y * ph - pad_y] for lm in face], dtype=np.float64)
            mar = compute_mar(landmarks_px)
            self._mar = mar
            if self._is_open and mar < self.closed_ratio:
                self._apply_open_state(False, t)
            elif not self._is_open and mar >= self.open_ratio:
                self._apply_open_state(True, t)
        return True

    def _run_loop(self, cap: cv2.VideoCapture) -> None:
        model = resolve_face_landmarker_model(self.model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=self.min_confidence,
            min_face_presence_confidence=self.min_confidence,
            min_tracking_confidence=self.min_confidence,
        )
        try:
            with vision.FaceLandmarker.create_from_options(options) as landmarker:
                while not self._stop_event.is_set():
                    if not cap.isOpened():
                        time.sleep(0.1)
                        continue
                    ok, frame = cap.read()
                    if not ok:
                        time.sleep(0.02)
                        continue
                    self.process_frame(frame, landmarker)
        finally:
            cap.release()
