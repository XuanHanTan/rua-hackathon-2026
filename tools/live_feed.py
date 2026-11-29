"""Live camera feed dashboard (laptop webcam + mouth status, and wrist camera via RUA StationClient).

    uv run python -m tools.live_feed
"""

import argparse
import asyncio
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading
import time

import cv2
import numpy as np
from hebbian_rua import StationClient

from face._landmarker import detect_landmarks
from face.mouth import CLOSED_RATIO, OPEN_RATIO, MouthWatcher, annotate_mouth_frame, mouth_aspect_ratio

HTML = """<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Feeding Robot Live Feed</title>
  <style>
    body { margin: 0; padding: 20px; background: #111; color: #eee; font-family: system-ui, sans-serif; }
    h1 { font-size: 18px; margin: 0 0 14px; font-weight: 600; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 16px; }
    .card { background: #1c1c1e; border-radius: 10px; padding: 12px; }
    .card h2 { font-size: 14px; margin: 0 0 8px; color: #aaa; }
    img { width: 100%; border-radius: 6px; background: #000; display: block; }
  </style>
</head>
<body>
  <h1>Feeding Robot — Live Feed</h1>
  <div class="grid">
    <div class="card">
      <h2>Laptop Webcam (Mouth Tracker)</h2>
      <img src="/webcam.mjpg" alt="Webcam feed">
    </div>
    <div class="card">
      <h2>Wrist Camera (RUA Station)</h2>
      <img src="/wrist.mjpg" alt="Wrist camera (start station to view)">
    </div>
  </div>
</body>
</html>
"""


class WristPoller:
    """Continuously fetches the wrist camera JPEG from the RUA station via StationClient."""

    def __init__(self, station_url: str) -> None:
        self._station_url = station_url
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._latest: bytes | None = None
        self._is_open = False
        self._ratio = 0.0
        self._thread = threading.Thread(target=self._run, name="WristPoller", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)

    def latest(self) -> bytes | None:
        with self._lock:
            return self._latest

    def _run(self) -> None:
        asyncio.run(self._loop())

    async def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                async with StationClient(self._station_url) as station:
                    names = await station.camera_names()
                    cam = "sim_wrist" if "sim_wrist" in names else ("wrist" if "wrist" in names else (names[0] if names else None))
                    while not self._stop.is_set() and cam is not None:
                        frame = await station.camera_jpeg(cam)
                        if frame.jpeg:
                            annotated = self._annotate_jpeg(frame.jpeg)
                            with self._lock:
                                self._latest = annotated
                        await asyncio.sleep(0.05)
            except Exception:
                await asyncio.sleep(1.0)

    def _annotate_jpeg(self, jpeg: bytes) -> bytes:
        image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            return jpeg
        landmarks = detect_landmarks(image)
        used = image
        if landmarks is None:
            for rot in (cv2.ROTATE_180, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE):
                rotated = cv2.rotate(image, rot)
                landmarks = detect_landmarks(rotated)
                if landmarks is not None:
                    used = rotated
                    break
        if landmarks is not None:
            self._ratio = mouth_aspect_ratio(landmarks)
            if not self._is_open and self._ratio >= OPEN_RATIO:
                self._is_open = True
            elif self._is_open and self._ratio <= CLOSED_RATIO:
                self._is_open = False
        out = annotate_mouth_frame(used, landmarks, self._is_open, self._ratio)
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return buf.tobytes() if ok else jpeg


def make_handler(watcher: MouthWatcher, wrist: WristPoller):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_GET(self):
            if self.path == "/":
                body = HTML.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path in ("/webcam.mjpg", "/wrist.mjpg"):
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                try:
                    while True:
                        jpeg = (
                            watcher.latest_annotated_frame()
                            if self.path == "/webcam.mjpg"
                            else wrist.latest()
                        )
                        if jpeg:
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n")
                            self.wfile.flush()
                        time.sleep(0.05)
                except (BrokenPipeError, ConnectionResetError):
                    return

            self.send_response(404)
            self.end_headers()

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="OpenCV webcam index (default: 0)")
    parser.add_argument("--port", type=int, default=8795, help="HTTP port (default: 8795)")
    parser.add_argument("--station", default="http://127.0.0.1:8792", help="RUA station URL")
    args = parser.parse_args()

    watcher = MouthWatcher(camera_index=args.camera)
    watcher.start()
    wrist = WristPoller(args.station)
    wrist.start()
    # Both camera streams are unauthenticated; do not expose them to the LAN.
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(watcher, wrist))
    print(f"Live feed running at http://127.0.0.1:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        # serve_forever has already returned; shutdown from this thread is unnecessary.
        server.server_close()
        wrist.stop()
        watcher.stop()


if __name__ == "__main__":
    main()
