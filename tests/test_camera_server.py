"""Camera protocol regression tests; no MuJoCo or hardware required."""

import json
import socket
import time

import pytest

from sim.camera_server import CameraServer, MAX_REQUEST_BYTES


@pytest.fixture
def camera():
    # AF_UNIX paths are short on macOS; use a short temporary directory.
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory(dir="/tmp") as directory:
        path = Path(directory) / "camera.sock"
        server = CameraServer(path, ["wrist"], lambda name: b"jpeg")
        try:
            yield path, server
        finally:
            server.close()


def connect(path):
    client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    client.settimeout(2)
    client.connect(str(path))
    return client


@pytest.mark.parametrize("payload", [b"not-json\n", b"[]\n", b"x" * (MAX_REQUEST_BYTES + 1) + b"\n"])
def test_malformed_request_closes_only_its_connection(camera, payload):
    path, _ = camera
    with connect(path) as client:
        client.sendall(payload)
        try:
            assert client.recv(1) == b""
        except ConnectionResetError:
            pass
    with connect(path) as client, client.makefile("rwb") as stream:
        stream.write(b'{"list": true}\n')
        stream.flush()
        assert json.loads(stream.readline())["names"] == ["wrist"]


def test_frame_request_is_served_on_sim_thread(camera):
    path, server = camera
    with connect(path) as client, client.makefile("rwb") as stream:
        stream.write(b'{"camera": "wrist"}\n')
        stream.flush()
        deadline = time.monotonic() + 1.0
        while True:
            with server._lock:
                if server._pending:
                    break
            assert time.monotonic() < deadline
            time.sleep(0.005)
        server.serve_pending()
        assert json.loads(stream.readline()) == {"bytes": 4}
        assert stream.read(4) == b"jpeg"
