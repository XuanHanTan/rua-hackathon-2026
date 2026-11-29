import numpy as np
import pytest

from common import startup


def test_face_approach_sits_back_toward_the_arm():
    mouth = (0.042, 0.248, 0.255)
    approach = startup.face_approach_for(mouth)
    x, y, z = approach.xyz
    assert z == pytest.approx(mouth[2])
    assert np.hypot(x - mouth[0], y - mouth[1]) == pytest.approx(startup.FACE_STANDOFF)
    assert np.hypot(x, y) < np.hypot(mouth[0], mouth[1])  # closer to the arm base than the mouth


def textured(rng, size=(240, 320)):
    image = (rng.random(size) * 255).astype(np.uint8)
    return np.dstack([image] * 3)


def test_track_features_follows_a_shifted_image():
    rng = np.random.default_rng(0)
    first = textured(rng)
    shifted = np.roll(first, shift=(6, -4), axis=(0, 1))
    points, later = startup.track_features(first, [shifted])
    assert len(points) > 50
    flow = later[0] - points
    assert np.median(flow[:, 0]) == pytest.approx(6, abs=0.3)
    assert np.median(flow[:, 1]) == pytest.approx(-4, abs=0.3)


def test_track_features_drops_points_that_ride_with_the_camera():
    rng = np.random.default_rng(0)
    first = textured(rng)
    same = first.copy()
    points, _ = startup.track_features(first, [same])
    assert len(points) == 0
