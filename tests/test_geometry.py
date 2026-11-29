from pathlib import Path

import numpy as np
import pytest

from common import geometry
from common.geometry import FLIPS, Lens

SIZE = (480, 640)  # (height, width)
LENS = Lens(focal_px=313.0, size=SIZE, flip="none")


def look_down_camera(position):
    """A camera at `position` looking straight down: image right = world +X, image up = world +Y."""
    # Columns are the camera's x (image right), y (image up) and z (backwards, here world up) axes.
    return np.asarray(position, dtype=float), np.eye(3)


def test_centre_pixel_looks_along_minus_z():
    ray = geometry.pixel_ray((240, 320), LENS)
    assert np.allclose(ray, [0.0, 0.0, -1.0])


def test_pixel_right_of_centre_looks_right():
    ray = geometry.pixel_ray((240, 320 + 313), LENS)
    assert np.allclose(ray, np.array([1.0, 0.0, -1.0]) / np.sqrt(2))


def test_pixel_below_centre_looks_down():
    ray = geometry.pixel_ray((240 + 313, 320), LENS)
    assert np.allclose(ray, np.array([0.0, -1.0, -1.0]) / np.sqrt(2))


def test_mirror_x_flips_horizontal_direction():
    lens = Lens(313.0, SIZE, "mirror_x")
    assert np.allclose(geometry.pixel_ray((240, 320 + 313), lens), np.array([-1.0, 0.0, -1.0]) / np.sqrt(2))


@pytest.mark.parametrize("flip", FLIPS)
def test_project_inverts_pixel_ray(flip):
    lens = Lens(313.0, SIZE, flip)
    cam_pos, cam_rot = look_down_camera((0.2, 0.0, 0.3))
    point = np.array([0.25, -0.03, 0.01])
    pixel = geometry.project(point, cam_pos, cam_rot, lens)
    direction = cam_rot @ geometry.pixel_ray(pixel, lens)
    expected = (point - cam_pos) / np.linalg.norm(point - cam_pos)
    assert np.allclose(direction, expected, atol=1e-9)


def test_ray_to_height():
    point = geometry.ray_to_height(np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, -1.0]), 0.25)
    assert np.allclose(point, [0.75, 0.0, 0.25])


def test_ray_parallel_to_plane_has_no_hit():
    assert geometry.ray_to_height(np.zeros(3), np.array([1.0, 0.0, 0.0]), 0.1) is None


def test_ray_pointing_away_from_plane_has_no_hit():
    assert geometry.ray_to_height(np.zeros(3), np.array([0.0, 0.0, 1.0]), -0.1) is None


def test_triangulate_two_rays():
    target = np.array([0.2, 0.05, 0.02])
    origins = [np.array([0.1, 0.0, 0.3]), np.array([0.1, 0.03, 0.3])]
    directions = [(target - o) / np.linalg.norm(target - o) for o in origins]
    point, residual = geometry.triangulate(origins, directions)
    assert np.allclose(point, target, atol=1e-9)
    assert residual < 1e-9


def test_triangulate_reports_disagreeing_rays():
    origins = [np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.1, 0.0])]
    directions = [np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])]
    _, residual = geometry.triangulate(origins, directions)
    assert residual > 0.01


def test_face_distance():
    assert geometry.face_distance(eye_gap_px=63.0, focal_px=500.0) == pytest.approx(0.5)


def tilt(radians: float) -> np.ndarray:
    """Rotation about the world X axis."""
    c, s = np.cos(radians), np.sin(radians)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def synthetic_views(lens, rng, heights):
    """Points at the given heights seen from a camera, after a slide, and after a small tilt."""
    cam_pos, cam_rot = look_down_camera((0.2, 0.0, 0.25))
    count = len(heights)
    scene = np.column_stack([rng.uniform(0.1, 0.3, count), rng.uniform(-0.1, 0.1, count), heights])
    poses = [(cam_pos, cam_rot), (cam_pos + np.array([0.03, 0.0, 0.0]), cam_rot), (cam_pos, tilt(0.15) @ cam_rot)]
    pixels = [np.array([geometry.project(p, pos, rot, lens) for p in scene]) for pos, rot in poses]
    return poses, pixels[0], pixels[1:]


@pytest.mark.parametrize("flip", FLIPS)
def test_fit_lens_recovers_focal_and_flip(flip):
    rng = np.random.default_rng(1)
    truth = Lens(313.0, SIZE, flip)
    poses, first, later = synthetic_views(truth, rng, np.zeros(200))
    first = first + rng.normal(0, 0.5, first.shape)
    later = [points + rng.normal(0, 0.5, points.shape) for points in later]
    fitted, error_px = geometry.fit_lens(poses, first, later, SIZE)
    assert fitted.flip == flip
    assert fitted.focal_px == pytest.approx(313.0, rel=0.02)
    assert error_px < 2.0


def test_fit_lens_needs_no_flat_table():
    rng = np.random.default_rng(2)
    truth = Lens(313.0, SIZE, "none")
    # Every feature sits on food, plates or bowls, anywhere from the table to 4 cm up.
    poses, first, later = synthetic_views(truth, rng, rng.uniform(0.0, 0.04, 200))
    first = first + rng.normal(0, 0.5, first.shape)
    later = [points + rng.normal(0, 0.5, points.shape) for points in later]
    fitted, _ = geometry.fit_lens(poses, first, later, SIZE)
    assert fitted.focal_px == pytest.approx(313.0, rel=0.01)


def recorded_survey():
    """Features tracked across the sim's survey views; most sit on food and plates, not the table."""
    data = np.load(Path(__file__).with_name("data") / "sim_survey_tracks.npz")
    poses = list(zip(data["positions"], data["rotations"], strict=True))
    return poses, data["first"], list(data["later"]), tuple(int(v) for v in data["size"])


SIM_LENS = Lens(240 / np.tan(np.radians(37.5)), (480, 640), "none")


def test_fit_lens_on_a_recorded_sim_survey():
    # Small 3 cm moves only loosely fix the focal length, so it lands within a few percent.
    fitted, _ = geometry.fit_lens(*recorded_survey())
    assert fitted.flip == "none"
    assert fitted.focal_px == pytest.approx(SIM_LENS.focal_px, rel=0.03)


def test_choose_lens_keeps_the_modelled_lens_when_the_views_agree_with_it():
    lens, _ = geometry.choose_lens(*recorded_survey(), modelled=SIM_LENS)
    assert lens == SIM_LENS


def test_choose_lens_follows_the_views_when_the_camera_differs_from_the_model():
    rng = np.random.default_rng(3)
    wide = Lens(450.0, SIZE, "mirror_x")
    poses, first, later = synthetic_views(wide, rng, rng.uniform(0.0, 0.04, 200))
    lens, _ = geometry.choose_lens(poses, first, later, SIZE, modelled=Lens(313.0, SIZE, "none"))
    assert lens.flip == "mirror_x"
    assert lens.focal_px == pytest.approx(450.0, rel=0.02)
