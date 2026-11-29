import numpy as np
import pytest

from common import camera_model

# The sim's rest pose and where RUA reported the jaws there.
REST_JOINTS = [-0.0037, -1.725, 1.577, 1.33, -1.554]
REST_TOOL = np.array([0.16, 0.001, 0.006])


def test_camera_rides_just_above_the_jaws_at_rest():
    position, _ = camera_model.camera_pose(REST_JOINTS)
    assert np.linalg.norm(position - REST_TOOL) < 0.12
    assert position[2] > REST_TOOL[2]


def test_rotation_is_a_proper_rotation():
    _, rotation = camera_model.camera_pose(REST_JOINTS)
    assert np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-9)
    assert np.linalg.det(rotation) == pytest.approx(1.0)


def test_camera_follows_shoulder_pan():
    straight, _ = camera_model.camera_pose(REST_JOINTS)
    left, _ = camera_model.camera_pose([np.pi / 2, *REST_JOINTS[1:]])
    right, _ = camera_model.camera_pose([-np.pi / 2, *REST_JOINTS[1:]])
    assert left[2] == pytest.approx(straight[2], abs=1e-4)
    assert right[2] == pytest.approx(straight[2], abs=1e-4)
    assert np.sign(left[1]) == -np.sign(right[1])
    assert abs(left[1]) == pytest.approx(abs(right[1]), abs=0.01)
    assert abs(left[1]) > 0.1


def test_nominal_lens_matches_the_sim_camera():
    lens = camera_model.nominal_lens((480, 640))
    assert lens.focal_px == pytest.approx(240 / np.tan(np.radians(37.5)))
    assert lens.flip == "none"
