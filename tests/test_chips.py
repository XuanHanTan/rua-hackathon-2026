import math

import numpy as np
import pytest

from skills import chips


def _normal(tilt_degrees: float, facing_degrees: float) -> tuple[float, float, float]:
    t, f = math.radians(tilt_degrees), math.radians(facing_degrees)
    return (math.sin(t) * math.cos(f), math.sin(t) * math.sin(f), math.cos(t))


def test_pinch_points_the_fixed_finger_where_the_upper_face_looks():
    pinch = chips.pinch((0.24, -0.05, 0.04), _normal(45, 90), depth=0.005)
    assert pinch.jaw_yaw == pytest.approx(math.pi / 2)


def test_pinch_puts_the_fingertips_beside_the_chip_below_its_edge():
    pinch = chips.pinch((0.24, -0.05, 0.04), _normal(45, 90), depth=0.005)
    # At 45 degrees the chip face is 5 mm out at 5 mm down; the tool point sits 2 mm short of it so the
    # fixed finger's face (5 mm along +X) clears the chip by 3 mm.
    along = 0.005 + chips.FINGER_CLEARANCE - chips.FIXED_FINGER_FACE
    assert pinch.xyz == pytest.approx((0.24, -0.05 + along, 0.035))


def test_pinch_accepts_a_normal_pointing_down():
    up = chips.pinch((0.24, -0.05, 0.04), _normal(50, 200), depth=0.005)
    down = chips.pinch((0.24, -0.05, 0.04), tuple(-v for v in _normal(50, 200)), depth=0.005)
    assert down.xyz == pytest.approx(up.xyz)
    assert down.rotation == pytest.approx(up.rotation)


def test_pinch_yaw_is_in_the_planner_range():
    pinch = chips.pinch((0.24, -0.05, 0.04), _normal(45, -90), depth=0.005)
    assert pinch.jaw_yaw == pytest.approx(3 * math.pi / 2)


def test_a_flat_chip_cannot_be_pinched():
    with pytest.raises(ValueError):
        chips.pinch((0.24, -0.05, 0.01), _normal(5, 0), depth=0.005)


def test_rank_chips_skips_flat_chips_and_chips_outside_the_pile():
    near = (0.24, -0.05, 0.02)
    leaning = ((0.24, -0.05, 0.03), _normal(40, 0))
    flat = ((0.24, -0.05, 0.05), _normal(5, 0))
    far = ((0.10, 0.10, 0.06), _normal(40, 0))
    assert chips.rank_chips([flat, far, leaning], near) == [leaning]


def test_rank_chips_prefers_high_corners_near_the_food_point():
    near = (0.24, -0.05, 0.02)
    low_centre = ((0.24, -0.05, 0.030), _normal(40, 0))
    high_centre = ((0.245, -0.05, 0.040), _normal(40, 0))
    high_edge = ((0.285, -0.05, 0.042), _normal(40, 0))  # 4.5 cm out costs 13.5 mm
    assert chips.rank_chips([low_centre, high_edge, high_centre], near) == [high_centre, low_centre, high_edge]


def test_guessed_normals_face_the_arm_base_first_then_sideways():
    normals = chips.guessed_normals((0.24, 0.0, 0.03))
    assert [round(math.degrees(math.atan2(n[1], n[0]))) % 360 for n in normals] == [180, 90, 270]
    for n in normals:
        assert math.degrees(chips.tilt_of(n)) == pytest.approx(math.degrees(chips.ASSUMED_TILT))
        assert math.hypot(*n) == pytest.approx(1.0)


def test_lifted_spots_any_chip_whose_top_rose():
    before = {"chip_1": (0.2, 0.0, 0.03), "chip_2": (0.2, 0.0, 0.02)}
    assert chips.lifted(before, {"chip_1": (0.2, 0.0, 0.03), "chip_2": (0.15, 0.06, 0.12)}) == ["chip_2"]
    assert chips.lifted(before, before) == []


def test_closing_opening_leaves_the_gap_asked_for():
    # Measured from the finger meshes with the recalibrated jaw (-0.124 to 1.948 rad).
    assert chips.opening_for_gap(-0.0003) == pytest.approx(0.0, abs=1e-3)
    assert chips.opening_for_gap(0.0097) == pytest.approx(0.06, abs=3e-3)


def test_pinch_opening_leaves_about_four_centimetres():
    gap = chips.TIP_GAP_AT_CLOSED + chips.TIP_GAP_PER_OPENING * chips.PINCH_OPENING
    assert 0.035 < gap < 0.05


def test_jaws_stopped_on_a_chip_are_not_blocked():
    assert not chips.jaws_blocked(chips.opening_for_gap(0.003))
    assert chips.jaws_blocked(chips.opening_for_gap(0.015))


def test_lens_comes_from_the_scan_when_there_is_one():
    from common.geometry import Lens

    assert chips.lens_from_survey({"focal_px": 300.0, "flip": "rot180"}, (480, 640)) == Lens(300.0, (480, 640), "rot180")
    assert chips.lens_from_survey({"source": "sim_truth"}, (480, 640)) is None


CORNERS = [(0.25, -0.08, 0.01), (0.25, -0.03, 0.01), (0.215, -0.055, 0.045)]
MIDDLE = (0.2383, -0.055, 0.0217)


def test_a_measured_chip_gives_its_top_and_upward_normal():
    top, normal = chips.chip_from_points(CORNERS, MIDDLE)
    assert top == (0.215, -0.055, 0.045)
    assert normal == pytest.approx((math.sqrt(0.5), 0.0, math.sqrt(0.5)), abs=0.01)


def test_a_middle_off_the_corners_plane_means_points_on_different_chips():
    assert chips.chip_from_points(CORNERS, (0.2383, -0.055, 0.03)) is None


def test_corners_too_close_or_far_apart_are_not_one_dorito():
    small = [(0.25, -0.06, 0.01), (0.25, -0.05, 0.01), (0.245, -0.055, 0.015)]
    assert chips.chip_from_points(small, (0.2483, -0.055, 0.0117)) is None


def test_a_chip_whose_underside_faces_the_nearby_wall_is_skipped():
    centre = (0.24, -0.05)
    # Near the +X wall, upper face looking back toward the centre (-X): the moving finger would come
    # in from the wall side.
    by_wall = ((0.28, -0.05, 0.03), _normal(45, 180))
    assert chips.finger_toward_wall(by_wall, centre)
    # Same spot, upper face looking at the wall: the moving finger comes in from the bowl's middle.
    facing_wall = ((0.28, -0.05, 0.03), _normal(45, 0))
    assert not chips.finger_toward_wall(facing_wall, centre)
    # In the middle of the bowl there's room either way.
    middle = ((0.245, -0.05, 0.03), _normal(45, 180))
    assert not chips.finger_toward_wall(middle, centre)


def test_a_tilted_approach_leans_along_the_reach():
    a = chips.approach_for(math.radians(30), (0.24, 0.0, 0.02))
    assert a == pytest.approx((0.5, 0.0, -math.sqrt(3) / 2))
    back = chips.approach_for(math.radians(-30), (0.0, 0.24, 0.02))
    assert back == pytest.approx((0.0, -0.5, -math.sqrt(3) / 2))


def test_a_tilted_pinch_closes_across_the_face_and_square_to_the_approach():
    top, normal = (0.24, 0.0, 0.04), _normal(45, 180)  # upper face looks back toward the base
    approach = chips.approach_for(math.radians(-30), top)  # so come in leaning back toward the base
    grip = chips.pinch(top, normal, 0.008, approach)
    x, y, z = (grip.rotation[:, i] for i in range(3))
    assert z == pytest.approx(approach)
    assert float(x @ z) == pytest.approx(0.0, abs=1e-9)
    assert float(x @ np.asarray(normal)) > 0.9  # closing nearly along the face normal
    assert np.cross(x, y) == pytest.approx(z)


def test_straight_down_matches_the_vertical_pinch():
    top, normal = (0.24, -0.05, 0.04), _normal(45, 90)
    grip = chips.pinch(top, normal, 0.005, (0.0, 0.0, -1.0))
    assert grip.xyz == chips.pinch(top, normal, 0.005).xyz
    assert grip.jaw_yaw == pytest.approx(math.pi / 2)


def test_an_approach_along_the_face_normal_cannot_pinch():
    normal = _normal(45, 0)
    assert chips.pinch((0.24, -0.05, 0.04), normal, 0.005, tuple(-v for v in normal)) is None


def test_quaternions_are_x_y_z_w_like_the_station():
    # From the real arm's enable reply: this quaternion's tool Z was the reported approach.
    rotation = chips.rotation_of((-0.473, 0.7092, -0.4307, 0.2964))
    assert rotation[:, 2] == pytest.approx((0.8278, -0.3304, -0.4533), abs=2e-3)
    assert chips.rotation_of(chips.quaternion_of(rotation)) == pytest.approx(rotation, abs=1e-9)
