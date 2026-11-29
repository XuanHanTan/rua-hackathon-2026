import pytest

from common import gemini
from common.scene_map import Sighting


def test_parse_detections_keeps_known_labels_with_their_kind():
    raw = [
        {"label": "chip", "point": [500, 250]},
        {"label": "grape", "point": [100, 900]},
        {"label": "tongs", "point": [10, 20]},
        {"label": "spoon", "point": [1, 2]},
    ]
    assert gemini.parse_detections(raw) == [
        gemini.Detection("chip", "chip", (500, 250)),
        gemini.Detection("grape", "fruit", (100, 900)),
        gemini.Detection("tongs", "tongs", (10, 20)),
    ]


def test_parse_detections_skips_malformed_points():
    raw = [{"label": "chip"}, {"label": "chip", "point": [1]}, {"label": "chip", "point": [1200, 5]}]
    assert gemini.parse_detections(raw) == []


def test_points_become_pixels_of_the_image():
    # 0 to 1000 across each side of a 480 x 640 image.
    assert gemini.to_pixel((500, 250), (480, 640)) == pytest.approx((240.0, 160.0))
    assert gemini.to_pixel((1000, 1000), (480, 640)) == pytest.approx((480.0, 640.0))


def test_sightings_carry_label_kind_and_pixel():
    detections = [gemini.Detection("fry", "fry", (250, 500))]
    assert gemini.to_sightings(detections, (480, 640)) == [Sighting("fry", "fry", (120.0, 320.0))]


def test_parse_point_accepts_a_point_or_nothing():
    assert gemini.parse_point({"point": [400, 600]}) == (400, 600)
    assert gemini.parse_point({"point": None}) is None
    assert gemini.parse_point({}) is None
    assert gemini.parse_point({"point": [400, 6000]}) is None


def test_parse_leaning_chips_needs_an_edge_and_a_middle():
    raw = {"chips": [
        {"edge": [[100, 200], [120, 260]], "middle": [180, 230]},
        {"edge": [[1, 2]], "middle": [3, 4]},
        {"edge": [[5, 6], [7, 8]]},
        "junk",
    ]}
    assert gemini.parse_leaning_chips(raw) == [{"edge": [(100, 200), (120, 260)], "middle": (180, 230)}]
    assert gemini.parse_leaning_chips({}) == []


@pytest.mark.parametrize("label", [[], {}, True, 1, None])
def test_parse_detections_drops_non_string_labels(label):
    assert gemini.parse_detections([{"label": label, "point": [1, 2]}]) == []


@pytest.mark.parametrize("coordinate", [True, False, float("nan"), float("inf"), -float("inf")])
def test_parse_point_drops_invalid_numbers(coordinate):
    assert gemini.parse_point({"point": [coordinate, 20]}) is None


@pytest.mark.parametrize("offset", [True, "3", float("nan"), float("inf"), -float("inf"), 10 ** 400])
def test_will_catch_drops_invalid_offsets(monkeypatch, offset):
    monkeypatch.setattr(gemini, "_ask", lambda *args: {"move_left_cm": offset})
    assert gemini.will_catch(b"")["move_left_cm"] is None


def test_will_catch_preserves_finite_offset(monkeypatch):
    monkeypatch.setattr(gemini, "_ask", lambda *args: {"move_left_cm": -2.5})
    assert gemini.will_catch(b"")["move_left_cm"] == -2.5


def test_leaning_chips_caps_response_at_four():
    chip = {"edge": [[10, 20], [30, 40]], "middle": [20, 30]}
    assert len(gemini.parse_leaning_chips({"chips": [chip] * 10})) == 4
