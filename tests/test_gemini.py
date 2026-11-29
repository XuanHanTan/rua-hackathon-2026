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


def test_parse_chips_keeps_valid_points_of_each_chip():
    raw = {"chips": [[[1, 2], [3, 4], [5, 6000], [7, 8]], [[9, 10]], "junk"]}
    assert gemini.parse_chips(raw) == [[(1, 2), (3, 4), (7, 8)], [(9, 10)]]
    assert gemini.parse_chips({"chips": None}) == []
    assert gemini.parse_chips({}) == []
