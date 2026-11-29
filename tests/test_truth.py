import json
import time

import pytest

from common.scene_map import SceneMap, from_sim_truth
from sim import truth

STATE = {
    "bodies": {
        "grape_1": [0.19, 0.05, 0.021],
        "grape_2": [0.21, 0.07, 0.021],
        "melon_cube_1": [0.22, 0.045, 0.021],
        "fry_1": [0.141, -0.079, 0.037],
        "chip_1": [0.228, -0.05, 0.006],
        "tongs": [0.12, -0.15, 0.023],
    },
    "axes": {
        "grape_1": [0.0, 1.0, 0.0],
        "grape_2": [0.0, 0.0, 1.0],
        "melon_cube_1": [0.0, 0.0, 1.0],
        "fry_1": [0.0, 0.0, -1.0],
        "chip_1": [0.0, 0.0, 1.0],
        "tongs": [0.0, 0.0, 1.0],
    },
    "mouth": [0.042, 0.248, 0.255],
    "mouth_open": True,
    "bite_count": 2,
}


@pytest.fixture
def sim_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("HEBBIAN_SIM_DIR", str(tmp_path))
    (tmp_path / "sim_state.json").write_text(json.dumps({**STATE, "time": time.time()}))
    return tmp_path


def test_food_xyz_by_label(sim_dir):
    assert truth.food_xyz("grape") == [(0.19, 0.05, 0.021), (0.21, 0.07, 0.021)]
    assert truth.food_xyz("melon_cube") == [(0.22, 0.045, 0.021)]
    assert truth.food_xyz("tongs") == [(0.12, -0.15, 0.023)]


def test_top_xyz_is_the_top_of_each_item(sim_dir):
    assert truth.top_xyz("grape") == [pytest.approx((0.19, 0.05, 0.030)), pytest.approx((0.21, 0.07, 0.030))]
    assert truth.top_xyz("fry") == [pytest.approx((0.141, -0.079, 0.0695))]


def test_a_leaning_fry_tops_out_along_its_own_axis(sim_dir, monkeypatch):
    state = json.loads((sim_dir / "sim_state.json").read_text())
    state["axes"]["fry_1"] = [0.6, 0.0, 0.8]
    (sim_dir / "sim_state.json").write_text(json.dumps(state))
    assert truth.top_xyz("fry") == [pytest.approx((0.141 + 0.0195, -0.079, 0.037 + 0.026))]


def _tilt_chip(sim_dir, rotation):
    state = json.loads((sim_dir / "sim_state.json").read_text())
    state["rotations"] = {"chip_1": rotation}
    (sim_dir / "sim_state.json").write_text(json.dumps(state))


def test_a_flat_chip_tops_out_half_its_thickness_up(sim_dir):
    _tilt_chip(sim_dir, [1, 0, 0, 0, 1, 0, 0, 0, 1])
    assert truth.top_xyz("chip") == [pytest.approx((0.228, -0.05, 0.006 + 0.0015))]


def test_a_tilted_chip_tops_out_at_its_highest_corner(sim_dir):
    # Turned 90 degrees about world X: the corner on the body's +Y axis now points straight up.
    # Both faces' copies of that corner are equally high, so the top is midway between them.
    _tilt_chip(sim_dir, [1, 0, 0, 0, 0, -1, 0, 1, 0])
    assert truth.top_xyz("chip") == [pytest.approx((0.228, -0.05, 0.006 + 0.026))]


def test_chip_rotation_falls_back_to_flat_when_missing(sim_dir):
    assert truth.top_xyz("chip") == [pytest.approx((0.228, -0.05, 0.006 + 0.0015))]


def test_face_and_keys(sim_dir):
    assert truth.face_xyz() == (0.042, 0.248, 0.255)
    assert truth.mouth_open() is True
    assert truth.bite_count() == 2


def test_unknown_label_is_rejected(sim_dir):
    with pytest.raises(ValueError):
        truth.food_xyz("banana")


def test_stale_state_is_rejected(sim_dir):
    (sim_dir / "sim_state.json").write_text(json.dumps({**STATE, "time": time.time() - 10}))
    with pytest.raises(RuntimeError, match="stale"):
        truth.bodies()


def test_missing_state_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setenv("HEBBIAN_SIM_DIR", str(tmp_path))
    with pytest.raises(RuntimeError, match="start.sh"):
        truth.bodies()


def test_scene_map_from_truth(sim_dir):
    scene = from_sim_truth()
    assert [(f.label, f.kind) for f in scene.foods] == [
        ("grape", "fruit"),
        ("grape", "fruit"),
        ("melon_cube", "fruit"),
        ("fry", "fry"),
        ("chip", "chip"),
    ]
    assert len({f.id for f in scene.foods}) == 5
    assert scene.fixed == {"mouth": (0.042, 0.248, 0.255), "tongs": pytest.approx((0.12, -0.15, 0.026))}
    assert [f.label for f in scene.of_kind("fruit")] == ["grape", "grape", "melon_cube"]
    assert scene.foods[0].xyz == pytest.approx((0.19, 0.05, 0.030))  # tops, like scan()


def test_scene_map_json_round_trip(sim_dir):
    scene = from_sim_truth()
    assert SceneMap.from_json(scene.to_json()) == scene


RICE = {"surface": [0.27, 0.14, 0.026], "in_spoon": 7, "spilled": 1, "count": 200}


@pytest.fixture
def rice_sim(sim_dir):
    (sim_dir / "sim_state.json").write_text(json.dumps({**STATE, "rice": RICE, "time": time.time()}))
    return sim_dir


def test_rice_is_one_item_at_the_pile_top(rice_sim):
    assert truth.has_rice()
    assert truth.food_xyz("rice") == [(0.27, 0.14, 0.026)]
    assert truth.top_xyz("rice") == [(0.27, 0.14, 0.026)]
    assert truth.rice_surface() == (0.27, 0.14, 0.026)
    assert truth.grains_in_spoon() == 7
    assert truth.grains_spilled() == 1


def test_no_rice_without_the_rice_option(sim_dir):
    assert not truth.has_rice()
    assert truth.food_xyz("rice") == []
    with pytest.raises(RuntimeError, match="--rice"):
        truth.grains_in_spoon()


def test_scene_map_from_truth_includes_rice_only_when_present(sim_dir, rice_sim):
    rice = [f for f in from_sim_truth().foods if f.kind == "rice"]
    assert [(f.label, f.xyz) for f in rice] == [("rice", (0.27, 0.14, 0.026))]
