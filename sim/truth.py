"""Exact positions from the running MuJoCo scene, for testing parts before the camera code exists.

Reads the JSON the simulator writes every 0.1 s. Standard library only, so any part can import it.
"""

import json
import os
import time
from pathlib import Path

Vec3 = tuple[float, float, float]

LABELS = ("grape", "melon_cube", "fry", "chip", "tongs", "rice")
# Half the height of each item in sim/food_scene.xml, from its centre to its top.
HALF_HEIGHT = {"grape": 0.009, "melon_cube": 0.009, "fry": 0.0325, "chip": 0.0015, "tongs": 0.003}
# A chip is a Dorito: a flat equilateral triangle (the "dorito" mesh in sim/food_scene.xml), corners
# CHIP_CIRCUMRADIUS from its centre in the body's XY plane, HALF_HEIGHT["chip"] either side of it.
CHIP_CIRCUMRADIUS = 0.026
CHIP_CORNERS = ((0.0, 1.0), (-0.8660254, -0.5), (0.8660254, -0.5))
STALE_SECONDS = 2.0


def state_path() -> Path:
    return Path(os.environ.get("HEBBIAN_SIM_DIR", "/tmp/hebbian-station")) / "sim_state.json"


def read_state() -> dict:
    path = state_path()
    if not path.is_file():
        raise RuntimeError(f"{path} is missing. Start the sim with sim/start.sh first.")
    state = json.loads(path.read_text())
    if time.time() - state["time"] > STALE_SECONDS:
        raise RuntimeError(f"{path} is stale. Is the sim still running?")
    return state


def bodies() -> dict[str, Vec3]:
    return {name: tuple(xyz) for name, xyz in read_state()["bodies"].items()}


def label_of(body_name: str) -> str:
    return body_name if body_name == "tongs" else body_name.rsplit("_", 1)[0]


def food_xyz(label: str) -> list[Vec3]:
    """Centre of every body with this label, e.g. food_xyz("grape"), sorted by body name.

    Rice (sim/start.sh --rice) is one item, the pile's top over the bowl's middle; none without --rice.
    """
    if label not in LABELS:
        raise ValueError(f"Unknown label {label!r}; choose from {LABELS}")
    if label == "rice":
        return _rice_top()
    return [xyz for name, xyz in sorted(bodies().items()) if label_of(name) == label]


# Items whose top follows their own axis (a leaning fry's tip); the rest are raised straight up.
ALONG_AXIS = {"fry"}


def _chip_top(centre: Vec3, rotation: list[float] | None) -> Vec3:
    """The highest point of a chip: the middle of its highest corners (its top face when flat)."""
    rows = [rotation[0:3], rotation[3:6], rotation[6:9]] if rotation else [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    corners = [
        (CHIP_CIRCUMRADIUS * cx, CHIP_CIRCUMRADIUS * cy, side * HALF_HEIGHT["chip"])
        for cx, cy in CHIP_CORNERS
        for side in (-1, 1)
    ]
    world = [tuple(c + sum(r * v for r, v in zip(row, local)) for c, row in zip(centre, rows)) for local in corners]
    highest = max(p[2] for p in world)
    top = [p for p in world if p[2] > highest - 1e-6]
    return tuple(sum(p[i] for p in top) / len(top) for i in range(3))


def top_xyz(label: str) -> list[Vec3]:
    """Top of every body with this label, sorted by body name: its centre plus half its height, or
    for a chip its highest corner."""
    if label == "rice":
        return _rice_top()
    state = read_state()
    tops = []
    for name, centre in sorted(state["bodies"].items()):
        if label_of(name) != label:
            continue
        if label == "chip":
            tops.append(_chip_top(tuple(centre), state.get("rotations", {}).get(name)))
            continue
        axis = state["axes"][name] if label in ALONG_AXIS else (0.0, 0.0, 1.0)
        if axis[2] < 0:
            axis = [-v for v in axis]
        tops.append(tuple(c + HALF_HEIGHT[label] * a for c, a in zip(centre, axis, strict=True)))
    return tops


def face_xyz() -> Vec3:
    """The mouth of the sim's head."""
    return tuple(read_state()["mouth"])


def mouth_open() -> bool:
    """Toggled by the space bar in the live sim window."""
    return bool(read_state()["mouth_open"])


def bite_count() -> int:
    """Goes up by one each time B is pressed in the live sim window."""
    return int(read_state()["bite_count"])


def _rice() -> dict | None:
    return read_state().get("rice")


def _rice_top() -> list[Vec3]:
    rice = _rice()
    return [tuple(rice["surface"])] if rice else []


def has_rice() -> bool:
    """True when the sim was started with --rice (a spoon on the fixed finger and a bowl of rice)."""
    return _rice() is not None


def _require_rice() -> dict:
    rice = _rice()
    if rice is None:
        raise RuntimeError("The sim has no rice. Start it with sim/start.sh --rice.")
    return rice


def rice_surface() -> Vec3:
    """The rice pile's top over the bowl's middle."""
    return tuple(_require_rice()["surface"])


def grains_in_spoon() -> int:
    """Rice grains (clumps) sitting in the spoon's bowl right now."""
    return int(_require_rice()["in_spoon"])


def grains_spilled() -> int:
    """Rice grains that have left the bowl, on the table or anywhere else."""
    return int(_require_rice()["spilled"])
