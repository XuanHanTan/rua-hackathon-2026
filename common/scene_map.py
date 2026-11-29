"""The scene map: every food and fixed thing with its position in metres."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING

import cv2
import numpy as np

from common.poses import DEFAULT_HEIGHT, Vec3

if TYPE_CHECKING:
    from common.camera_model import Frame
    from common.ctx import Ctx
    from common.geometry import Lens
    from common.startup import Calibration

KIND_OF_LABEL = {"grape": "fruit", "melon_cube": "fruit", "fry": "fry", "chip": "chip", "rice": "rice"}
PATCH_HALF = 12  # template half-size in pixels
SEARCH_RADIUS = 40  # how far from its predicted spot a match may be, in pixels
MIN_MATCH_SCORE = 0.6
MAX_RESIDUAL = 0.005  # metres between the triangulated rays


@dataclass
class Food:
    id: int
    label: str
    kind: str  # "fruit", "fry", "chip" or "rice"
    xyz: Vec3  # a point on the item between its centre and its top, as the camera measures it
    pixel: tuple[int, int] | None = None  # [y, x] in the survey image, when it came from a scan


@dataclass
class SceneMap:
    foods: list[Food]
    fixed: dict[str, Vec3] = field(default_factory=dict)
    survey: dict = field(default_factory=dict)

    def of_kind(self, kind: str) -> list[Food]:
        return [food for food in self.foods if food.kind == kind]

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, text: str) -> "SceneMap":
        raw = json.loads(text)
        foods = [
            Food(
                id=f["id"],
                label=f["label"],
                kind=f["kind"],
                xyz=tuple(f["xyz"]),
                pixel=tuple(f["pixel"]) if f["pixel"] is not None else None,
            )
            for f in raw["foods"]
        ]
        fixed = {name: tuple(xyz) for name, xyz in raw["fixed"].items()}
        return cls(foods=foods, fixed=fixed, survey=raw["survey"])


def from_sim_truth() -> SceneMap:
    """The exact scene from the running sim. Stands in for scan() until the camera code exists."""
    from sim import truth

    foods = []
    for label, kind in KIND_OF_LABEL.items():
        for xyz in truth.top_xyz(label):
            foods.append(Food(id=len(foods) + 1, label=label, kind=kind, xyz=xyz))
    fixed = {"mouth": truth.face_xyz()}
    tongs = truth.top_xyz("tongs")
    if tongs:
        fixed["tongs"] = tongs[0]
    return SceneMap(foods=foods, fixed=fixed, survey={"source": "sim_truth"})


@dataclass
class Sighting:
    """Something a detector (Gemini, or a colour detector in the sim) saw in an image."""

    label: str
    kind: str  # "fruit", "fry", "chip", "rice" or "tongs"
    pixel: tuple[float, float]  # (y, x) in the image


Detector = Callable[[np.ndarray], list[Sighting]]


def _best_match(image: np.ndarray, template: np.ndarray, near: tuple[float, float]) -> tuple[tuple[float, float], float]:
    """Where `template` best matches `image` within SEARCH_RADIUS of `near`, and the match score."""
    half = template.shape[0] // 2
    top = max(int(near[0]) - SEARCH_RADIUS - half, 0)
    left = max(int(near[1]) - SEARCH_RADIUS - half, 0)
    window = image[top : int(near[0]) + SEARCH_RADIUS + half + 1, left : int(near[1]) + SEARCH_RADIUS + half + 1]
    if window.shape[0] < template.shape[0] or window.shape[1] < template.shape[1]:
        return near, 0.0
    scores = cv2.matchTemplate(window, template, cv2.TM_CCOEFF_NORMED)
    _, score, _, (x, y) = cv2.minMaxLoc(scores)
    return (top + y + half, left + x + half), float(score)


def locate(sighting: Sighting, frames: list[Frame], lens: Lens) -> tuple[Vec3, bool]:
    """A sighting's XYZ, triangulated across the frames; falls back to its kind's default height.

    Returns the position and whether it was measured (True) or assumed (False).
    """
    from common.geometry import project, ray_to_height, triangulate  # noqa: PLC0415

    first = frames[0]
    ray = first.ray(sighting.pixel, lens)
    guess = ray_to_height(first.position, ray, DEFAULT_HEIGHT[sighting.kind])
    y, x = (int(round(v)) for v in sighting.pixel)
    template = first.image[y - PATCH_HALF : y + PATCH_HALF + 1, x - PATCH_HALF : x + PATCH_HALF + 1]
    if guess is None or template.shape[:2] != (2 * PATCH_HALF + 1, 2 * PATCH_HALF + 1):
        return guess, False
    origins, directions = [first.position], [ray]
    for frame in frames[1:]:
        predicted = project(guess, frame.position, frame.rotation, lens)
        if predicted is None:
            continue
        pixel, score = _best_match(frame.image, template, predicted)
        if score >= MIN_MATCH_SCORE:
            origins.append(frame.position)
            directions.append(frame.ray(pixel, lens))
    if len(origins) >= 2:
        point, residual = triangulate(origins, directions)
        if residual <= MAX_RESIDUAL and -0.01 < point[2] < 0.2:
            return tuple(float(v) for v in point), True
    return guess, False


async def scan(ctx: Ctx, calibration: Calibration, detect: Detector) -> SceneMap:
    """Survey the table with the wrist camera and return the scene map (spec: The scene map)."""
    from common.startup import SURVEY_STEPS, views  # noqa: PLC0415

    frames = await views(ctx, calibration.survey, SURVEY_STEPS)
    foods, fixed, assumed = [], {}, []
    for sighting in detect(frames[0].image):
        xyz, measured = locate(sighting, frames, calibration.lens)
        if xyz is None:
            continue
        if sighting.kind == "tongs":
            fixed["tongs"] = xyz
            continue
        food = Food(id=len(foods) + 1, label=sighting.label, kind=sighting.kind, xyz=xyz, pixel=sighting.pixel)
        foods.append(food)
        if not measured:
            assumed.append(food.id)
    if calibration.mouth is not None:
        fixed["mouth"] = calibration.mouth
    fixed["face_approach"] = calibration.face_approach.xyz
    survey = {
        "focal_px": calibration.lens.focal_px,
        "flip": calibration.lens.flip,
        "lens_error_px": calibration.lens_error_px,
        "height_assumed_for": assumed,
    }
    return SceneMap(foods=foods, fixed=fixed, survey=survey)


async def refine(ctx: Ctx, calibration: Calibration, food: Food, detect: Detector) -> Vec3:
    """From above the food, look again and return its corrected XYZ (same height, new X and Y)."""
    from common.camera_model import capture  # noqa: PLC0415
    from common.geometry import project, ray_to_height  # noqa: PLC0415

    frame = await capture(ctx)
    expected = project(food.xyz, frame.position, frame.rotation, calibration.lens)
    same = [s for s in detect(frame.image) if s.label == food.label]
    if expected is None or not same:
        return food.xyz
    nearest = min(same, key=lambda s: np.hypot(s.pixel[0] - expected[0], s.pixel[1] - expected[1]))
    corrected = ray_to_height(frame.position, frame.ray(nearest.pixel, calibration.lens), food.xyz[2])
    return corrected if corrected is not None else food.xyz
