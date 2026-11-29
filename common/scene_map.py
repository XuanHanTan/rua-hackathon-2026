"""The scene map: every food and fixed thing with its position in metres."""

import json
from dataclasses import asdict, dataclass, field

from common.poses import Vec3

KIND_OF_LABEL = {"grape": "fruit", "melon_cube": "fruit", "fry": "fry", "chip": "chip"}


@dataclass
class Food:
    id: int
    label: str
    kind: str  # "fruit", "fry" or "chip"
    xyz: Vec3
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
        for xyz in truth.food_xyz(label):
            foods.append(Food(id=len(foods) + 1, label=label, kind=kind, xyz=xyz))
    fixed = {"mouth": truth.face_xyz()}
    tongs = truth.food_xyz("tongs")
    if tongs:
        fixed["tongs"] = tongs[0]
    return SceneMap(foods=foods, fixed=fixed, survey={"source": "sim_truth"})


async def scan(ctx) -> SceneMap:
    """Survey the table with the wrist camera and return the scene map (spec: The scene map)."""
    raise NotImplementedError("common.scene_map.scan")


async def refine(ctx, food: Food) -> Vec3:
    """From HOVER above the food, look close-up and return its corrected XYZ."""
    raise NotImplementedError("common.scene_map.refine")
