"""Gemini 4 (gemini-4-carbon, thinking level low, JSON output). Reads GEMINI_API_KEY.

Every photo is from the wrist camera: the survey frame for detect(), a close-up from a hover for
point(). Points are [y, x], 0 to 1000 of the image; detector() turns them into pixels for scene_map.
"""

import json
import math
import time
from dataclasses import dataclass
from functools import cache

import cv2
import numpy as np
from dotenv import load_dotenv

from common.scene_map import KIND_OF_LABEL, SceneMap, Sighting

MODEL = "gemini-4-carbon"
KINDS = {**KIND_OF_LABEL, "tongs": "tongs"}

DETECT_PROMPT = """This photo is from a camera on a robot arm's gripper, looking down at a table.
On the table: a plate of fruit (green grapes, orange melon cubes), a cup of upright fries,
a bowl of chips (Doritos) and a pair of tongs. The gripper's own two fingers may be in view at the bottom; ignore them.

Point at every separate food item you can see, and at the tongs if they are visible.
Labels: "grape", "melon_cube", "fry", "chip", "tongs".
For a fry, point at its top end. For a chip, point at the middle of the chip.
Answer with a JSON list: [{"label": "<label>", "point": [y, x]}, ...] with y and x from 0 to 1000."""

LEANING_PROMPT = """This photo is from a camera on a robot arm's gripper, looking at a plate of chips (Doritos).
The gripper's own two white fingers may be in view at the bottom; ignore them.
Find up to 4 chips that lean up off the pile (not ones lying flat), easiest to grab first. For each,
point at the two ends of its highest, raised edge and at the middle of the chip.
Answer with JSON: {"chips": [{"edge": [[y, x], [y, x]], "middle": [y, x]}, ...]} with y and x from 0
to 1000, or {"chips": []} if none lean."""

SCOOP_PROMPT = """This photo is from a camera on a robot arm's gripper, looking at a plate of chips (Doritos).
The gripper's two white fingers are closed together at the bottom of the photo.
The robot will slide a finger under the edge of one chip, coming from the side nearest the camera.
1. Choose a chip on top of the pile whose edge nearest the camera sticks out over the chips or plate
   below it, and point at the middle of that edge.
2. Point at the very tip of the gripper's closed fingers.
Answer with JSON: {"edge": [y, x], "tip": [y, x]} with y and x from 0 to 1000; use null for "edge"
if there is no such chip and for "tip" if the fingertips aren't visible."""

CATCH_PROMPT = """This photo is from a camera on a robot arm's gripper. The gripper's two white fingers are
closed at the bottom of the photo, pointing away from the camera, a few cm short of some food ({label}).
Next the gripper will open, move straight ahead along its fingers by about 5 cm, then close. The lower
finger is meant to slide under or beside one {label} so it ends up pinched between the fingers.
Will it catch a {label} that way? Aim for the biggest, densest pile of {label}s you can see: closing
on a heap catches one far more often than going for a single one. Point at the very tip of the closed
fingers, and at the spot in that pile it should grab. If it won't catch, estimate how many centimetres the
gripper should shift sideways to line up with that spot: positive to the left as seen in this photo,
negative to the right.
Answer with JSON: {{"will_catch": true or false, "move_left_cm": number, "tip": [y, x], "edge": [y, x],
"why": "a few words"}}, y and x from 0 to 1000; null for anything you can't see."""

HOLDING_PROMPT = """This photo is from a camera on a robot arm's gripper; its two white fingers are at the bottom.
Is a {label} held between the gripper's fingers right now?
Answer with JSON: {{"holding": true or false}}."""

POINT_PROMPT = """This photo is from a camera on a robot arm's gripper, looking down at food.
Point at the {label} that is easiest to pick up from above: for a chip, choose one that leans up
off the pile, not one lying flat, and point at the middle of its highest part.
Answer with JSON: {{"point": [y, x]}} with y and x from 0 to 1000, or {{"point": null}} if there is none."""


@dataclass
class Detection:
    label: str
    kind: str  # "fruit", "fry", "chip" or "tongs"
    point: tuple[int, int]  # [y, x], 0 to 1000 of the image


@dataclass
class Plan:
    offer_order: list[int]  # food ids
    lines: dict[int, str]  # food id -> short offer line
    greeting: str


def _valid_point(point) -> tuple[int, int] | None:
    if not isinstance(point, (list, tuple)) or len(point) != 2:
        return None
    y, x = point
    if not all(type(v) in (int, float) and 0 <= v <= 1000 for v in (y, x)):
        return None
    return int(y), int(x)


def parse_detections(raw: list) -> list[Detection]:
    """Gemini's detect answer as Detections, dropping unknown labels and malformed points."""
    detections = []
    for item in raw if isinstance(raw, list) else []:
        label = item.get("label") if isinstance(item, dict) else None
        point = _valid_point(item.get("point")) if isinstance(item, dict) else None
        if isinstance(label, str) and label in KINDS and point is not None:
            detections.append(Detection(label, KINDS[label], point))
    return detections


def parse_point(raw: dict) -> tuple[int, int] | None:
    return _valid_point(raw.get("point")) if isinstance(raw, dict) else None


def parse_leaning_chips(raw: dict) -> list[dict]:
    """Gemini's leaning-chips answer: each chip's raised edge (two points) and middle, malformed ones dropped."""
    chips = raw.get("chips") if isinstance(raw, dict) else None
    parsed = []
    for chip in chips if isinstance(chips, list) else []:
        if not isinstance(chip, dict) or not isinstance(chip.get("edge"), list) or len(chip["edge"]) != 2:
            continue
        edge = [_valid_point(p) for p in chip["edge"]]
        middle = _valid_point(chip.get("middle"))
        if None not in edge and middle is not None:
            parsed.append({"edge": edge, "middle": middle})
            if len(parsed) == 4:
                break
    return parsed


def to_pixel(point: tuple[int, int], size: tuple[int, int]) -> tuple[float, float]:
    """A [y, x] 0-1000 point as a (y, x) pixel of an image of this (height, width)."""
    return point[0] / 1000 * size[0], point[1] / 1000 * size[1]


def to_sightings(detections: list[Detection], size: tuple[int, int]) -> list[Sighting]:
    return [Sighting(d.label, d.kind, to_pixel(d.point, size)) for d in detections]


@cache
def _client():
    from google import genai  # noqa: PLC0415  slow import, only when Gemini is used

    load_dotenv()
    return genai.Client()


def _ask(jpeg: bytes, prompt: str):
    """One image and a prompt in, parsed JSON out. Prints the latency."""
    from google.genai import types  # noqa: PLC0415

    started = time.monotonic()
    response = _client().models.generate_content(
        model=MODEL,
        contents=[types.Part.from_bytes(data=jpeg, mime_type="image/jpeg"), prompt],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW),
        ),
    )
    print(f"gemini: {time.monotonic() - started:.1f} s")
    return json.loads(response.text)


def detect(jpeg: bytes) -> list[Detection]:
    return parse_detections(_ask(jpeg, DETECT_PROMPT))


def point(jpeg: bytes, label: str) -> tuple[int, int] | None:
    """Gemini's [y, x] point (0 to 1000) for one food in a close-up, or None if it isn't visible."""
    return parse_point(_ask(jpeg, POINT_PROMPT.format(label=label.replace("_", " "))))


def leaning_chips(jpeg: bytes) -> list[dict]:
    """Up to 4 leaning chips in a close-up, each {"edge": [two [y, x]], "middle": [y, x]}, 0 to 1000."""
    return parse_leaning_chips(_ask(jpeg, LEANING_PROMPT))


def scoop_marks(jpeg: bytes) -> tuple[tuple[int, int] | None, tuple[int, int] | None]:
    """Gemini's [y, x] points (0 to 1000): the overhanging near edge of a chip to slide under, and the
    tip of the gripper's closed fingers. Either is None if Gemini can't find it."""
    raw = _ask(jpeg, SCOOP_PROMPT)
    if not isinstance(raw, dict):
        return None, None
    return _valid_point(raw.get("edge")), _valid_point(raw.get("tip"))


def will_catch(jpeg: bytes, label: str = "chip") -> dict:
    """Gemini's judgement from a close-up: {"will_catch": bool, "tip": [y, x] or None, "edge": [y, x] or
    None, "why": str}, points 0 to 1000."""
    raw = _ask(jpeg, CATCH_PROMPT.format(label=label.replace("_", " ")))
    raw = raw if isinstance(raw, dict) else {}
    shift = raw.get("move_left_cm")
    # JSON booleans, non-finite floats and unrepresentable integers are not offsets.
    try:
        shift = float(shift) if type(shift) in (int, float) else None
    except OverflowError:
        shift = None
    if shift is not None and not math.isfinite(shift):
        shift = None
    return {
        "will_catch": raw.get("will_catch") is True,
        "tip": _valid_point(raw.get("tip")),
        "edge": _valid_point(raw.get("edge")),
        "move_left_cm": shift,
        "why": str(raw.get("why", "")),
    }


def holding(jpeg: bytes, label: str = "chip") -> bool:
    """Gemini's yes or no: is this food held between the gripper's fingers in this wrist photo?"""
    raw = _ask(jpeg, HOLDING_PROMPT.format(label=label.replace("_", " ")))
    return isinstance(raw, dict) and raw.get("holding") is True


def detector(image: np.ndarray) -> list[Sighting]:
    """scene_map's Detector: a BGR wrist image in, Sightings in pixels out."""
    ok, jpeg = cv2.imencode(".jpg", image)
    if not ok:
        raise RuntimeError("Could not encode the wrist image")
    return to_sightings(detect(jpeg.tobytes()), image.shape[:2])


def plan(scene: SceneMap) -> Plan:
    raise NotImplementedError("common.gemini.plan")
