"""Gemini 4 (gemini-4-hydrogen, thinking level low, JSON output). Reads GEMINI_API_KEY.

Every photo is from the wrist camera: the survey frame for detect(), a close-up from a hover for
point(). Points are [y, x], 0 to 1000 of the image; detector() turns them into pixels for scene_map.
"""

import json
import time
from dataclasses import dataclass
from functools import cache

import cv2
import numpy as np
from dotenv import load_dotenv

from common.scene_map import KIND_OF_LABEL, SceneMap, Sighting

MODEL = "gemini-4-hydrogen"
KINDS = {**KIND_OF_LABEL, "tongs": "tongs"}

DETECT_PROMPT = """This photo is from a camera on a robot arm's gripper, looking down at a table.
On the table: a plate of fruit (green grapes, orange melon cubes), a cup of upright fries,
a bowl of chips (Doritos), a bowl of white rice and a pair of tongs. The gripper's own two fingers may be in view
at the bottom, one with a spoon taped to it; ignore them and the spoon.

Point at every separate food item you can see, and at the tongs if they are visible.
Labels: "grape", "melon_cube", "fry", "chip", "rice", "tongs".
For a fry, point at its top end. For a chip, point at the middle of the chip. For the rice, point once at the
middle of the rice in its bowl.
Answer with a JSON list: [{"label": "<label>", "point": [y, x]}, ...] with y and x from 0 to 1000."""

CHIPS_PROMPT = """This photo is from a camera on a robot arm's gripper, looking down at a bowl of chips.
For each separate chip you can see clearly (up to 6), point at its three corners and then its middle.
Answer with JSON: {"chips": [[[y, x], [y, x], [y, x], [y, x]], ...]} with y and x from 0 to 1000,
one list of points per chip, or {"chips": []} if you see none."""

POINT_PROMPT = """This photo is from a camera on a robot arm's gripper, looking down at food.
Point at the {label} that is easiest to pick up from above: for a chip, choose one that leans up
off the pile, not one lying flat, and point at the middle of its highest part.
Answer with JSON: {{"point": [y, x]}} with y and x from 0 to 1000, or {{"point": null}} if there is none."""


SCOOP_PROMPT = """This photo is from a camera on a robot arm's gripper, looking down at a bowl of rice.
A spoon taped to the gripper will scoop from it. Point at the spot where the rice is piled deepest,
at least 2 cm from the bowl's wall. Answer with JSON: {"point": [y, x]} with y and x from 0 to 1000,
or {"point": null} if you see no rice."""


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
    if not all(isinstance(v, (int, float)) and 0 <= v <= 1000 for v in (y, x)):
        return None
    return int(y), int(x)


def parse_detections(raw: list) -> list[Detection]:
    """Gemini's detect answer as Detections, dropping unknown labels and malformed points."""
    detections = []
    for item in raw if isinstance(raw, list) else []:
        label = item.get("label") if isinstance(item, dict) else None
        point = _valid_point(item.get("point")) if isinstance(item, dict) else None
        if label in KINDS and point is not None:
            detections.append(Detection(label, KINDS[label], point))
    return detections


def parse_point(raw: dict) -> tuple[int, int] | None:
    return _valid_point(raw.get("point")) if isinstance(raw, dict) else None


def parse_chips(raw: dict) -> list[list[tuple[int, int]]]:
    """Gemini's chips answer as each chip's valid points, dropping anything malformed."""
    chips = raw.get("chips") if isinstance(raw, dict) else None
    if not isinstance(chips, list):
        return []
    parsed = []
    for chip in chips:
        if isinstance(chip, list):
            parsed.append([p for p in (_valid_point(point) for point in chip) if p is not None])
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


def scoop_spot(jpeg: bytes) -> tuple[int, int] | None:
    """Gemini's [y, x] point (0 to 1000) for where to scoop rice in a close-up, or None if there's no rice."""
    return parse_point(_ask(jpeg, SCOOP_PROMPT))


def chips(jpeg: bytes) -> list[list[tuple[int, int]]]:
    """Each clearly visible chip in a close-up as [y, x] points (0 to 1000): its corners, then middle."""
    return parse_chips(_ask(jpeg, CHIPS_PROMPT))


def detector(image: np.ndarray) -> list[Sighting]:
    """scene_map's Detector: a BGR wrist image in, Sightings in pixels out."""
    ok, jpeg = cv2.imencode(".jpg", image)
    if not ok:
        raise RuntimeError("Could not encode the wrist image")
    return to_sightings(detect(jpeg.tobytes()), image.shape[:2])


def plan(scene: SceneMap) -> Plan:
    raise NotImplementedError("common.gemini.plan")
