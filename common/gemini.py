"""Gemini 4 (gemini-4-hydrogen, thinking level low, JSON output). Reads GEMINI_API_KEY."""

from dataclasses import dataclass

from common.scene_map import SceneMap

MODEL = "gemini-4-hydrogen"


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


def detect(jpeg: bytes) -> list[Detection]:
    raise NotImplementedError("common.gemini.detect")


def plan(scene: SceneMap) -> Plan:
    raise NotImplementedError("common.gemini.plan")


def point(jpeg: bytes, label: str) -> tuple[int, int] | None:
    """Gemini's [y, x] point (0 to 1000) for one food in a close-up, or None if it isn't visible."""
    raise NotImplementedError("common.gemini.point")
