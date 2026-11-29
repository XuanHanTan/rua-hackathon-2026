"""Colour detectors for the sim's food and face. They stand in for Gemini and MediaPipe when
checking the camera code against sim/truth.py; they only know the sim scene's flat colours."""

import cv2
import numpy as np

from common.scene_map import Sighting

# OpenCV HSV: hue 0-180. Saturation floors sit above the brown table's (115 to 140).
GRAPE = ((40, 120, 60), (70, 255, 255))
ORANGE = ((8, 150, 120), (17, 255, 255))  # melon cube sides; their lit tops look yellow
YELLOW = ((18, 130, 60), (32, 255, 255))
CUP_RED = (((0, 150, 80), (6, 255, 255)), ((170, 150, 80), (180, 255, 255)))
BOWL_BLUE = ((100, 120, 130), (125, 255, 255))  # brighter than the dark blue sky
RICE_BOWL_PURPLE = ((128, 80, 60), (158, 255, 255))
LIPS = ((165, 120, 60), (180, 255, 255))
WHITE_GREY = ((0, 0, 120), (180, 45, 255))  # the plate and the tongs
MIN_AREA = 25


def _mask(hsv: np.ndarray, colour) -> np.ndarray:
    mask = cv2.inRange(hsv, np.array(colour[0]), np.array(colour[1]))
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def _blobs(mask: np.ndarray, min_area: int = MIN_AREA) -> list[np.ndarray]:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [c for c in contours if cv2.contourArea(c) >= min_area]


def _centre(contour: np.ndarray) -> tuple[float, float]:
    moments = cv2.moments(contour)
    return moments["m01"] / moments["m00"], moments["m10"] / moments["m00"]


def _elongation(contour: np.ndarray) -> float:
    (_, _), (w, h), _ = cv2.minAreaRect(contour)
    return max(w, h) / max(min(w, h), 1.0)


def _container(mask: np.ndarray) -> tuple[tuple[float, float], float] | None:
    """Centre (y, x) and radius of the largest blob in this mask."""
    blobs = _blobs(mask, min_area=200)
    if not blobs:
        return None
    (x, y), radius = cv2.minEnclosingCircle(max(blobs, key=cv2.contourArea))
    return (y, x), radius


def _inside(point: tuple[float, float], container) -> bool:
    return container is not None and np.hypot(point[0] - container[0][0], point[1] - container[0][1]) <= 1.2 * container[1]


def detect_food(image: np.ndarray) -> list[Sighting]:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    sightings = [Sighting("grape", "fruit", _centre(c)) for c in _blobs(_mask(hsv, GRAPE))]
    orange = _mask(hsv, ORANGE)
    cup = _container(_mask(hsv, CUP_RED[0]) | _mask(hsv, CUP_RED[1]))
    bowl = _container(_mask(hsv, BOWL_BLUE))
    for contour in _blobs(orange | _mask(hsv, YELLOW)):
        blob = np.zeros(orange.shape, np.uint8)
        cv2.drawContours(blob, [contour], -1, 255, cv2.FILLED)
        centre = _centre(contour)
        # The cup's lit side renders orange too, so containers decide before colour does.
        if _inside(centre, cup):
            sightings.append(Sighting("fry", "fry", centre))
        elif _inside(centre, bowl):
            sightings.append(Sighting("chip", "chip", centre))
        elif cv2.countNonZero(blob & orange) >= 15:
            sightings.append(Sighting("melon_cube", "fruit", centre))
    pale = _mask(hsv, WHITE_GREY)
    rice_bowl = _container(_mask(hsv, RICE_BOWL_PURPLE))
    if rice_bowl is not None:
        sightings.append(Sighting("rice", "rice", _rice_centre(pale, rice_bowl)))
    plate = _container(pale)
    tongs = [
        c
        for c in _blobs(pale, min_area=150)
        if _elongation(c) >= 3.0 and not _inside(_centre(c), plate)
    ]
    if tongs:
        sightings.append(Sighting("tongs", "tongs", _centre(max(tongs, key=cv2.contourArea))))
    return sightings


def _rice_centre(pale: np.ndarray, bowl) -> tuple[float, float]:
    """The middle of the white rice inside the purple bowl's rim, or the rim's middle."""
    inside = np.zeros(pale.shape, np.uint8)
    cv2.circle(inside, (round(bowl[0][1]), round(bowl[0][0])), round(0.9 * bowl[1]), 255, cv2.FILLED)
    rice = cv2.moments(pale & inside, binaryImage=True)
    return (rice["m01"] / rice["m00"], rice["m10"] / rice["m00"]) if rice["m00"] >= MIN_AREA else bowl[0]


def find_mouth(image: np.ndarray) -> tuple[float, float] | None:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lips = _blobs(_mask(hsv, LIPS))
    return _centre(max(lips, key=cv2.contourArea)) if lips else None
