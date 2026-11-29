"""Check startup self-calibration and the scan against the sim's exact positions.

    uv run python -m tools.check_scan            # colour detectors stand in for Gemini
    uv run python -m tools.check_scan --gemini   # Gemini 4 finds the food (needs GEMINI_API_KEY)

Runs common.startup.calibrate and common.scene_map.scan with colour detectors standing in for
Gemini and MediaPipe (or Gemini itself), then compares every food, the tongs and the mouth with sim/truth.py.
Exits 1 if anything is outside its tolerance.
"""

import argparse
import asyncio
import sys

import numpy as np

from common import gemini, poses
from common.camera_model import nominal_lens
from common.ctx import connect
from common.motion import move_to
from common.scene_map import refine, scan
from common.startup import calibrate
from sim import truth
from tools.sim_detect import detect_food, find_mouth

# Allowed error in metres. The scan reports a point on each item between its centre and its top
# (a sphere triangulates near its centre, a cube near its top), so the error is the distance to that
# centre-to-top segment.
TOLERANCE = {"grape": 0.010, "melon_cube": 0.010, "fry": 0.015, "chip": 0.015, "tongs": 0.030, "mouth": 0.015}
# The colour detector sees the overlapping chips as one pile, so they are compared with the pile's
# centre, in X and Y only. A fry is compared with the segment from its centre to its tip.
PILES = {"chip"}
FOCAL_TOLERANCE = 0.03


def _closest_on_segment(point, start, end) -> np.ndarray:
    start, end, point = (np.asarray(v, dtype=float) for v in (start, end, point))
    span = end - start
    if not span.any():
        return start
    return start + np.clip(np.dot(point - start, span) / np.dot(span, span), 0.0, 1.0) * span


class Checks:
    def __init__(self, piles: set[str]) -> None:
        self.failed = 0
        self.piles = piles

    def report(self, name: str, ok: bool, detail: str) -> None:
        self.failed += not ok
        print(f"  {'ok  ' if ok else 'FAIL'} {name:<22} {detail}")

    def position(self, name: str, label: str, found, measured: bool | None = None) -> None:
        if label == "mouth":
            segments = [(truth.face_xyz(), truth.face_xyz())]
        elif label in self.piles:
            segments = [(tuple(np.mean(truth.top_xyz(label), axis=0)),) * 2]
        else:
            segments = list(zip(truth.food_xyz(label), truth.top_xyz(label), strict=True))
        points = [_closest_on_segment(found, *segment) for segment in segments]
        nearest = min(points, key=lambda xyz: np.linalg.norm(np.subtract(found, xyz)))
        error = np.subtract(found, nearest)
        distance = float(np.linalg.norm(error[:2] if label in self.piles | {"tongs"} else error))
        note = "" if measured is None else ("  measured" if measured else "  height assumed")
        detail = f"error {distance * 1000:5.1f} mm  found {np.round(found, 3)}  true {np.round(nearest, 3)}{note}"
        self.report(name, distance <= TOLERANCE[label], detail)


async def run(use_gemini: bool) -> int:
    # Gemini marks each chip; the colour detector sees the bowl of chips as one pile.
    checks = Checks(set() if use_gemini else PILES)
    detect = gemini.detector if use_gemini else detect_food
    async with connect("check_scan") as ctx:
        print("Calibrating...")
        calibration = await calibrate(ctx, find_mouth)
        lens = calibration.lens
        nominal = nominal_lens(lens.size).focal_px
        checks.report(
            "lens focal length",
            abs(lens.focal_px / nominal - 1) <= FOCAL_TOLERANCE,
            f"{lens.focal_px:.1f} px (modelled {nominal:.1f}), fit error {calibration.lens_error_px:.2f} px",
        )
        checks.report("lens flip", lens.flip == "none", lens.flip)
        checks.report("survey pose", True, str(calibration.survey))
        if calibration.mouth is None:
            checks.report("mouth", False, "not found")
        else:
            checks.position("mouth", "mouth", calibration.mouth)
        checks.report("face approach", True, str(np.round(calibration.face_approach.xyz, 3)))

        print("Scanning...")
        scene = await scan(ctx, calibration, detect)
        assumed = set(scene.survey["height_assumed_for"])
        for label in ("grape", "melon_cube", "fry", "chip"):
            found = [food for food in scene.foods if food.label == label]
            checks.report(f"{label} found", bool(found), f"{len(found)} seen, {len(truth.food_xyz(label))} in the scene")
            for food in found:
                checks.position(f"  {label} {food.id}", label, food.xyz, food.id not in assumed)
        if "tongs" in scene.fixed:
            checks.position("tongs", "tongs", scene.fixed["tongs"])
        else:
            checks.report("tongs", False, "not found")

        fruit = scene.of_kind("fruit")
        if fruit:
            print("Refining from above the first fruit...")
            food = fruit[0]
            x, y, z = food.xyz
            if await move_to(ctx, (x, y, z + poses.HOVER_ABOVE), "down"):
                checks.position(f"  refined {food.label}", food.label, await refine(ctx, calibration, food, detect))
            else:
                checks.report("  refine", False, "could not hover above the fruit")
        await move_to(ctx, poses.HOME)
    print("All checks passed." if not checks.failed else f"{checks.failed} check(s) failed.")
    return 1 if checks.failed else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gemini", action="store_true", help="find the food with Gemini instead of colours")
    sys.exit(asyncio.run(run(parser.parse_args().gemini)))
