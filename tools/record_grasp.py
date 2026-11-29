"""Record hand-guided grasps: joint angles, tool pose, jaw opening and a wrist photo for each.

    uv run hebbian-rua disable arm          # the arm goes limp: hold it first
    uv run python -m tools.record_grasp     # Enter records the pose, typing a label first names it

Guide the gripper by hand. Record the chip's top with the fingertips just touching it ("top"), then
the pinch you want ("pinch"), and repeat for a few chips. Only reads the station, so it never moves
the arm. Saves data/grasps/<time>-<label>.json and .jpg.
"""

import asyncio
import json
import math
import time
from pathlib import Path

from dotenv import load_dotenv
from hebbian_rua import StationClient

from common.ctx import _wrist_camera

OUT = Path(__file__).resolve().parents[1] / "data" / "grasps"


async def record(station: StationClient, arm: str, camera: str, label: str) -> Path:
    state = await station.arm(arm).state()
    try:
        jpeg = (await station.camera_jpeg(camera)).jpeg
    except Exception as error:  # noqa: BLE001  the pose matters more than the photo
        print(f"  no wrist photo: {error}")
        jpeg = None
    stamp = time.strftime("%Y%m%d-%H%M%S")
    base = OUT / f"{stamp}-{label}"
    record = {
        "label": label,
        "time": time.time(),
        "mode": str(state.mode),
        "joints": list(state.measured_joints),
        "joints_degrees": [round(math.degrees(v), 2) for v in state.measured_joints],
        "gripper_opening": state.gripper_opening,
        "tool": state.tool.model_dump(mode="json") if state.tool else None,
    }
    base.with_suffix(".json").write_text(json.dumps(record, indent=2))
    if jpeg is not None:
        base.with_suffix(".jpg").write_bytes(jpeg)
    return base


async def main() -> None:
    load_dotenv()
    OUT.mkdir(parents=True, exist_ok=True)
    async with StationClient() as station:
        arm = await station.resolve_arm_name(None)
        camera = await _wrist_camera(station)
        print(f"Recording {arm} with camera {camera}. Type a label (or nothing) and press Enter; q quits.")
        while True:
            label = (await asyncio.to_thread(input, "label> ")).strip()
            if label == "q":
                break
            base = await record(station, arm, camera, label or "pose")
            state = json.loads(base.with_suffix(".json").read_text())
            tool = state["tool"] or {}
            position = [round(v, 3) for v in tool.get("position", [])]
            print(f"  saved {base.name}: tool {position}, jaw {state['gripper_opening']:.3f}")


if __name__ == "__main__":
    asyncio.run(main())
