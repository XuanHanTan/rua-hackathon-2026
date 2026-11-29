"""The shared context every part receives: station, lease, arm, wrist camera and scene map."""

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

from dotenv import load_dotenv
from hebbian_rua import StationClient
from hebbian_rua.client.contract.station_api import ArmMode
from hebbian_rua.client.station_client import Lease, LeasedArm

from common.scene_map import SceneMap


@dataclass
class Ctx:
    station: StationClient
    lease: Lease
    arm: LeasedArm  # moves the arm; reads go through station.arm(arm_name)
    arm_name: str
    camera: str  # the station's wrist camera name
    scene: SceneMap | None = None


@asynccontextmanager
async def connect(label: str = "feeding robot") -> AsyncIterator[Ctx]:
    """Connect to the station at HEBBIAN_STATION_URL (or the local default), take the lease, enable the arm."""
    load_dotenv()
    async with StationClient() as station:
        name = await station.resolve_arm_name(None)
        async with station.holding_lease(label) as lease:
            arm = station.arm(name)
            if (await arm.state()).mode != ArmMode.holding:
                enabled = await arm.enable()
                if not enabled.completed:
                    raise RuntimeError(f"Could not enable the arm: {enabled.detail}")
            ctx = Ctx(
                station=station,
                lease=lease,
                arm=lease.arm(name),
                arm_name=name,
                camera=await _wrist_camera(station),
            )
            from common.motion import leave_rest  # noqa: PLC0415  motion imports Ctx

            await leave_rest(ctx)
            yield ctx


async def _wrist_camera(station: StationClient) -> str:
    """WRIST_CAMERA from .env, else the sim's wrist camera if the station has one, else "wrist"."""
    if name := os.environ.get("WRIST_CAMERA"):
        return name
    return "sim_wrist" if "sim_wrist" in await station.camera_names() else "wrist"
