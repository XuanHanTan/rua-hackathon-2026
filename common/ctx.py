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
            yield Ctx(
                station=station,
                lease=lease,
                arm=lease.arm(name),
                arm_name=name,
                camera=os.environ.get("WRIST_CAMERA", "sim_wrist"),
            )
