"""Grapes and melon cubes off the plate with the bare gripper, closing only to just under the fruit's width.

Contract (spec: Code layout and contracts): pick starts at HOVER above the food with the gripper open
and ends at CARRY holding it, or back at SURVEY returning False. Import only from common/.
"""

from common.ctx import Ctx
from common.scene_map import Food


async def pick(ctx: Ctx, food: Food) -> bool:
    raise NotImplementedError("skills.fruit.pick")


async def release(ctx: Ctx) -> None:
    raise NotImplementedError("skills.fruit.release")


async def stow(ctx: Ctx) -> None:
    raise NotImplementedError("skills.fruit.stow")
