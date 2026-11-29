"""Carry the held food to the face, wait for the bite, release, retreat (spec: One round, steps 5 to 8).

`skill` is any food module with release(ctx) and stow(ctx). Import only from common/ and face/.
"""

from types import ModuleType

from common.ctx import Ctx


async def feed(ctx: Ctx, skill: ModuleType) -> bool:
    raise NotImplementedError("skills.feed.feed")
