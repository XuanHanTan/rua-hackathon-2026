"""The mouth's XYZ from the wrist camera (eye gap gives distance). In the sim, use sim.truth.face_xyz()."""

from common.ctx import Ctx
from common.poses import Vec3


async def face_xyz(ctx: Ctx) -> Vec3 | None:
    raise NotImplementedError("face.locate.face_xyz")
