"""Jev yes/no calls on camera frames. POST https://api.typesafe.ai/v1/systemone, reads TYPESAFE_API_KEY.

Image requests need the header TypeSafe-Danger-Zone-Images: true. Each returns a probability from 0 to 1.
"""


def between_jaws(jpeg: bytes) -> float:
    raise NotImplementedError("common.jev.between_jaws")


def held(jpeg: bytes) -> float:
    raise NotImplementedError("common.jev.held")


def bitten(jpeg: bytes) -> float:
    raise NotImplementedError("common.jev.bitten")
