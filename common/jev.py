"""Jev yes/no calls on camera frames. POST https://api.typesafe.ai/v1/systemone, reads TYPESAFE_API_KEY.

Image requests need the header TypeSafe-Danger-Zone-Images: true. Each returns a probability from 0 to 1.
Every image side must be 280 to 1568 px, so larger frames are shrunk before sending.
"""

import base64
import os
import time
import uuid
from functools import cache

import cv2
import httpx
import numpy as np
from dotenv import load_dotenv

URL = "https://api.typesafe.ai/v1/systemone"
MODEL = "jev-latest"
MIN_SIDE, MAX_SIDE = 280, 1568
TIMEOUT_S = 10.0


def fit_image(jpeg: bytes) -> bytes:
    """The JPEG, shrunk or enlarged so each side is within Jev's 280 to 1568 px."""
    image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    height, width = image.shape[:2]
    scale = min(1.0, MAX_SIDE / max(height, width))
    scale = max(scale, MIN_SIDE / min(height, width))
    if scale == 1.0:
        return jpeg
    resized = cv2.resize(image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", resized)[1].tobytes()


def request_body(question: str, jpeg: bytes, criteria: tuple[str, str] | None = None) -> dict:
    """One noul question about one wrist photo, the photo referenced from `state`."""
    ref = str(uuid.uuid4())
    noul = {"type": "noul", "instructions": f"{question} Look at `wrist`."}
    if criteria is not None:
        noul["criteria"] = {"true": criteria[0], "false": criteria[1]}
    return {
        "model": MODEL,
        "state": {"wrist": ref},
        "assets": {ref: {"type": "image", "format": "jpg", "data_base64": base64.b64encode(fit_image(jpeg)).decode()}},
        "questions": {"answer": noul},
    }


@cache
def _client() -> httpx.Client:
    load_dotenv()
    key = os.environ.get("TYPESAFE_API_KEY")
    if not key:
        raise RuntimeError("TYPESAFE_API_KEY is not set; put it in .env")
    return httpx.Client(
        headers={"Authorization": f"Bearer {key}", "TypeSafe-Danger-Zone-Images": "true"},
        timeout=TIMEOUT_S,
    )


def ask(question: str, jpeg: bytes, criteria: tuple[str, str] | None = None) -> float:
    """Jev's probability (0 to 1) that the answer to a yes/no question about this wrist photo is yes.

    `criteria` is an optional (what yes means, what no means) pair. Prints the latency.
    """
    started = time.monotonic()
    response = _client().post(URL, json=request_body(question, jpeg, criteria))
    if response.status_code != 200:
        raise RuntimeError(f"jev: {response.status_code} {response.text[:300]}")
    p = float(response.json()["answers"]["answer"]["noul"])
    print(f"jev: {time.monotonic() - started:.1f} s  p={p:.2f}  {question}")
    return p


WRIST = "This photo is from a camera on a robot arm's gripper, looking past the gripper's fingers."


def between_jaws(jpeg: bytes) -> float:
    return ask(f"{WRIST} Is a piece of food between the two fingers, ready to be gripped?", jpeg)


def held(jpeg: bytes) -> float:
    return ask(f"{WRIST} Are the fingers holding a piece of food?", jpeg)


def bitten(jpeg: bytes) -> float:
    return ask(f"{WRIST} Has the person bitten or taken the food from the gripper?", jpeg)


SPOON = f"{WRIST} A spoon is taped to the gripper."


def rice_on_spoon(jpeg: bytes) -> float:
    return ask(
        f"{SPOON} Is there rice in the bowl of the spoon?",
        jpeg,
        ("a spoonful or a few grains of rice sit in the spoon", "the spoon is empty or not visible"),
    )


def spoon_empty(jpeg: bytes) -> float:
    return ask(
        f"{SPOON} Has the rice been eaten off the spoon, leaving it empty?",
        jpeg,
        ("no rice, or only a grain or two, is left in the spoon", "rice is still in the spoon"),
    )
