import base64

import cv2
import numpy as np
import pytest

from common import jev
from skills import rice, spoon_ik

MOUTH = np.array([0.05, 0.247, 0.255])
FACE_APPROACH = np.array([0.04, 0.155, 0.26])


@pytest.fixture(scope="module")
def arm():
    return spoon_ik.arm()


def test_scoop_path_digs_drags_and_ends_level(arm):
    top = 0.037
    entry = np.array([0.255, 0.133, top - spoon_ik.SCOOP.depth])
    path, why = spoon_ik.scoop_path(arm, entry, np.zeros(5), rice_top=top)
    assert why == ""
    phases = [phase for _, phase in path]
    assert phases[0] == "approach" and phases[-1] == "lift"
    assert {"dig", "drag"} <= set(phases)
    dug = [arm.spoon(q) for q, phase in path if phase == "dig"]
    assert dug[-1].centre[2] == pytest.approx(entry[2], abs=spoon_ik.POSITION_TOLERANCE)
    assert dug[-1].tilt_deg == pytest.approx(spoon_ik.SCOOP.dig_deg, abs=spoon_ik.TILT_TOLERANCE_DEG)
    assert arm.spoon(path[-1][0]).tilt_deg < spoon_ik.TILT_TOLERANCE_DEG
    assert all(arm.claw_lowest(q) > top - 0.004 for q, phase in path if phase in ("dig", "drag"))


def test_level_path_keeps_the_spoon_level_to_the_bite_point(arm):
    q = arm.seed(np.array(rice.CARRY_SPOT), 0.0)
    bite = MOUTH + 0.045 * (FACE_APPROACH - MOUTH) / np.linalg.norm(FACE_APPROACH - MOUTH) - [0, 0, 0.02]
    path = spoon_ik.level_path(arm, q, bite, "to mouth")
    assert path is not None
    assert max(arm.spoon(q).tilt_deg for q, _ in path) < spoon_ik.TILT_TOLERANCE_DEG + 1
    assert np.linalg.norm(arm.spoon(path[-1][0]).centre - bite) < spoon_ik.POSITION_TOLERANCE


def test_thin_keeps_each_phase_end():
    path = [(np.array([i * 0.01, 0, 0, 0, 0]), "dig" if i < 5 else "drag") for i in range(10)]
    thinned = spoon_ik.thin(path, 0.03)
    assert len(thinned) < len(path)
    assert any(p is path[4][0] for p, _ in thinned) and thinned[-1][0] is path[-1][0]


def _jpeg(height: int, width: int) -> bytes:
    return cv2.imencode(".jpg", np.full((height, width, 3), 128, np.uint8))[1].tobytes()


@pytest.mark.parametrize(("size", "expected"), [((480, 640), (480, 640)), ((2160, 3840), (882, 1568)), ((200, 300), (280, 420))])
def test_fit_image_keeps_sides_in_jev_range(size, expected):
    out = cv2.imdecode(np.frombuffer(jev.fit_image(_jpeg(*size)), np.uint8), cv2.IMREAD_COLOR)
    assert out.shape[:2] == expected


def test_request_body_references_the_image_from_state():
    body = jev.request_body("Is there rice?", _jpeg(480, 640), ("yes", "no"))
    ref = body["state"]["wrist"]
    assert set(body["assets"]) == {ref}
    assert base64.b64decode(body["assets"][ref]["data_base64"])[:2] == b"\xff\xd8"
    question = body["questions"]["answer"]
    assert question["type"] == "noul" and question["criteria"] == {"true": "yes", "false": "no"}
    assert "`wrist`" in question["instructions"]


def test_level_target_finds_a_level_spot_near_face_approach(arm):
    found = rice.level_target(FACE_APPROACH, arm.seed(np.array(rice.CARRY_SPOT), 0.0))
    assert found is not None
    spot, q = found
    assert arm.spoon(q).tilt_deg < spoon_ik.TILT_TOLERANCE_DEG
    assert FACE_APPROACH[2] - rice.MAX_LOWER - 1e-9 <= spot[2] <= FACE_APPROACH[2]
