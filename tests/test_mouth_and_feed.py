"""Unit tests for face/mouth.py, face/locate.py, and skills/feed.py against Step 0 contracts."""

from __future__ import annotations

import asyncio
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Ensure tests run offline even when hebbian_rua/mujoco/dotenv aren't installed (e.g. native Windows).
try:
    import hebbian_rua  # type: ignore[import-not-found]  # noqa: F401
except Exception:
    class _Dummy:
        def __init__(self, *a, **kw):
            pass

    _fake_api = SimpleNamespace(
        ApproachDirection=_Dummy,
        ArmMode=SimpleNamespace(holding="holding"),
        GraspOrientation=_Dummy,
        NamedApproach=_Dummy,
        PreviewRefused=_Dummy,
        ProjectedPoseOutcome=_Dummy,
        QuaternionOrientation=_Dummy,
    )
    _fake_sc = SimpleNamespace(
        Lease=_Dummy,
        LeasedArm=_Dummy,
        StationClient=_Dummy,
        JointSpeedRadiansPerSecond=lambda v: v,
        WorldPositionMeters=lambda v: v,
    )
    _fake_pkg = SimpleNamespace(
        StationClient=_Dummy,
        client=SimpleNamespace(
            contract=SimpleNamespace(station_api=_fake_api),
            station_client=_fake_sc,
        ),
    )
    sys.modules["hebbian_rua"] = _fake_pkg
    sys.modules["hebbian_rua.client"] = _fake_pkg.client
    sys.modules["hebbian_rua.client.contract"] = _fake_pkg.client.contract
    sys.modules["hebbian_rua.client.contract.station_api"] = _fake_api
    sys.modules["hebbian_rua.client.station_client"] = _fake_sc

try:
    import mujoco  # noqa: F401
except Exception:
    sys.modules["mujoco"] = SimpleNamespace(MjModel=object, MjData=object, MjSpec=object)

try:
    import dotenv  # noqa: F401
except Exception:
    sys.modules["dotenv"] = SimpleNamespace(load_dotenv=lambda *a, **kw: None)

from common import poses  # noqa: E402
from common.camera_model import Frame  # noqa: E402
from common.geometry import Lens  # noqa: E402
from face.locate import estimate_mouth_from_frame  # noqa: E402
from face.mouth import MouthWatcher  # noqa: E402
from skills.feed import (  # noqa: E402
    compute_bite_point,
    feed,
    interpolate_waypoints,
    is_within_safety_box,
)


def test_mouth_watcher_reopened_since_and_durations():
    w = MouthWatcher(sim_mode=True)
    w.set_sim_open(True, timestamp_s=1.0)
    assert w.is_open
    assert w.open_duration_s(1.6) == pytest.approx(0.6)

    t_offer = 2.0
    assert not w.reopened_since(t_offer)
    w.set_sim_open(False, timestamp_s=2.2)
    assert not w.is_open
    assert not w.reopened_since(t_offer)
    w.set_sim_open(True, timestamp_s=2.5)
    assert w.is_open
    assert w.reopened_since(t_offer)


def test_bite_point_safety_box_and_waypoints():
    mouth = (0.05, 0.247, 0.255)
    approach = poses.FACE_APPROACH.xyz
    bite = compute_bite_point(mouth, approach, standoff_m=poses.BITE_STANDOFF)
    assert np.linalg.norm(np.array(bite) - np.array(mouth)) == pytest.approx(poses.BITE_STANDOFF)
    assert is_within_safety_box(bite, mouth)
    assert not is_within_safety_box((mouth[0], mouth[1] + 0.12, mouth[2]), mouth)

    wps = interpolate_waypoints(approach, bite)
    assert wps[-1] == pytest.approx(bite)
    prev = np.array(approach)
    for wp in wps:
        assert np.linalg.norm(np.array(wp) - prev) <= poses.NEAR_FACE_STEP + 1e-6
        prev = np.array(wp)


def test_estimate_mouth_from_blank_frame_returns_none():
    frame = Frame(
        image=np.zeros((240, 320, 3), dtype=np.uint8),
        joints=[0.0] * 5,
        position=np.zeros(3),
        rotation=np.eye(3),
    )
    lens = Lens(focal_px=512.0, size=(240, 320), flip="none")
    assert estimate_mouth_from_frame(frame, lens) is None


class _FakeSkill:
    def __init__(self) -> None:
        self.released = False
        self.stowed = False

    async def release(self, ctx) -> None:
        self.released = True

    async def stow(self, ctx) -> None:
        self.stowed = True


def test_feed_happy_path_face_loss_and_abort(monkeypatch):
    import skills.feed as feed_mod

    moves: list[tuple[tuple[float, float, float], float]] = []

    async def _fake_move_to(_ctx, target, _approach=None, *, speed=poses.FAST):
        xyz = target.xyz if hasattr(target, "xyz") else tuple(target)
        moves.append((xyz, float(speed)))
        return True

    async def _noop_settle():
        return None

    monkeypatch.setattr(feed_mod, "move_to", _fake_move_to)
    monkeypatch.setattr(feed_mod, "settle", _noop_settle)
    monkeypatch.setattr(feed_mod, "say", lambda *_a, **_kw: None)

    watcher = MouthWatcher(sim_mode=True)
    watcher.set_sim_open(True, timestamp_s=time.monotonic())
    watcher.set_sim_open(False, timestamp_s=time.monotonic() - 0.3)

    ctx = SimpleNamespace(
        station=SimpleNamespace(),
        arm=SimpleNamespace(),
        arm_name="arm",
        camera="wrist",
        scene=SimpleNamespace(
            fixed={
                "face_approach": poses.FACE_APPROACH.xyz,
                "mouth": poses.MOUTH_DEFAULT,
            }
        ),
        mouth_watcher=watcher,
    )

    async def _fake_face_xyz(_ctx):
        return poses.MOUTH_DEFAULT

    monkeypatch.setattr(feed_mod, "face_xyz", _fake_face_xyz)
    skill = _FakeSkill()
    assert asyncio.run(feed(ctx, skill))
    assert skill.released
    assert skill.stowed
    assert len(moves) > 4
    assert all(spd <= poses.SLOW + 1e-6 for _, spd in moves[1:])

    # Face lost halfway -> retreat without releasing.
    calls = {"n": 0}

    async def _lost_halfway(_ctx):
        calls["n"] += 1
        return poses.MOUTH_DEFAULT if calls["n"] == 1 else None

    monkeypatch.setattr(feed_mod, "face_xyz", _lost_halfway)
    skill2 = _FakeSkill()
    assert not asyncio.run(feed(ctx, skill2))
    assert not skill2.released
    assert not skill2.stowed

    # Abort event -> retreat without releasing.
    ctx.abort_event = threading.Event()
    ctx.abort_event.set()
    monkeypatch.setattr(feed_mod, "face_xyz", _fake_face_xyz)
    skill3 = _FakeSkill()
    assert not asyncio.run(feed(ctx, skill3))
    assert not skill3.released
    assert not skill3.stowed
