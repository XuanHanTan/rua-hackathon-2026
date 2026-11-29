import time
from types import SimpleNamespace

import pytest

from common import poses
from common.tts import say
from face.mouth import MouthWatcher, mouth_aspect_ratio
from skills.feed import _bite_point_for, _in_safety_box


def _lm(x: float, y: float):
    return SimpleNamespace(x=x, y=y, z=0.0)


def test_mouth_aspect_ratio():
    landmarks = {
        13: _lm(0.5, 0.45),
        14: _lm(0.5, 0.55),
        78: _lm(0.4, 0.5),
        308: _lm(0.6, 0.5),
    }
    assert mouth_aspect_ratio(landmarks) == pytest.approx(0.5)


def test_mouth_watcher_reopened_since():
    watcher = MouthWatcher(use_sim=True)
    watcher._record_state(True)
    t0 = time.monotonic()
    time.sleep(0.01)
    assert not watcher.reopened_since(t0)

    watcher._record_state(False)
    assert not watcher.reopened_since(t0)

    watcher._record_state(True)
    assert watcher.reopened_since(t0)

    t1 = time.monotonic()
    assert not watcher.reopened_since(t1)


def test_bite_point_for_moves_toward_arm_base():
    mouth = (0.0, 0.25, 0.25)
    bp = _bite_point_for(mouth)
    assert bp[0] == pytest.approx(0.0)
    assert bp[1] == pytest.approx(0.25 - poses.BITE_STANDOFF)
    assert bp[2] == pytest.approx(0.25)


def test_safety_box():
    ref = (0.05, 0.25, 0.25)
    assert _in_safety_box((0.05, 0.25, 0.25), ref)
    assert _in_safety_box((0.05 + 0.07, 0.25 - 0.07, 0.25), ref)
    assert not _in_safety_box((0.05 + 0.09, 0.25, 0.25), ref)


def test_tts_say_non_blocking():
    say("")

