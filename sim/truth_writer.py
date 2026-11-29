import json
import os
import time
from pathlib import Path

from mujoco_runtime import mujoco

# Bodies whose positions the client reads through sim/truth.py, by name prefix.
TRACKED_PREFIXES = ("grape_", "melon_cube_", "fry_", "chip_", "tongs")
KEY_SPACE = 32
KEY_B = 66


class TruthWriter:
    """Publishes exact object positions and the keyboard stand-ins to a JSON file."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        path: Path,
        period_seconds: float = 0.1,
        window_period_seconds: float = 1 / 30,
    ) -> None:
        self.data = data
        self.path = path
        self.period = period_seconds
        self.window_period = window_period_seconds
        self.bodies = {
            model.body(i).name: i
            for i in range(model.nbody)
            if model.body(i).name.startswith(TRACKED_PREFIXES)
        }
        self.mouth_site = model.site("mouth").id
        self.mouth_open = False
        self.bite_count = 0
        self._last_write = 0.0
        self._last_window = 0.0

    def on_key(self, key: int) -> None:
        if key == KEY_SPACE:
            self.mouth_open = not self.mouth_open
        elif key == KEY_B:
            self.bite_count += 1

    def window_due(self) -> bool:
        now = time.monotonic()
        if now - self._last_window < self.window_period:
            return False
        self._last_window = now
        return True

    def maybe_write(self) -> None:
        now = time.monotonic()
        if now - self._last_write < self.period:
            return
        self._last_write = now
        state = {
            "time": time.time(),
            "bodies": {
                name: [round(float(v), 5) for v in self.data.xpos[i]]
                for name, i in self.bodies.items()
            },
            # Each body's own z axis, so a leaning fry's tip can be found.
            "axes": {
                name: [round(float(v), 5) for v in self.data.xmat[i].reshape(3, 3)[:, 2]]
                for name, i in self.bodies.items()
            },
            # Each body's full rotation, row-major, so a tilted chip's highest corner can be found.
            "rotations": {
                name: [round(float(v), 5) for v in self.data.xmat[i]]
                for name, i in self.bodies.items()
            },
            "mouth": [round(float(v), 5) for v in self.data.site_xpos[self.mouth_site]],
            "mouth_open": self.mouth_open,
            "bite_count": self.bite_count,
        }
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(state))
        os.replace(temporary, self.path)
