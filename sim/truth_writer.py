import json
import os
import time
from pathlib import Path

import numpy as np
import rice
import spoon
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
        self.grains = rice.grain_ids(model)
        grippers = [i for i in range(model.nbody) if model.body(i).name.endswith(spoon.GRIPPER_BODY)]
        self.gripper = grippers[0] if grippers else None
        self.spoon = spoon.spoon_frame()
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
        if self.grains:
            state["rice"] = self.rice_summary()
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(state))
        os.replace(temporary, self.path)

    def rice_summary(self) -> dict:
        """The pile's top over the bowl's middle, and how many grains are in the spoon or spilled."""
        grains = self.data.xpos[self.grains]
        centre = np.array(rice.RICE_BOWL_XY)
        radial = np.hypot(*(grains[:, :2] - centre).T)
        middle = grains[radial < 0.02] if (radial < 0.02).sum() >= 5 else grains
        top = float(np.percentile(middle[:, 2], 90)) + rice.GRAIN_RADIUS
        position = self.data.xpos[self.gripper]
        rotation = self.data.xmat[self.gripper].reshape(3, 3)
        relative = grains - (position + rotation @ self.spoon.centre)
        along = relative @ (rotation @ self.spoon.along)
        across = relative @ (rotation @ self.spoon.across)
        up = relative @ (rotation @ self.spoon.normal)
        inside = (along / (spoon.BOWL_HALF_LENGTH + rice.GRAIN_RADIUS)) ** 2 + (across / (spoon.BOWL_HALF_WIDTH + rice.GRAIN_RADIUS)) ** 2 <= 1
        in_spoon = inside & (up > -spoon.BOWL_DEPTH - 2 * rice.GRAIN_RADIUS) & (up < 0.015)
        return {
            "surface": [round(float(v), 5) for v in (*centre, top)],
            "in_spoon": int(in_spoon.sum()),
            "spilled": int((radial > rice.RICE_BOWL_RADIUS + 0.004).sum()),
            "count": len(self.grains),
        }
