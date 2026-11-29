"""Joint angles that put the taped spoon where and how we want it, on the sim's MuJoCo arm model.

RUA aims the jaws; the spoon sits several centimetres past them at an angle, so the rice part solves
its own inverse kinematics for the spoon and sends joint targets. Tilt is the angle between the spoon's
eating side and straight up: 0 is level, positive dips the tip down.
"""

import sys
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import mujoco
import numpy as np

SIM_DIRECTORY = Path(__file__).resolve().parents[1] / "sim"
JOINT_NAMES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
GRIPPER_CLOSED = -0.1425
POSITION_TOLERANCE = 0.003
TILT_TOLERANCE_DEG = 3.0


@dataclass(frozen=True)
class SpoonPose:
    centre: np.ndarray
    along: np.ndarray
    across: np.ndarray
    normal: np.ndarray

    @property
    def tilt_deg(self) -> float:
        return float(np.degrees(np.arccos(np.clip(self.normal[2], -1, 1))))


class SpoonArm:
    def __init__(self, model: mujoco.MjModel, frame) -> None:
        self.model = model
        self.data = mujoco.MjData(model)
        self.frame = frame
        self.qadr = np.array([model.joint(n).qposadr[0] for n in JOINT_NAMES])
        self.gadr = model.joint("gripper").qposadr[0]
        self.limits = np.array([model.jnt_range[model.joint(n).id] for n in JOINT_NAMES])
        self.body = model.body("gripper_link").id
        claw = {self.body, model.body("moving_jaw_so101_v1_link").id, model.body("wrist_link").id}
        spoon = {i for i in range(model.ngeom) if model.geom(i).name.startswith("spoon")}
        self.claw_geoms = np.array([i for i in range(model.ngeom)
                                    if model.geom_bodyid[i] in claw and i not in spoon and model.geom_contype[i]])
        self.spoon_geoms = np.array(sorted(spoon))

    def _fk(self, q: np.ndarray) -> None:
        self.data.qpos[self.qadr] = q
        self.data.qpos[self.gadr] = GRIPPER_CLOSED
        mujoco.mj_kinematics(self.model, self.data)

    def spoon(self, q: np.ndarray) -> SpoonPose:
        self._fk(q)
        t, r = self.data.xpos[self.body], self.data.xmat[self.body].reshape(3, 3)
        f = self.frame
        return SpoonPose(t + r @ f.centre, r @ f.along, r @ f.across, r @ f.normal)

    def lowest(self, q: np.ndarray, geoms: np.ndarray) -> float:
        """Rough lowest point of these geoms, from their bounding spheres."""
        self._fk(q)
        return float(np.min(self.data.geom_xpos[geoms, 2] - self.model.geom_rbound[geoms] * 0.6))

    def claw_lowest(self, q: np.ndarray) -> float:
        return self.lowest(q, self.claw_geoms)

    def _residual(self, q, target, tilt_deg, heading, dig) -> np.ndarray:
        s = self.spoon(q)
        r = list((s.centre - target) / 0.002) + [(s.tilt_deg - tilt_deg) / 2.0]
        if dig:
            r.append(max(0.0, s.along[2] + 0.05) / 0.02)
        if heading is not None:
            h = s.along[:2] / max(np.linalg.norm(s.along[:2]), 1e-6)
            r.append((1 - h @ heading) * 20)
        return np.array(r)

    def solve(self, q0, target, tilt_deg=0.0, heading=None, dig=False, iters=40) -> tuple[np.ndarray, bool]:
        """Joints near q0 that put the spoon's centre at target with this tilt, and whether they do."""
        q = np.asarray(q0, dtype=float).copy()
        target = np.asarray(target, dtype=float)
        for _ in range(iters):
            r = self._residual(q, target, tilt_deg, heading, dig)
            jac = np.zeros((len(r), 5))
            for i in range(5):
                dq = np.zeros(5)
                dq[i] = 1e-5
                jac[:, i] = (self._residual(q + dq, target, tilt_deg, heading, dig) - r) / 1e-5
            step = np.linalg.solve(jac.T @ jac + 1e-3 * np.eye(5), -jac.T @ r)
            q = np.clip(q + step, self.limits[:, 0], self.limits[:, 1])
            if np.linalg.norm(step) < 1e-7:
                break
        s = self.spoon(q)
        ok = np.linalg.norm(s.centre - target) <= POSITION_TOLERANCE and abs(s.tilt_deg - tilt_deg) <= TILT_TOLERANCE_DEG
        return q, bool(ok)

    def seed(self, target, tilt_deg=0.0, dig=False, near=None, clear_above=-1.0, starts=60) -> np.ndarray | None:
        """Best of many starts: the one closest to `near` in joint space, else the one with the highest claw."""
        rng = np.random.default_rng(0)
        best = None
        candidates = [np.asarray(near, dtype=float)] if near is not None else []
        candidates += [rng.uniform(self.limits[:, 0], self.limits[:, 1]) for _ in range(starts)]
        for q0 in candidates:
            q, ok = self.solve(q0, target, tilt_deg, dig=dig, iters=80)
            if not ok:
                continue
            low = self.claw_lowest(q)
            if low < clear_above:
                continue
            score = np.linalg.norm(q - near) if near is not None else -low
            if best is None or score < best[0]:
                best = (score, q)
        return None if best is None else best[1]


@cache
def arm(mount=None) -> SpoonArm:
    """The arm model with the spoon on its fixed finger, for this mount (default sim.spoon.MOUNT)."""
    sys.path.insert(0, str(SIM_DIRECTORY))
    import so101_model  # noqa: PLC0415  downloads the pinned arm model on first use

    from sim import spoon  # noqa: PLC0415

    mount = mount or spoon.MOUNT
    pin = so101_model.So101MujocoModelPin.load()
    spec = mujoco.MjSpec.from_file(str(so101_model.prepare_so101_mujoco_model(pin)))
    spoon.add_spoon(spec.body(spoon.GRIPPER_BODY), mount)
    return SpoonArm(spec.compile(), spoon.spoon_frame(mount))


@dataclass(frozen=True)
class Scoop:
    """How the spoon goes through the rice. Update from tools/spoon_lab.py's winner."""

    dig_deg: float = 35.0  # tip-down tilt entering the rice
    depth: float = 0.012  # spoon centre below the rice surface at the start of the drag
    drag: float = 0.03  # drag outward through the rice while levelling
    drag_end_deg: float = 10.0  # tilt at the end of the drag; the lift levels the rest
    lift: float = 0.08  # straight up after the drag


SCOOP = Scoop()
Waypoint = tuple[np.ndarray, str]  # (joint angles, phase)


def _segment(a: SpoonArm, q, start, end, t0, t1, phase, heading=None, dig=False, step=0.005) -> list[Waypoint] | None:
    path = []
    n = max(2, int(np.ceil(np.linalg.norm(np.asarray(end) - np.asarray(start)) / step)))
    for i in range(1, n + 1):
        f = i / n
        q, ok = a.solve(q, np.asarray(start) + f * (np.asarray(end) - np.asarray(start)), t0 + f * (t1 - t0),
                        heading, dig and (t0 + f * (t1 - t0)) > 1)
        if not ok:
            return None
        path.append((q.copy(), phase))
    return path


def scoop_path(a: SpoonArm, entry: np.ndarray, q_now: np.ndarray, scoop: Scoop = SCOOP,
               rice_top: float | None = None) -> tuple[list[Waypoint], str]:
    """From above the rice to a level spoon lifted out of it: [(joints, phase)], or ([], why not).

    `entry` is where the spoon's centre goes into the rice (depth already applied); the drag runs outward
    from the arm's base. With `rice_top`, the claw must stay above the rice while digging and dragging.
    """
    entry = np.asarray(entry, dtype=float)
    above = entry + np.array([0, 0, 0.04])
    high = above + np.array([0, 0, 0.06])
    clear = -1.0 if rice_top is None else rice_top + 0.005
    q_above = a.seed(above, scoop.dig_deg, dig=True, near=None, clear_above=clear)
    if q_above is None:
        return [], "can't reach the dig angle above the rice with the claw clear"
    s = a.spoon(q_above)
    heading = s.along[:2] / np.linalg.norm(s.along[:2])
    q_high = a.seed(high, scoop.dig_deg, dig=True, near=q_above)
    if q_high is None:
        return [], "can't reach the dig angle 6 cm above the rice"
    lifted = entry + scoop.drag * np.array([*heading, 0]) + np.array([0, 0, scoop.depth * 0.5])
    path: list[Waypoint] = [(q_high, "approach")]
    for start, end, t0, t1, phase, h, dig in (
        (high, above, scoop.dig_deg, scoop.dig_deg, "approach", None, True),
        (above, entry, scoop.dig_deg, scoop.dig_deg, "dig", heading, True),
        (entry, lifted, scoop.dig_deg, scoop.drag_end_deg, "drag", heading, True),
        (lifted, lifted + [0, 0, 0.03], scoop.drag_end_deg, 0.0, "lift", None, False),
        (lifted + [0, 0, 0.03], lifted + [0, 0, scoop.lift], 0.0, 0.0, "lift", None, False),
    ):
        segment = _segment(a, path[-1][0], start, end, t0, t1, phase, h, dig)
        if segment is None:
            return [], f"loses the spoon pose during '{phase}'"
        if rice_top is not None and phase in ("dig", "drag") and min(a.claw_lowest(q) for q, _ in segment) < rice_top - 0.004:
            return [], f"claw would plough into the rice during '{phase}'"
        path += segment
    return path, ""


def level_path(a: SpoonArm, q_now: np.ndarray, target: np.ndarray, phase: str, step=0.01) -> list[Waypoint] | None:
    """Keep the spoon level while its centre moves in a straight line to target."""
    start = a.spoon(q_now).centre
    path = _segment(a, q_now, start, target, a.spoon(q_now).tilt_deg, 0.0, phase, step=step)
    if path is not None:
        return path
    q_end = a.seed(target, 0.0, near=q_now)
    if q_end is None:
        return None
    # blend joints between the two ends so the arm doesn't flip configuration midway, then correct each step
    n = max(2, int(np.ceil(np.linalg.norm(np.asarray(target) - start) / step)))
    out = []
    for i in range(1, n + 1):
        f = i / n
        q, ok = a.solve(q_now + f * (q_end - q_now), start + f * (np.asarray(target) - start), 0.0, iters=20)
        if not ok and i == n:
            return None
        out.append((q if ok else q_now + f * (q_end - q_now), phase))
    return out


def thin(path: list[Waypoint], max_joint_step=0.08) -> list[Waypoint]:
    """Drop waypoints so consecutive ones differ by up to max_joint_step radians, keeping each phase's last."""
    if not path:
        return path
    out = [path[0]]
    for i, (q, phase) in enumerate(path[1:], start=1):
        last = i == len(path) - 1 or path[i + 1][1] != phase
        if last or np.max(np.abs(q - out[-1][0])) >= max_joint_step:
            out.append((q, phase))
    return out
