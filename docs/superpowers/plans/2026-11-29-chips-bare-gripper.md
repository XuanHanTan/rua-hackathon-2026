# Chips (Doritos, bare gripper) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `skills/chips.py` picks one Dorito out of a heaped bowl with the SO-101's bare jaws, carries it, lets go at the mouth, and has nothing to stow.

**Architecture:** A flat chip can't be pinched, so `pick` goes for a chip that leans. It pinches the chip's highest corner across its face. Pointing straight down, the fixed finger sits on the side the chip's upper face looks toward, and the moving finger swings in from under the raised corner, pressing the chip against it. Pure geometry (`pinch`, `rank_chips`, `guessed_normals`) is unit-tested. In the sim, candidate chips and their tilt come from `sim.truth`. On the real arm, `food.xyz` is the raised corner, and the chip's facing is guessed (first toward the arm base, then sideways).

**Tech Stack:** Python 3.12, numpy, `hebbian-rua==0.1.11` via `common.motion`, MuJoCo sim in `sim/`, pytest.

**Change from the spec:** the spec's chips part uses tongs. The team decided the arm picks Doritos with its bare gripper, so there are no tongs to fetch or stow. The tongs stay in the sim scene untouched (the scan still reports them), and the spec's chips section is updated in Task 7.

---

## What the sim taught us (measured 2026-11-29)

1. The venue arm's moving jaw swings about 90°: closed −0.1425 rad, open 1.4359 rad (`arms/5CBC432354/setup.toml`). The sim used 0 to 1.5 rad until Task 1.
2. The tool point is at the fingertips. Pointing down, the tool's +X (toward the fixed finger) is world `(cos yaw, sin yaw)`. The fixed finger's inner face is 5 mm along +X from the tool point. The moving finger swings in from −X, and at fraction 0.35 the tips are about 4 cm apart.
3. Over the bowl, pointing down reaches from 5 mm up to about 6–8 cm. Yaws from about 30° to 300° are reachable there. Tilted approaches with a sideways component are unreachable (5 joints).
4. Ten 4.5 cm triangles dropped into the bowl settle into a heap. Several lean 35–60°, and the top corner is around 4 cm up.
5. Pinching toward the chip's corner fails. The closing line must follow the chip's face normal (its horizontal part), with the fixed finger on the upper-face side.
6. At 5 mm below the corner, the pinch lifts one chip. At 6–12 mm it lifts 2–3 nested chips.
7. Empty jaws close to an opening of about 0.009–0.016. A deep grip holds at 0.023–0.053, but a shallow grip can read 0.008 while holding, so the opening alone can't confirm a hold.

## Files

- Modify (main, shared): `sim/profiles/single.toml`, `sim/scene.py` (Task 1)
- Modify (main, shared): `sim/food_scene.xml`, `sim/truth.py`, `sim/truth_writer.py`, `tests/test_truth.py`, `common/poses.py` (Task 2)
- Modify: `skills/chips.py` (the whole skill, Tasks 3–5)
- Create: `tests/test_chips.py` (Tasks 3–4)
- Modify: `docs/feeding-robot-spec.md` (Task 7)

---

### Task 1 (on `main`): match the sim jaw to the venue arm — DONE in 29f8cf8

- [x] `sim/profiles/single.toml` adds `[gripper] closed_position_radians = -0.142525731030399`, `open_position_radians = 1.4359404997039258`.
- [x] `sim/scene.py` adds `GRIPPER_RANGE_RADIANS` and `apply_gripper_stops(arm_spec)`, which sets the gripper joint range and actuator ctrlrange.
- [x] Verified: `/tmp/hebbian-station/arm.json` shows `gripper.closed_radians -0.1425`, `open_radians 1.4359`; `set_gripper(1.0/0.5/0.0)` reports openings 1.00/0.52/0.02. `uv run pytest` passes.

### Task 2 (on `main`): Doritos in the bowl — DONE in 331ef51

- [x] `sim/food_scene.xml`: a `dorito` mesh (equilateral triangle, 4.5 cm sides, 3 mm thick), and ten `chip_N` bodies dropped above the bowl at seeded random tilts (`random.Random(7)`).
- [x] `sim/truth_writer.py` writes `rotations` (each body's row-major 3×3). `sim/truth.py` `top_xyz("chip")` returns the middle of the chip's highest corners.
- [x] `tests/test_truth.py`: flat chip, chip tilted 90° (corner up), missing rotations.
- [x] `common/poses.py`: `DEFAULT_HEIGHT["chip"] = 0.025` (the heap is taller than the old discs).
- [x] `uv run python -m tools.check_scan` passes ("All checks passed.").

### Task 3: pinch geometry

**Files:**
- Modify: `skills/chips.py`
- Create: `tests/test_chips.py`

- [ ] **Step 1: Write the failing tests**

```python
import math

import pytest

from skills import chips


def _normal(tilt_degrees: float, facing_degrees: float) -> tuple[float, float, float]:
    t, f = math.radians(tilt_degrees), math.radians(facing_degrees)
    return (math.sin(t) * math.cos(f), math.sin(t) * math.sin(f), math.cos(t))


def test_pinch_points_the_fixed_finger_where_the_upper_face_looks():
    pinch = chips.pinch((0.24, -0.05, 0.04), _normal(45, 90), depth=0.005)
    assert pinch.jaw_yaw == pytest.approx(math.pi / 2)


def test_pinch_puts_the_fingertips_beside_the_chip_below_its_corner():
    pinch = chips.pinch((0.24, -0.05, 0.04), _normal(45, 90), depth=0.005)
    # At 45 degrees the chip face is 5 mm out at 5 mm down; the tool point sits 2 mm short of it so the
    # fixed finger's face (5 mm along +X) clears the chip by 3 mm.
    along = 0.005 + chips.FINGER_CLEARANCE - chips.FIXED_FINGER_FACE
    assert pinch.xyz == pytest.approx((0.24, -0.05 + along, 0.035))


def test_pinch_accepts_a_normal_pointing_down():
    up = chips.pinch((0.24, -0.05, 0.04), _normal(50, 200), depth=0.005)
    down = chips.pinch((0.24, -0.05, 0.04), tuple(-v for v in _normal(50, 200)), depth=0.005)
    assert down == up


def test_pinch_yaw_is_in_the_planner_range():
    pinch = chips.pinch((0.24, -0.05, 0.04), _normal(45, -90), depth=0.005)
    assert pinch.jaw_yaw == pytest.approx(3 * math.pi / 2)


def test_a_flat_chip_cannot_be_pinched():
    with pytest.raises(ValueError):
        chips.pinch((0.24, -0.05, 0.01), _normal(5, 0), depth=0.005)
```

- [ ] **Step 2: Run them to see them fail**

Run: `uv run pytest tests/test_chips.py -v`
Expected: FAIL, `AttributeError: module 'skills.chips' has no attribute 'pinch'`

- [ ] **Step 3: Implement**

At the top of `skills/chips.py` (keep the existing `pick`, `release` and `stow` stubs for now):

```python
import math
from dataclasses import dataclass

import numpy as np

from common.poses import Vec3

FIXED_FINGER_FACE = 0.005  # the fixed finger's inner face, along the tool's +X from the tool point
FINGER_CLEARANCE = 0.003  # gap left between the fixed finger and the chip's upper face on the way down
MIN_TILT = math.radians(20)  # flatter chips can't be pinched from above


@dataclass(frozen=True)
class Pinch:
    xyz: Vec3  # where the tool point (at the fingertips) goes, pointing down
    jaw_yaw: float  # turns the fixed finger toward where the chip's upper face looks


def tilt_of(normal: Vec3) -> float:
    """How far a chip leans from flat, in radians, from either of its face normals."""
    n = np.asarray(normal, dtype=float)
    return math.atan2(math.hypot(n[0], n[1]), abs(n[2]))


def pinch(top: Vec3, normal: Vec3, depth: float) -> Pinch:
    """The pointing-down pose that pinches a leaning chip `depth` below its highest corner."""
    n = np.asarray(normal, dtype=float)
    n = n if n[2] > 0 else -n
    tilt = tilt_of(n)
    if tilt < MIN_TILT:
        raise ValueError(f"A chip tilted {math.degrees(tilt):.0f} degrees is too flat to pinch")
    facing = n[:2] / np.linalg.norm(n[:2])
    along = depth / math.tan(tilt) + FINGER_CLEARANCE - FIXED_FINGER_FACE
    xyz = (float(top[0] + facing[0] * along), float(top[1] + facing[1] * along), float(top[2] - depth))
    return Pinch(xyz=xyz, jaw_yaw=math.atan2(facing[1], facing[0]) % (2 * math.pi))
```

- [ ] **Step 4: Run them to see them pass**

Run: `uv run pytest tests/test_chips.py -v`
Expected: 5 passed

- [ ] **Step 5: Commit**

```bash
git add skills/chips.py tests/test_chips.py
git commit -m "feat(chips): pinch geometry for a leaning Dorito"
```

### Task 4: choosing which chip, and guessing its facing on the real arm

**Files:**
- Modify: `skills/chips.py`
- Modify: `tests/test_chips.py`

- [ ] **Step 1: Write the failing tests** (append to `tests/test_chips.py`)

```python
def test_rank_chips_skips_flat_chips_and_chips_outside_the_pile():
    near = (0.24, -0.05, 0.02)
    leaning = ((0.24, -0.05, 0.03), _normal(40, 0))
    flat = ((0.24, -0.05, 0.05), _normal(5, 0))
    far = ((0.10, 0.10, 0.06), _normal(40, 0))
    assert chips.rank_chips([flat, far, leaning], near) == [leaning]


def test_rank_chips_prefers_high_corners_near_the_food_point():
    near = (0.24, -0.05, 0.02)
    low_centre = ((0.24, -0.05, 0.030), _normal(40, 0))
    high_centre = ((0.245, -0.05, 0.040), _normal(40, 0))
    high_edge = ((0.285, -0.05, 0.042), _normal(40, 0))  # 4.5 cm out costs 13.5 mm
    assert chips.rank_chips([low_centre, high_edge, high_centre], near) == [high_centre, low_centre, high_edge]


def test_guessed_normals_face_the_arm_base_first_then_sideways():
    normals = chips.guessed_normals((0.24, 0.0, 0.03))
    assert [round(math.degrees(math.atan2(n[1], n[0]))) % 360 for n in normals] == [180, 90, 270]
    for n in normals:
        assert math.degrees(chips.tilt_of(n)) == pytest.approx(math.degrees(chips.ASSUMED_TILT))
        assert math.hypot(*n) == pytest.approx(1.0)


def test_lifted_spots_any_chip_whose_top_rose():
    before = {"chip_1": (0.2, 0.0, 0.03), "chip_2": (0.2, 0.0, 0.02)}
    assert chips.lifted(before, {"chip_1": (0.2, 0.0, 0.03), "chip_2": (0.15, 0.06, 0.12)}) == ["chip_2"]
    assert chips.lifted(before, before) == []
```

- [ ] **Step 2: Run them to see them fail**

Run: `uv run pytest tests/test_chips.py -v`
Expected: the 4 new tests FAIL with `AttributeError` (`rank_chips`, `guessed_normals`, `ASSUMED_TILT`, `lifted`)

- [ ] **Step 3: Implement** (add to `skills/chips.py`)

```python
PILE_RADIUS = 0.06  # chips this close to the food's point, in XY, belong to its heap
DISTANCE_PENALTY = 0.3  # metres of corner height a chip loses per metre it lies from the food's point
ASSUMED_TILT = math.radians(45)  # real arm: the lean assumed when nothing measured it
HELD_RISE = 0.03  # sim: a chip whose top rose this much is in the jaws

Chip = tuple[Vec3, Vec3]  # (highest corner, face normal)


def rank_chips(chips: list[Chip], near: Vec3) -> list[Chip]:
    """Leaning chips in the food's heap, best first: high corners close to the food's point."""

    def distance(chip: Chip) -> float:
        return math.hypot(chip[0][0] - near[0], chip[0][1] - near[1])

    usable = [c for c in chips if tilt_of(c[1]) >= MIN_TILT and distance(c) <= PILE_RADIUS]
    return sorted(usable, key=lambda c: c[0][2] - DISTANCE_PENALTY * distance(c), reverse=True)


def guessed_normals(top: Vec3) -> list[Vec3]:
    """Real arm, chip facing unknown: upper face toward the arm base, then to either side."""
    inward = math.atan2(-top[1], -top[0])
    normals = []
    for turn in (0.0, -math.pi / 2, math.pi / 2):
        facing = inward + turn
        normals.append(
            (
                math.sin(ASSUMED_TILT) * math.cos(facing),
                math.sin(ASSUMED_TILT) * math.sin(facing),
                math.cos(ASSUMED_TILT),
            )
        )
    return normals


def lifted(before: dict[str, Vec3], after: dict[str, Vec3]) -> list[str]:
    """Chips whose top rose at least HELD_RISE between the two readings."""
    return [name for name, top in after.items() if name in before and top[2] - before[name][2] >= HELD_RISE]
```

Turning by −90° then +90° from facing the base (180°) gives 90° then 270°, matching the test.

- [ ] **Step 4: Run them to see them pass**

Run: `uv run pytest tests/test_chips.py -v`
Expected: 9 passed

- [ ] **Step 5: Commit**

```bash
git add skills/chips.py tests/test_chips.py
git commit -m "feat(chips): choose a leaning chip; guess its facing on the real arm"
```

### Task 5: pick, release, stow

**Files:**
- Modify: `skills/chips.py`

- [ ] **Step 1: Replace the stubs** with the motion code (the module docstring explains the technique):

```python
GRIP_DEPTHS = (0.005, 0.008)  # fingertips below the corner: shallow takes one chip; the retry goes deeper
PINCH_OPENING = 0.35  # about 4 cm between the fingertips on the way down
RELEASE_OPENING = 0.35
TOP_DOWN_CEILING = 0.06  # pointing down, the jaws can't reach much higher than this over the bowl
LIFT_HEIGHT = 0.12
MAX_ATTEMPTS = 2  # the spec: retry once, then give up
HELD_MIN_OPENING = 0.02  # real arm without Jev: jaws stopped wider than this have something in them


def _in_sim(ctx: Ctx) -> bool:
    return ctx.camera.startswith("sim_")


def _sim_chips() -> dict[str, Chip]:
    from sim import truth  # noqa: PLC0415  sim only

    state = truth.read_state()
    names = sorted(n for n in state["bodies"] if truth.label_of(n) == "chip")
    return {n: (top, tuple(state["axes"][n])) for n, top in zip(names, truth.top_xyz("chip"), strict=True)}


def _candidates(ctx: Ctx, food: Food) -> list[Chip]:
    if _in_sim(ctx):
        return rank_chips(list(_sim_chips().values()), food.xyz)
    return [(food.xyz, normal) for normal in guessed_normals(food.xyz)]


async def _held(ctx: Ctx, before: dict[str, Vec3]) -> bool:
    opening = (await ctx.station.arm(ctx.arm_name).state()).gripper_opening
    if _in_sim(ctx):
        rose = lifted(before, {n: c[0] for n, c in _sim_chips().items()})
        print(f"chips: jaws at {opening:.3f}; lifted {rose or 'nothing'}")
        return bool(rose)
    try:
        held = jev.held(await wrist_jpeg(ctx)) >= 0.5
    except NotImplementedError:
        held = opening > HELD_MIN_OPENING
    print(f"chips: jaws at {opening:.3f}; held={held}")
    return held


async def _try(ctx: Ctx, grip: Pinch, top: Vec3) -> bool:
    """Down beside the corner, pinch, lift clear of the bowl. False if the pose is out of reach."""
    await gripper(ctx, PINCH_OPENING)
    above = Pose((grip.xyz[0], grip.xyz[1], max(min(top[2] + HOVER_ABOVE, TOP_DOWN_CEILING), grip.xyz[2])), "down", grip.jaw_yaw)
    if not await move_to(ctx, above) or not await move_to(ctx, Pose(grip.xyz, "down", grip.jaw_yaw), speed=SLOW):
        return False
    await gripper(ctx, 0.0)
    await slide(ctx, (0.0, 0.0, 0.02))
    return await move_to(ctx, (grip.xyz[0], grip.xyz[1], LIFT_HEIGHT), speed=SLOW)


async def pick(ctx: Ctx, food: Food) -> bool:
    attempts = 0
    for top, normal in _candidates(ctx, food):
        for depth in GRIP_DEPTHS:
            grip = pinch(top, normal, depth)
            before = {n: c[0] for n, c in _sim_chips().items()} if _in_sim(ctx) else {}
            print(f"chips: corner {np.round(top, 3)}, yaw {math.degrees(grip.jaw_yaw):.0f}, {depth * 1000:.0f} mm down")
            if not await _try(ctx, grip, top):
                break  # this chip's facing is out of reach; try the next chip
            attempts += 1
            if await _held(ctx, before):
                return await move_to(ctx, CARRY, speed=SLOW)
            if attempts >= MAX_ATTEMPTS:
                await move_to(ctx, SURVEY)
                return False
    await move_to(ctx, SURVEY)
    return False


async def release(ctx: Ctx) -> None:
    """Open just enough to drop the chip; the jaws barely need to move at the mouth."""
    await gripper(ctx, RELEASE_OPENING)


async def stow(ctx: Ctx) -> None:
    """Bare gripper: nothing to put away."""
    return None
```

Imports for this task: `from common import jev`, `from common.motion import gripper, move_to, slide, wrist_jpeg`, `from common.poses import CARRY, HOVER_ABOVE, SLOW, SURVEY, Pose, Vec3`, `from common.ctx import Ctx`, `from common.scene_map import Food`.

- [ ] **Step 2: Unit tests still pass**

Run: `uv run pytest -q`
Expected: all pass

- [ ] **Step 3: Commit**

```bash
git add skills/chips.py
git commit -m "feat(chips): pick a Dorito with the bare gripper"
```

### Task 6: verify in the sim

- [ ] **Step 1:** Start a fresh sim: `sim/start.sh` (wait for `Sim ready`).
- [ ] **Step 2:** `uv run python -m tools.try_part chips`
Expected: every fixed move `ok`, `skills.chips.pick returned True`, a `chips: ... lifted ['chip_N']` line with one chip, release and stow `done`, "All fixed moves ran."
- [ ] **Step 3:** Repeat Steps 1–2 three times on fresh sims. Record picks, chips per pick, and attempts.
- [ ] **Step 4:** Re-seed the drop (`random.Random(11)` and `random.Random(23)` in a scratch copy of the generator, not committed), restart, and rerun try_part, so the skill isn't tuned to one heap. Put the seed-7 scene back afterwards.
- [ ] **Step 5:** `uv run python -m tools.check_scan` still passes.

### Task 7: spec

- [ ] Replace the spec's "4. Chips" section and the tongs mentions in "Hardware and table" and in the gripper-force note: Doritos picked with the bare gripper by pinching a leaning chip's highest corner, `stow` does nothing, and the tongs are no longer used. Commit with `docs: chips use the bare gripper`.

---

## Real-arm run sheet (one 20-minute slot)

Run everything from the worktree: `cd .worktrees/chips` (branch `feat/chips`). `GEMINI_API_KEY` is read
from the repo's `.env`.

1. **Stop every sim.** Only one station can run (port 8792).
2. **Start the station.** Support the arm, keep the power switch in reach, plug in USB and power it on,
   then run `real/start.sh`.
3. **Camera.** In a second terminal, run `uv run hebbian-rua camera list` and check that `wrist` is listed.
   If not, see the README ("Run on the real arm", step 3).
4. **Jaws.** Run `uv run hebbian-rua enable arm`, then `uv run hebbian-rua gripper arm 1.0`, `0.26`, `0.0`. Expect
   about 119° open, about 4 cm between the fingertips at 0.26, and the fingers meeting at 0.0.
5. **Bowl.** Put the bowl of Doritos where the sim's bowl is: about 24 cm forward, 5 cm to the right
   (X 0.24, Y −0.05). Stir it so several chips lean.
6. **Scan only.** Run `uv run python -m tools.check_scan --gemini`. Ignore the "true" columns: they read
   `sim/truth.py` and will fail without the sim. Watch the calibration lines and that the chips appear.
   If this step is too fiddly, skip to 7, which prints the same list.
7. **Pick.** Run `uv run python -m tools.try_part chips --scan`, with a hand on the power switch. Note:
   - the food list from the scan (do the chip positions look right?)
   - `chips: Gemini marked N chips; measured …` (how many chips measured, and their tilt)
   - each `chips: top …, yaw …, N mm down` and where the jaws stopped
8. **Force.** RUA's default grip force is `force_fraction = 0.1`. If chips slide out, try adding
   `force_fraction = 0.15` under `[gripper]` in `arms/5CBC432354/setup.toml`. Check it took effect
   with `uv run rua config --profile auto --arm arm --so101-config-directory $PWD`, which needs the arm
   plugged in and must show the new value. Restart `real/start.sh`. Raise it in steps of 0.05, and stop
   before a chip cracks.
9. **Held check.** Jev isn't wired up yet, so "held" means the jaws stopped wider than
   `HELD_MIN_GAP = 0.001` m of fingertip gap. Compare the printed `jaws at` value with a chip and without one, and set
   the threshold between them.

Values to tune in `skills/chips.py`: `GRIP_DEPTHS`, `HELD_MIN_GAP`, `PINCH_OPENING`, `FINGER_CLEARANCE`.
