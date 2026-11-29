"""The rice bowl for `sim/start.sh --rice`: clumps of rice on a raised false floor in a bowl.

The false floor lets a couple of hundred clumps make a pile about 1 cm deep. Hundreds of touching clumps need
the CG solver and pyramidal cones to run faster than real time; applied only with --rice.
"""

import hashlib
from pathlib import Path

import numpy as np
from mujoco_runtime import mujoco

RICE_BOWL_XY = (0.27, 0.14)
RICE_BOWL_RADIUS = 0.045
RICE_FLOOR = 0.016  # top of the false floor
RICE_BOWL_RIM = 0.040
BOWL_PURPLE = (0.55, 0.3, 0.75, 1)  # not the chips bowl's blue, so the colour detectors tell them apart
GRAIN_RADIUS = 0.0025  # capsule clumps of a few grains, 13 x 5 mm
GRAIN_HALF_LENGTH = 0.004
GRAIN_FRICTION = 1.0
GRAIN_COUNT = 200
GRAIN_PREFIX = "rice_"
SPACER_GREY = (0.25, 0.25, 0.27, 1)
SPOON_ONLY = 2  # collision bit the spoon and the grains share; grains also keep the default bit
CACHE = Path(__file__).resolve().parent / ".cache"


def add_rice(spec: mujoco.MjSpec, seed: int = 0, sleeve: bool = False) -> None:
    """Add the bowl and its grains to the scene's worldbody. A sleeve walls the bowl up high while grains settle."""
    bx, by = RICE_BOWL_XY
    bowl = spec.worldbody.add_body(name="rice_bowl", pos=[bx, by, 0])
    bowl.add_geom(name="rice_bowl_floor", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                  size=[RICE_BOWL_RADIUS, RICE_FLOOR / 2], pos=[0, 0, RICE_FLOOR / 2], rgba=BOWL_PURPLE)
    walls = 20
    segment = RICE_BOWL_RADIUS * np.tan(np.pi / walls) * 1.1
    for k in range(walls):
        a = 2 * np.pi * k / walls
        ring = [(RICE_BOWL_RADIUS + 0.002) * np.cos(a), (RICE_BOWL_RADIUS + 0.002) * np.sin(a)]
        bowl.add_geom(name=f"rice_bowl_wall_{k}", type=mujoco.mjtGeom.mjGEOM_BOX,
                      size=[0.002, segment, RICE_BOWL_RIM / 2], pos=[*ring, RICE_BOWL_RIM / 2],
                      euler=[0, 0, np.degrees(a)], rgba=BOWL_PURPLE)
        if sleeve:
            bowl.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.002, segment, 0.1], pos=[*ring, 0.1],
                          euler=[0, 0, np.degrees(a)])

    rng = np.random.default_rng(seed)
    pitch = 2.1 * (GRAIN_RADIUS + GRAIN_HALF_LENGTH)
    radius = RICE_BOWL_RADIUS - GRAIN_RADIUS - GRAIN_HALF_LENGTH - 0.001
    lattice = [(gx, gy) for gx in np.arange(-radius, radius + 1e-9, pitch) for gy in np.arange(-radius, radius + 1e-9, pitch)
               if gx * gx + gy * gy <= radius * radius]
    for i in range(GRAIN_COUNT):
        gx, gy = lattice[i % len(lattice)]
        z = RICE_FLOOR + GRAIN_RADIUS + GRAIN_HALF_LENGTH + 0.001 + (i // len(lattice)) * pitch
        grain = spec.worldbody.add_body(name=f"{GRAIN_PREFIX}{i}", pos=[bx + gx + rng.uniform(-5e-4, 5e-4), by + gy, z])
        grain.add_freejoint()
        grain.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[GRAIN_RADIUS, GRAIN_HALF_LENGTH], density=1500,
                       euler=rng.uniform(0, 180, 3), friction=[GRAIN_FRICTION, 0.005, 0.0001], condim=3,
                       contype=1 | SPOON_ONLY, conaffinity=1 | SPOON_ONLY, rgba=[0.98, 0.97, 0.9, 1])


def use_rice_solver(model: mujoco.MjModel) -> None:
    model.opt.solver = mujoco.mjtSolver.mjSOL_CG
    model.opt.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
    model.opt.impratio = 1.0
    model.opt.iterations = 30
    model.opt.tolerance = 1e-6


def grain_ids(model: mujoco.MjModel) -> list[int]:
    return [i for i in range(model.nbody) if model.body(i).name.startswith(GRAIN_PREFIX) and model.body(i).name != "rice_bowl"]


def settled_grains(seed: int = 0, seconds: float = 2.0) -> np.ndarray:
    """Each grain's free-joint qpos (GRAIN_COUNT x 7) after falling into the bowl, in a bowl-only model.

    Cached in sim/.cache, keyed on the bowl and grain settings.
    """
    key = repr((RICE_BOWL_XY, RICE_BOWL_RADIUS, RICE_FLOOR, RICE_BOWL_RIM, GRAIN_RADIUS, GRAIN_HALF_LENGTH,
                GRAIN_FRICTION, GRAIN_COUNT, seed, seconds))
    path = CACHE / f"rice_{hashlib.sha1(key.encode()).hexdigest()[:12]}.npy"
    if path.is_file():
        return np.load(path)
    spec = mujoco.MjSpec()
    spec.option.timestep = 0.002
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05])
    add_rice(spec, seed, sleeve=True)
    model = spec.compile()
    use_rice_solver(model)
    data = mujoco.MjData(model)
    for _ in range(int(seconds / model.opt.timestep)):
        mujoco.mj_step(model, data)
    qpos = np.array([data.qpos[model.jnt_qposadr[model.body_jntadr[i]]:][:7] for i in grain_ids(model)])
    CACHE.mkdir(exist_ok=True)
    np.save(path, qpos)
    return qpos


def place_grains(model: mujoco.MjModel, data: mujoco.MjData, qpos: np.ndarray) -> None:
    for i, q in zip(grain_ids(model), qpos, strict=True):
        joint = model.body_jntadr[i]
        data.qpos[model.jnt_qposadr[joint] : model.jnt_qposadr[joint] + 7] = q
        data.qvel[model.jnt_dofadr[joint] : model.jnt_dofadr[joint] + 6] = 0
