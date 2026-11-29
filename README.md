# Feeding robot

An SO-101 arm that feeds a person fruit, fries, chips and rice. Gemini 4 decides what to offer, Jev makes the quick yes/no calls, and the RUA SDK moves the arm. Read the spec first: [docs/feeding-robot-spec.md](docs/feeding-robot-spec.md).

## Setup (once)

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then:

```sh
git clone git@github.com:XuanHanTan/rua-hackathon-2026.git
cd rua-hackathon-2026
uv sync
cp .env.example .env    # add GEMINI_API_KEY and TYPESAFE_API_KEY
```

Everything installs into `.venv` and `sim/.venv`, so deleting the folder removes it all.

## Run the sim

```sh
sim/start.sh            # headless
sim/start.sh --viewer   # with a live MuJoCo window: space toggles mouth open, B is a bite
```

The first start downloads the SO-101 model, which takes about a minute. Wait for `Sim ready`. Ctrl-C stops both processes. Only one sim or station can run at a time, because they share port 8792.

To see what the wrist camera sees:

```sh
cd sim && uv run hebbian-rua camera snapshot sim_wrist --out wrist.jpg
```

## Rice

A spoon is taped to the outside of the gripper's fixed finger (the one that doesn't move when it opens), tilted toward the fingers with the eating side facing them, on a block that holds it out from the finger. `sim/spoon.py` holds the mount (`MOUNT`), and the sim, the arm maths and `tools/spoon_lab.py` all use it. Because RUA aims the jaws, the rice part solves joints for the spoon itself (`skills/spoon_ik.py`) and keeps it level from the moment rice is on it.

```sh
sim/start.sh --rice --viewer                         # spoon on the finger, a bowl of rice
uv run python -m tools.try_part rice --mouth         # scoop, then up to the sim's mouth and back
uv run python -m tools.try_part rice --xyz 0.27 0.14 0.035   # real arm: the rice's top, tape-measured
```

On the real arm, Gemini picks the scoop spot from the hover and Jev checks the spoon ("rice on the spoon?", then "spoon empty?"). In the sim, the exact rice position and a grain count stand in for them (`RICE_USE_GEMINI=1` asks Gemini anyway). `feed` and the offer menu use the rice part's `hover`, `carry_to` and `eaten` hooks when a part has them.

## Try your part

```sh
uv run python -m tools.try_part fruit       # also fries, chips, rice, feed
uv run python -m tools.try_part fruit --label melon_cube
uv run python -m tools.try_part chips --xyz 0.24 -0.05 0.01   # real arm: a tape-measured position
uv run pytest
```

Food parts run HOME → HOVER → `pick` → CARRY → AIR → `release` → `stow` → HOME. Feed runs with an empty gripper. Functions that aren't built yet are reported and skipped.

## Check the camera code in the sim

```sh
uv run python -m tools.check_scan
```

This runs the startup self-calibration and a scan, then compares every food, the tongs and the mouth with the sim's true positions. It exits non-zero if anything is out of tolerance. Run it after any change to `common/`.

## Run on the real arm

The venue arm's calibration is committed under `arms/5CBC432354/`, and RUA finds it by the arm's USB serial number. Nobody reruns the SO-101 setup tool.

1. Stop any sim (only one station can run). Support the arm, keep its power switch in reach, plug in its USB, and power it on.
2. Start the station:

   ```sh
   real/start.sh
   ```

3. In a second terminal, check the wrist camera shows up as `wrist`:

   ```sh
   uv run hebbian-rua camera list
   ```

   If it doesn't, stop the station, run `uv run rua camera-devices`, and restart with `real/start.sh --camera wrist=N`. To make it automatic for everyone, put the camera's selector in `arms/5CBC432354/cameras.toml` as `wrist = "VENDOR:PRODUCT:SERIAL"` and commit it.
4. Try your part with a tape-measured food position (metres from the arm base, +X forward, +Y left):

   ```sh
   uv run python -m tools.try_part fruit --xyz 0.20 0.06 0.03
   ```

The first move out of the rest pose is slow on purpose. The venue arm's calibration gives `wrist_flex` a range of 0.71 to 3.87 rad, while the arm model allows -1.66 to 1.66. The first person on the arm should check that the arm's pose matches the model before trusting the camera code.

## Who owns what

| Part | Files |
|---|---|
| Mouth | `face/mouth.py`, `face/locate.py`, `skills/feed.py`, `common/tts.py`, `main.py` |
| Fries | `skills/fries.py` |
| Fruits | `skills/fruit.py` |
| Chips | `skills/chips.py` |
| Rice | `skills/rice.py`, `skills/spoon_ik.py`, `sim/spoon.py`, `sim/rice.py` |
| Shared (announce changes) | `common/`, `sim/`, `tools/`, `real/`, `arms/` |

Parts never import each other. In the sim, use `sim.truth` (`food_xyz`, `face_xyz`, `mouth_open`, `bite_count`) or `common.scene_map.from_sim_truth()` until the camera code lands. Use `common.motion` for every move, so reach is checked before the arm moves. Once a part needs real positions, run `common.startup.calibrate` then `common.scene_map.scan` with a detector (see `tools/check_scan.py` for how they fit together).

## Things the sim taught us

1. Pointing straight down, the jaws reach only 6 to 8 cm above the table in the food zone.
2. Toward the person, the arm can only point along a line out from its base. Let the solver choose the angle there.
3. From the rest pose, lift straight up first, because the fingers start almost on the table.
4. The sim can't test grip force or crushing. Tune that on the real arm.
