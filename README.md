# Feeding robot

An SO-101 arm that feeds a person fruit, fries and chips. Gemini 4 decides what to offer, Jev makes the quick yes/no calls, and the RUA SDK moves the arm. Read the spec first: [docs/feeding-robot-spec.md](docs/feeding-robot-spec.md).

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

## Try your part

```sh
uv run python -m tools.try_part fruit       # also fries, chips, feed
uv run python -m tools.try_part fruit --label melon_cube
uv run python -m tools.try_part chips --xyz 0.24 -0.05 0.01   # real arm: a tape-measured position
uv run pytest
```

Food parts run HOME → HOVER → `pick` → CARRY → AIR → `release` → `stow` → HOME. Feed runs with an empty gripper. Functions that aren't built yet are reported and skipped.

## Who owns what

| Part | Files |
|---|---|
| Mouth | `face/mouth.py`, `face/locate.py`, `skills/feed.py`, `common/tts.py`, `main.py` |
| Fries | `skills/fries.py` |
| Fruits | `skills/fruit.py` |
| Chips | `skills/chips.py` |
| Shared (announce changes) | `common/`, `sim/`, `tools/` |

Parts never import each other. In the sim, use `sim.truth` (`food_xyz`, `face_xyz`, `mouth_open`, `bite_count`) or `common.scene_map.from_sim_truth()` until the camera code lands. Use `common.motion` for every move, so reach is checked before the arm moves.

## Things the sim taught us

1. Pointing straight down, the jaws reach only 6 to 8 cm above the table in the food zone.
2. Toward the person, the arm can only point along a line out from its base. Let the solver choose the angle there.
3. From the rest pose, lift straight up first, because the fingers start almost on the table.
4. The sim can't test grip force or crushing. Tune that on the real arm.
