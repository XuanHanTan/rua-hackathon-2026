# Feeding robot spec

Hebbian x Gemini Robotics hackathon, Sun 29 Nov 2026. One SO-101 arm with a wrist camera, the RUA SDK and Gemini 4 are required. Submission is due at 17:00: a one-line team background, one paragraph, a public 1-minute YouTube demo and the GitHub link.

## What it does

A person sits at the arm's left with fruit, fries and chips on the table in front of the arm. They open their mouth to start. The arm hovers over each food in turn while a voice offers it ("grape?"). Closing and reopening the mouth during a hover picks that food. The arm picks it up, finds the person's face with its wrist camera, brings the food to just in front of their mouth, and lets go once they bite. There's no speech input and no hands.

Gemini decides what's on the table, the offer order and what to say. Jev makes the quick yes/no calls. Plain Python and geometry measure everything in metres and move the arm. The arm calibrates itself at startup, so nothing is measured by hand.

## Goals, non-goals, anti-goals

Goals:

1. The full loop runs reliably on the real arm for all three foods.
2. Gemini's decisions are visible: spoken and printed.
3. It starts up with no manual calibration.
4. Every teammate can build and test their part in sim.

Non-goals: speech recognition, a dense 3D model or point cloud, learned depth models, training anything, and any camera other than the wrist camera and the laptop webcam.

Anti-goals:

1. The arm touching or pushing into the face.
2. A demo that only works in sim.
3. Gemini or Jev in a place that makes motion slow or jerky.

## Approaches considered

1. **Fixed overhead camera plus a homography.** Dropped once the arm turned out to have a wrist camera. A stand that gets nudged breaks calibration.
2. **Calibration board or markers on the table.** Dropped. The arm's own model gives the camera position, and the startup slide measures the lens, so no props are needed.
3. **Learned depth or 3D reconstruction (Depth Anything, VGGT, Gaussians).** Dropped. These are centimetres off, slow on a Mac, and the arm only needs a few target points.
4. **The LLM steering the arm step by step.** Dropped. It's slow and unreliable in published demos.
5. **Chosen:** the wrist camera's position comes from the arm model, the lens and object heights come from a sideways slide at startup, every pixel becomes metres by geometry, and Gemini and Jev only decide.

## Hardware and table

1. SO-101 arm, base clamped on the same table as the food. RUA treats the surface under the base as Z = 0.
2. The wrist camera on the gripper, looking slightly down toward the claw.
3. The laptop webcam, diagonally in front of the person, 40 to 60 cm from their face at face height. Used only for mouth open/closed.
4. In front of the arm, roughly X 0.14 to 0.25 m and Y -0.10 to 0.10 m: a plate of fruit, a cup of upright fries, a bowl of chips, and the chip tongs in a stand on the arm's right (-Y).
5. The person sits on the arm's left (+Y).
6. The phone is only for filming the video.

Frame: metres, +X forward from the base, +Y left, +Z up (RUA's convention).

## Tech used

| Piece | Tech |
|---|---|
| Arm control | RUA SDK `hebbian-rua==0.1.11`: `StationClient`, `holding_lease`, `preview_pose`, `move_to_pose`, `set_gripper`, `arm.state()` |
| Sim | RUA's MuJoCo example (`mujoco>=3.17`) copied into `sim/`, with food, tongs and a head added |
| Camera pose | The same MuJoCo arm model, used as a calculator: set the real joint angles, read the wrist camera's position and direction |
| Geometry | numpy and OpenCV: `phaseCorrelate` (lens and orientation), `matchTemplate` (object heights), ray maths |
| Planner | Gemini 4 `gemini-4-hydrogen` via `google-genai`, thinking level low, JSON output |
| Fast decisions | Jev `POST https://api.typesafe.ai/v1/systemone` via `httpx` (docs: docs.typesafe.ai). Header `TypeSafe-Danger-Zone-Images: true`. Model `jev-latest`, after confirming it takes images via `GET /v1/models`. Image as base64 in `assets`, referenced from `state`. Each image side must be 280 to 1568 px. A `noul` question returns `{"noul": p}`, a probability from 0 to 1. Latency with images isn't published, so measure it. |
| Face | MediaPipe Face Landmarker: laptop for open/closed, wrist camera for face position |
| Voice | macOS `say` | or elevenlabs 
| Env | One uv project at the repo root. `sim/` keeps its own uv project. Deleting the folders removes everything. |

Keys: `GEMINI_API_KEY` and `TYPESAFE_API_KEY` in `.env`, never committed.

## How it works

### Measured reach (from the sim)

1. Pointing straight down, the jaws reach only 6 to 8 cm above the table in the food zone. That's why HOVER is 4 cm, the fries cup is short (3.5 cm rim), and tall things must be grasped at an angle.
2. Toward the person the arm can only point along a line out from its base (5 joints, no sideways wrist). Let the solver choose the angle there: `move_to(ctx, xyz)` with no approach.
3. The wrist image is rotated by the wrist roll. Gemini doesn't mind. For MediaPipe, choose a jaw yaw that keeps the face upright.
4. The arm's rest pose has the fingers almost on the table. Lift straight up before any other move.
5. SURVEY at (0.17, 0, 0.18), approach (1, 0, -0.8), jaw yaw 3.18 sees the plate, bowl, cup and tongs in one frame with nothing under the claw.
6. The first move out of the rest pose must be slow, or the elbow trips its tracking guard. `common.ctx.connect` does this.

### Named poses

Poses are positions in metres plus a gripper direction, never hard-coded joint angles. `move_to_pose` solves the joints and `preview_pose` checks reachability first.

| Pose | What |
|---|---|
| HOME | Tucked back, out of the way |
| SURVEY | As high as reachable over the middle of the food zone, camera pointing down. Found at startup. |
| HOVER(food) | 4 cm above a food, pointing down. Used both for offering and as the start of picking. |
| GRASP(food) | At the food's grasp height |
| CARRY | Food lifted 15 cm, near the arm |
| FACE_APPROACH | Food held toward the person, about 10 cm from their face, camera seeing them. Found at startup. |
| BITE_POINT | 4 to 5 cm in front of the mouth, measured live each feed and kept inside the safety box |

Speeds: up to 1.0 rad/s away from the face. Within 25 cm of the face, 0.25 rad/s, in steps of 2 cm or less. RUA moves each joint rather than the gripper in a straight line, so short steps keep the path close to straight.

Every photo that gets measured is taken with the arm fully stopped and 0.3 s of settling, because RUA's camera frames and arm state aren't time-synced.

### Turning a pixel into metres

1. Camera pose: read the joint angles from `arm.state()`, set them on the MuJoCo arm model, and read the wrist camera's position and direction.
2. Lens: the focal length in pixels and the image orientation come from startup step 2.
3. A pixel gives a ray from the camera. The ray meets the object's height `h` at one point, and that point is its XYZ.

The face is the one exception. Its distance along the ray comes from face size: adult eyes are about 6.3 cm apart, so `distance ≈ focal × 0.063 / eye_gap_pixels`.

### Startup self-calibration (about 30 s, automatic, `common/startup.py`)

The arm has 5 joints and no sideways wrist, so it can only keep the gripper's angle while moving in the vertical plane through the shoulder. Every multi-view step therefore uses steps along the arm's reach and up or down, plus one small shoulder pan for sideways parallax. Every camera pose comes from the joint angles through the arm model.

1. **Survey pose.** Take the first entry of `poses.SURVEY_CANDIDATES` that the planner says is reachable. Nothing moves. Each candidate is a position, an approach and a jaw yaw (the yaw also rolls the wrist image), chosen with the camera model so the whole food zone is in view with nothing under the claw. The sim uses (0.17, 0, 0.18), approach (1, 0, -0.8), yaw 3.18.
2. **Lens.** Photograph at SURVEY, after a 3 cm step along the reach, after a 3 cm step down, and after a 0.2 rad pan. Track corners across the photos. `geometry.choose_lens` finds the focal length and image flip under which every corner triangulates consistently, assuming nothing about where the corners are. Most texture sits on food, not the table. Small moves only loosely fix the focal length, so the modelled lens is kept unless the views clearly disagree with it.
3. **Face.** From FACE_APPROACH, take the same set of views toward the seat, find the mouth in each, and triangulate it. FACE_APPROACH becomes the point 9 cm back from the mouth toward the arm. The mouth finder is passed in: MediaPipe on the real arm, a colour finder in the sim. Without a measured face the robot doesn't feed.

The scan (`scene_map.scan`) repeats the survey views each time. The detector (Gemini on the real arm) marks each item in the first view. Template matching finds it in the others, and the views are triangulated. An item that can't be matched falls back to its kind's default height (`poses.DEFAULT_HEIGHT`). The tongs come out of the same scan into `fixed.tongs`. `scene_map.refine` re-finds a food from a hover pose and corrects its X and Y.

Verified in the sim with `uv run python -m tools.check_scan` against `sim/truth.py`, three fresh runs. Fruit, fries and chips come out within 2 to 8 mm, the mouth within 3 mm, and the tongs within 23 mm (the sim's colour detector takes the middle of a 10 cm object).

### The scene map

Rebuilt by every scan. It's JSON, shared by everyone:

```json
{
  "survey": { "height_m": 0.30, "focal_px": 512.0, "image_flip": "none" },
  "fixed": { "face_approach": [0.14, 0.18, 0.22], "mouth_at_startup": [0.12, 0.30, 0.25], "tongs": [0.18, -0.16, 0.08] },
  "foods": [
    { "id": 1, "label": "grape", "kind": "fruit", "xyz": [0.21, 0.07, 0.025], "pixel": [233, 410] },
    { "id": 3, "label": "chip", "kind": "chip", "xyz": [0.22, -0.08, 0.05], "pixel": [301, 122] }
  ]
}
```

### One round

1. **Waiting.** The arm sits at SURVEY. It scans on arrival and again every 15 s. Gemini call 1 (detect): photo in, labels and points out. The geometry produces the scene map. Gemini call 2 (plan): the scene map as text in, offer order, a line for each offer and a greeting out.
2. **Start.** The laptop sees the mouth held open for 0.5 s. The greeting is spoken.
3. **Offer.** For each food in Gemini's order: move to HOVER(food), speak its line, hold for 3 s. A mouth close-then-open during that hold picks it. If a full round passes with no pick, return to waiting.
4. **Pick (food owner's skill).** At HOVER, stop and take a close-up. Gemini points at the food again, and the same geometry gives a small XY correction. Descend slowly to GRASP. Jev answers "between the jaws?" from the wrist frame, and on yes the gripper closes. Lift to CARRY. Jev answers "held?". On no, retry once, then return to SURVEY.
5. **To the face.** Move to FACE_APPROACH and stop. Find the face in the wrist frame and compute BITE_POINT. If no face is found, or BITE_POINT falls outside the safety box, wait up to 5 s and look again, then give up, say so, and go back with the food.
6. **Approach.** Move slowly in 2 cm steps. Look again halfway and recompute BITE_POINT.
7. **Bite.** Hold still. It's a bite once the laptop sees the mouth close and Jev ("bitten?") agrees from the wrist frame. Then call the skill's `release`.
8. **Back.** Retreat slowly the same way to FACE_APPROACH, call the skill's `stow` (tongs back on the stand for chips), and return to SURVEY to rescan.

### Safety

1. Safety box: BITE_POINT must lie within ±8 cm of the face found at startup. Otherwise use the default spot.
2. The target is always 4 to 5 cm in front of the mouth, never the mouth itself.
3. Slow speed and short steps within 25 cm of the face.
4. If the face jumps more than 5 cm between looks, disappears, or there's no bite within 10 s, retreat with the food.
5. Grip force is one value for all foods, `[gripper] force_fraction` in `profiles/team.toml`, because RUA can't change it while running. We run the station ourselves, so we set it. Tune it high enough to squeeze the tongs. Delicate foods are protected by position instead of force: each skill closes `set_gripper` only to an opening just below the food's width, never fully shut.
6. A keyboard key always triggers retreat and stop.

## Code layout and contracts

```
.env                      GEMINI_API_KEY, TYPESAFE_API_KEY (gitignored)
pyproject.toml            hebbian-rua==0.1.11, mujoco, opencv-python, numpy, mediapipe, google-genai, httpx
arms/5CBC432354/           the venue arm's RUA calibration (setup.toml, calibration.json)
real/start.sh             starts the station for the real arm, finding it through arms/
common/
  ctx.py                  Ctx and connect(): station, lease, enabled arm, wrist camera name
  motion.py               move_to (preview-checked), slide, pan, gripper, settle, wrist_jpeg, tool_xyz
  poses.py                pose targets, speeds, default heights, safety box
  camera_model.py         joint angles -> wrist camera pose (MuJoCo model); capture(ctx) -> Frame
  geometry.py             pixel rays, projection, triangulation, lens fitting
  startup.py              calibrate(ctx, find_mouth_pixel) -> Calibration
  scene_map.py            scan(ctx, calibration, detect) -> SceneMap, refine(ctx, calibration, food, detect)
  gemini.py               detect(jpeg), plan(scene_map), point(jpeg, label)
  jev.py                  between_jaws(jpeg), held(jpeg), bitten(jpeg) -> probability
  tts.py                  say(text), non-blocking
skills/
  fruit.py  fries.py  chips.py     pick(ctx, food) -> bool, release(ctx), stow(ctx)
  feed.py                 feed(ctx, skill) -> bool
face/
  mouth.py                laptop MouthWatcher: is_open, reopened_since(t)
  locate.py               face_xyz(ctx) -> mouth XYZ or None (wrist camera)
main.py                   state machine: WAIT -> OFFER -> PICK -> FEED -> WAIT
sim/                      RUA MuJoCo example plus the food table, tongs and head
  start.sh                starts the station and the sim (--viewer for a live window)
  food_scene.xml          the table scene
  truth.py                exact food and face positions from MuJoCo (sim only)
tools/try_part.py         runs one part on its own
tools/check_scan.py       checks calibration and the scan against sim/truth.py
tools/sim_detect.py       colour detectors for the sim scene (stand-ins for Gemini and MediaPipe)
tests/                    uv run pytest
```

A food's `xyz` is a point on the item between its centre and its top, as the camera measures it. A detector is any function from a BGR image to a list of `scene_map.Sighting(label, kind, pixel)`. Gemini's adapter converts its 0 to 1000 points to pixels.

`ctx` holds the lease arm, the station client, the wrist camera name and the current scene map. Every function that moves the arm uses the speeds in `poses.py`.

`pick` starts at HOVER(food) with the gripper open and ends at CARRY holding the food, or at SURVEY returning False. `release` lets go at the mouth. `stow` runs after the retreat. `feed` runs steps 5 to 8 of the round.

`common/` and the contracts above are shared. Announce any change to them before pushing.

Sim stand-ins: the space bar is mouth open, B is bite, and `face/locate.py` returns the head marker's position. Gemini and Jev run on the sim's rendered frames.

## The split

Four people, one part each. Everyone runs the sim on their own laptop, works only in their own files, and tests in sim before booking a slot on the real arm.

### 0. Base sim (one person, before the split)

Builds `sim/`, the RUA MuJoCo example plus the scene: the table, the plate of fruit, the cup of upright fries, the bowl of chips, the tongs in their stand, and a head at the person's seat. It also pushes `pyproject.toml`, `.env.example`, `common/poses.py` with the sim defaults, and empty stubs for every file in the layout with the agreed signatures, so all four parts can start at once.

Step 0 also pushes two things that keep the four parts independent:

1. `sim/truth.py`: `food_xyz(label)` and `face_xyz()` return the exact positions straight from MuJoCo. Every part uses these in sim until the shared perception code exists.
2. `tools/try_part.py <fruit|fries|chips|feed>`: runs one part on its own. For a food it runs HOME → `pick` → CARRY → a fixed spot in the air → `release` → `stow` → HOME. For feed it runs CARRY → `feed` with an empty gripper.

Done when everyone can clone the repo, start the sim, see the food through the wrist camera, and run `try_part.py` against the stubs.

The shared perception code in `common/` (camera model, geometry, startup, scene map, Gemini, Jev) is built by the step 0 person once the scene is pushed. Until it lands, the parts use `sim/truth.py` in sim, or a food placed at a tape-measured spot on the real arm. Every change to `common/` gets announced.

### Keeping the parts independent

1. No part imports another part. Fries, fruits and chips import only `common/`. Mouth imports only `common/` plus the `pick`, `release` and `stow` signatures, never a specific food's code.
2. The parts meet only through the contracts in this doc: a food part ends at CARRY holding the food, and the mouth part starts from CARRY.
3. Each part is tested alone with `tools/try_part.py`, in sim and on the real arm, before the full round.
4. The parts only run together at the 13:30 full-round test, through `main.py`.

### 1. Mouth: opening, closing and moving

Builds: `face/mouth.py`, `face/locate.py`, `skills/feed.py`, `common/tts.py`, and `main.py` with the offer menu.

Done when:

1. Mouth open and close are detected reliably under venue lighting.
2. BITE_POINT is measured and kept inside the safety box.
3. Feed and retreat are smooth and slow near the face.
4. The full round runs from `main.py`.

### 2. Fries

Builds: `skills/fries.py`. Fries stand in a cup. Grasp a fry near its top above the cup rim, pull it straight up, and carry it upright.

Done when it picks one fry at a time reliably on the real arm, without knocking the cup over.

### 3. Fruits

Builds: `skills/fruit.py`. Pick grapes and melon cubes off the plate with the bare gripper, closing only to just under the fruit's width.

Done when each fruit picks reliably on the real arm, and a hover lands within 1 cm after the close-up correction.

### 4. Chips

Builds: `skills/chips.py`. Take the tongs from the stand, grip a chip from the bowl with them, and loosen just enough at the mouth to release the chip without dropping the tongs. Return the tongs to the stand in `stow`.

Done when the chip arrives unbroken and the tongs always end up back in the stand.

### 5. Rice

Builds: `skills/rice.py`, `skills/spoon_ik.py`, `sim/spoon.py`, `sim/rice.py`. A spoon is taped to the outside of the fixed finger, tilted toward the fingers on a block (`sim/spoon.MOUNT`, chosen with `tools/spoon_lab.py`). RUA aims the jaws, so the part solves joints for the spoon on the arm model and sends them with `move_to_joints`. A level spoon can't come within about 18 cm of the arm's base, so the rice bowl sits at least 20 cm out.

`pick` hovers tip-down over the near side of the pile, Gemini points where the rice is deepest, then it digs in, drags outward while levelling, and lifts. Jev answers "rice on the spoon?". On no it scoops again a little to the side, up to three times. From then on every move keeps the spoon level. `release` and `stow` do nothing.

Hooks used by `feed` and the offer menu when a part has them: `hover(ctx, food)`, `carry_to(ctx, xyz, speed=...)` for every move after the pick (the spoon's bowl goes to xyz, level, up to 4 cm lower or 3 cm further out when it can't be level exactly there), and `eaten(ctx)` (Jev "spoon empty?") instead of "bitten?".

Done when a spoonful reaches the mouth level and unspilled on the real arm.

## Timeline

| Time | Milestone |
|---|---|
| 11:15 | Stubs, contracts and the sim scene pushed. Everyone's sim is running. |
| 12:00 | Each part works in sim. Gemini and Jev latency measured with images. |
| 12:30 | Startup self-calibration and scan working on the real arm. |
| 13:30 | The full round on the real arm. |
| 15:30 | Freeze and rehearse. |
| 16:00 | Record the video. |
| 16:45 | Submit. |

Real-arm slots are 20 minutes each, booked in the team chat. Grip tuning goes first.

## Risks and fallbacks

1. **Startup measurements fail** (untextured table, bad slide): use the defaults in `poses.py` and the close-up correction.
2. **Hover is off by more than 1 cm after correction:** run a second close-up pass. If that's not enough, tape four corner markers and switch to marker-based camera pose.
3. **Gemini mislabels or points badly:** draw numbered dots on candidate blobs and ask Gemini for numbers.
4. **Jev is too slow or wrong:** fall back to fixed rules. Gripper closed to the food's width means held, and the mouth closing means bitten.
5. **Face not found on the wrist camera:** don't feed. Ask the person to face the arm and retry. As a last resort, use the startup mouth position and let them lean in.
6. **The venue arm's camera mount differs from RUA's model** (RUA models the TPU soft gripper with the HBVCAM bracket): check this the moment the arm arrives. A different mount adds error that the close-up correction mostly absorbs. If hovers stay more than 1 cm off, the corner markers in risk 2 become the main path.
7. **Lighting shifts:** lock the wrist camera's exposure and white balance at startup.

## If there's time

1. **Sauce dip:** Gemini offers "ketchup with that?" with fries. If picked, dip the fry in a sauce cup at a scanned position before feeding.
2. **Tease:** on the first feed, stop 5 cm short. When the person leans in, pull back 5 cm, Gemini says a cheeky line, then feed for real. The pullback only ever moves away from the face, slowly.
3. **Surprise me:** after a full offer round with no pick, Gemini picks the food and says why.
4. **On-screen panel:** shows Gemini's choices and Jev's answers with their latencies, for the video and the pitch.

## Left to the builders

1. Each food's grasp technique, grasp height offset and gripper values.
2. The Gemini prompts and the wording of the Jev questions.
3. The exact thresholds for mouth open and closed, tuned on the venue's lighting.
