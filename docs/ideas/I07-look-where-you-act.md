# I07 · Look where you act: a foveal second view

**Source:** 🧠 foveal vision (sharp only in a tiny central spot) + eye-hand coordination (people fixate the object they're about to grasp) · **Targets:** partial collapse of small objects, efficiency · **Lit verdict:** Partly done · **Status:** built 2026-12-18 (branch `i07/fovea`); first run `cube-sigreg-idm-fovea-s0`

## Intuition
The brain doesn't process a whole scene in high resolution; that would be energy-ruinous. It sees a blurry periphery plus one sharp spot, and points that spot where the action is. LeWM encodes the full frame at one resolution, and the cube occupies a few patches; that's how it gets dropped (Strohm et al. show the same in SLIM). So give the encoder a second, high-resolution crop centered **where the robot is acting** (around the gripper, or where pixels changed), and fuse the two views.

## Mechanism sketch
- **Where to look:** the gripper's image position, from proprio + camera projection, or from the largest pixel-change region.
- **Encoding:** a small ViT on the crop. Its tokens are concatenated with, or cross-attended into, the global CLS, then the usual projector.
- **Cost:** one extra small encoder pass, on a crop much cheaper than the full frame.

## Lit check (2026-12-17)
- [seq-JEPA](https://arxiv.org/html/2505.03176v3) learns from simulated eye movements / glimpses. Its goal is representation learning, not action-conditioned planning.
- [EyeRobot 2.0](https://arxiv.org/html/2610.03710v1) uses foveated multi-crops at the fixation point; [ActiveVLA](https://arxiv.org/pdf/2601.08325) zooms in actively. Both are *policies*, not world models.
- [ActiveWAM](https://arxiv.org/pdf/2610.01698): a world-action model with camera control. No action-centered crop found.
- [Saccade](https://github.com/AntitheticalElysium/Saccade) (GitHub project): its world model made little use of the extra glimpse detail. That's a warning.
- An action-centered foveal view inside a JEPA world model for planning: not found in a few searches.

## How it could fail
- The world model may ignore the fovea (the Saccade README reports exactly that). The fovea may need its own prediction target, i.e. predict the next *foveal* embedding too.
- Choosing the fixation from the gripper position leaks proprio; choosing it from pixel change is fair but noisier.

## What was built (2026-12-18)

**Switch:** `data.fovea.enabled=true` (off by default). Run-name suffix `-fovea`. Code: `src/jepa_research/fovea.py`.

### The intuition first
On Cube the cube is only about 10-15 px wide in the 224 px frame. LeWM's encoder (ViT-tiny) cuts the frame into 14 x 14 px patches, so the whole cube sits in roughly one patch. A cube turned by 20 degrees looks almost the same as an unturned one at that size, which fits what we measured: plain SIGReg's cube-yaw probe scores R² ≈ -0.14 (no better than guessing). An eye solves this by having a small sharp spot and pointing it at the hand. So each frame now also gives a **zoomed crop around the gripper**. In the crop the cube is about 35-50 px wide, roughly 3 x 3 patches, so its corners and edges become visible to the encoder.

Why look at the *hand*: the hand is where things get done. The IDM failure analysis says most of IDM's must-move failures are "never got hold of the cube" (83% success when the gripper is in contact at the start vs 32% without). So a sharp view of the gripper/cube area is the leading hypothesis.

### Where to look: the hand position, projected into the image
- The recording has the robot's own hand position, `proprio_effector_pos` (metres). The robot always knows where its hand is (proprioception), so this does **not** leak the cube's state.
- A fixed **camera matrix P** (3 x 4) turns a 3-D point into a pixel. P is **computed from the simulator's camera**, not fitted: stable_worldmodel's `OGBCube-v0` renders from camera `front_pixels`, at pos (1.053, -0.014, 0.639) and xyaxes (0, 1, 0, -0.628, 0.001, 0.778), with MuJoCo's default 45° field of view, at 224 x 224. `fovea.camera_matrix()` builds P from these numbers. A test checks that the P in `configs/cube.yaml` matches.
- **Verified on renders** of the env on a laptop (43 random states). The projected corners of the cube give a bounding box that matches the red-pixel box within 0.7 px median on the left, right and bottom edges. The top edge is about 7 px off, because the brightly lit top face isn't "red enough" for the colour mask. Against red-pixel *centroids* the error is about 4 px median, all of it that same downward pull.
- **Check on the real recording** (AWS, not run yet): `python scripts/fit_camera.py --h5 /scratch/cube_single_expert.h5`. It reports the configured P's error and a freshly fitted P (DLT, 12 unknowns by SVD) side by side. Expect a few px for the configured P, for the same top-face reason. An earlier fitted P scored 2.2 px median on centroids. If the configured P is off by much more than ~5 px, the recording's camera differs and the fitted P should be used.
- The centre gets **clamped** so the crop always stays fully inside the frame, and nothing is ever padded.

### How the note is made
```
full frame  -> encoder -> CLS_full  (192 numbers)
fovea crop  -> encoder -> CLS_fovea (192)          same encoder, same weights
projector([CLS_full, CLS_fovea]) -> note (192)
```
- **Shared encoder:** no new big network. The encoder learns to read both zoom levels.
- **Fusion = the existing projector**, with only its first layer widened from 192 to 384 inputs. The note stays 192 numbers, so the predictor, SIGReg, IDM, probes, drift and the planner are all unchanged.
- **The crop is cut inside the model** (`FoveaJEPA.encode`) from the already-normalised frame, using bilinear resampling (`grid_sample`). The model takes a per-frame centre, `fovea_xy` (fractions 0..1 of the frame), next to `pixels`. Training, eval and planning therefore share one crop function, and each only has to supply the hand position. A fovea model asked to encode without `fovea_xy` raises an error; it never silently skips the fovea.
- Defaults: `crop_px: 64` (of 224), enlarged to `out_px: 224`.

### Same everywhere
| Where | Hand position from |
|---|---|
| training (`FrameClips`) | `proprio_effector_pos` at the clip's recorded rows; the `streams.prog` later frame gets its own |
| eval probes (`encode_frames_h5`) | the same column, same rows |
| eval drift clips | the same reader as training |
| planning, current frames (`PlanningFovea`) | the state observation's hand (dims 12:15), then `proprio/effector_pos`. The order matters: after the World resets and `set_state()`s each env to the recorded start, it refreshes only the info keys that are recording columns (`observation` is one, `proprio/effector_pos` is not). Until the first env step, `proprio/effector_pos` still holds the *reset* pose, 28 cm off in the reviewer's repro. Fixed 2026-12-18 and tested on a real `swm.World`. |
| planning, **goal image** | the goal row's **recorded** hand position (`goal_proprio_effector_pos`). LeWM's `get_cost` drops the `goal_` prefix when it encodes the goal, so the goal image is foveated at the goal's own hand. This means the goal uses where the expert's hand was 25 steps later. |

### Works with / refused
- Works with: `aux_loss=idm|bc`, SUR, `streams.slow`, `streams.prog`, `rollout.k > 1` (every frame of the longer clip carries its centre), surprise weights, and the distractor. The distractor is painted on the raw frame in the reader *before* the model cuts the crop, so the fovea sees the square whenever it's near the hand, just as the full frame does. In planning the painter runs first, then the fovea centres are added.
- Refused with a clear error: `data.reader=swm`, `anti_collapse=ema_target` (the EMA copy encodes pixels without the fovea), `evo` (it re-encodes through the bare encoder), and a missing `data.fovea.P`. `sleep.py` passes the clips' centres through (tested); any other path that encodes without `fovea_xy` hits the model's own "needs fovea_xy" error.

### Cost
Two encoder passes per frame instead of one. Measured on a laptop CPU, one full train step (forward and backward) with 8 clips x 4 frames at 224 px, IDM on:

| arm | FLOPs per step | CPU time per step | saved activations, batch 128 bf16 (estimate) |
|---|---|---|---|
| plain | 0.27 T | 1.76 s | ~10.5 GB |
| fovea, `out_px: 224` (default) | 0.53 T (**x1.99**) | 3.43 s (**x1.95**) | ~19.7 GB |
| fovea, `out_px: 112` | 0.34 T (x1.25) | 2.36 s (x1.34) | ~12.8 GB |

The encoder is almost all of a step's compute, so the GPU step time should also roughly double: about 0.7 s/step on an A10G, against IDM's ~0.35 s/step, if data loading keeps up. **Memory is the risk.** The plain estimate (10.5 GB) agrees with the measured 12.4 GB at batch 128. On that basis the default fovea needs about 22 GB, close to an A10G's 24 GB. If it runs out of memory, `data.fovea.out_px=112` (about 15 GB, less zoom: the cube then spans ~2 patches) or a bigger GPU are the fallbacks; halving the batch would change the recipe.

### Launch
```
python -m jepa_research.train configs/cube.yaml aux_loss=idm data.fovea.enabled=true seed=0   # -> cube-sigreg-idm-fovea-s0
```
Eval needs nothing extra: `scripts/eval_run.py --run ...` reads `data.fovea` from the run's config.yaml. It passes the hand positions to probes, drift and planning, and it adds `fovea/cube_in_crop_frac`: the share of probe frames whose cube centre lies inside the crop.

### Fairness note: the goal crop
At planning the goal image's crop is centred on the goal row's **recorded** hand position, where the expert's hand was 25 steps later. It is not cube state, and the goal image itself already shows that hand. But it does hand the fovea model one extra fact about the goal frame, "look here", that the baselines never get explicitly: an aiming hint. If the fovea arm wins at planning, the control is **"goal crop centred on the current hand"**, which uses no information from the goal row. It is built in: `data.fovea.goal_center: current` (default `recorded`). For an already-trained run, run `scripts/eval_run.py --run ... --plan-fovea-goal-current`; it plans again and writes `plan/fovea_goal_current/...` next to the default numbers. If the win survives the control, the aiming hint wasn't the cause.

### Review fixes (2026-12-18, after PR #58)
- **Sampling grid in float32.** Under bf16 autocast, `affine_grid` returned a bf16 grid. That moved crop samples by 0.10 px on average (0.52 px max) against a 0.29 px sample step, in training and `validate()` only (eval and planning run in fp32). The crop is now always computed in float32 with autocast off. Any run started before this fix trained on slightly jittered crops; `cube-sigreg-idm-fovea-s0` restarts from step 0.
- **Live hand at planning step 0** (see the table above).
- **Finite check:** a NaN/inf in the hand column is refused when the column is loaded, with the row numbers. One NaN row would otherwise turn a whole batch's notes into NaN through the projector's BatchNorm.
- `scripts/eval_videos.py` now passes the run's fovea to the planner, so a fovea run no longer raises `KeyError`.
- New tests cover: bf16 equals fp32, mid-epoch resume, distractor + fovea, sleep, the real-World hand, and the goal-centre control.

### Known limits
- **When the hand is raised, the cube is not in the crop.** At hand height 0.21-0.27 m the cube (on the table) projects 35-60 px below the hand, outside a 64 px crop. The fovea therefore sees the cube mostly while reaching, grasping, carrying and placing it, which is when it gets turned. `fovea/cube_in_crop_frac` measures how often. If it's low, `data.fovea.offset: [0, 0, -0.1]` (aim below the hand) or a bigger `crop_px` are one-line changes.
- The fovea has no prediction target of its own: it feeds the same note. If the predictor ignores it (the Saccade warning above), the next step is a separate foveal prediction loss.

### Prior work (lit check 2026-12-18: 7 web searches; only papers whose abstract page was opened are listed)
**Verdict: partly done.** Every piece exists somewhere: sharp crops where the action is, wrist views inside latent world models, and learned glimpses. What was **not found in a few searches** is the exact combination built here: a crop centred on the end-effector, found by projecting the robot's own proprioception through the camera, encoded by the same encoder, and fused into the single note of a JEPA world model that plans. That is a "not found", not a novelty claim.

- **Closest robotics practice: wrist cameras.** Many robot datasets add a wrist (eye-in-hand) camera, the physical version of this idea: a close-up view that moves with the hand. [DUET-DINO](https://arxiv.org/abs/2609.10506) (Nilavadi et al., 2026) is the nearest world-model work. It jointly models side-view and wrist-view dynamics in a latent world model for zero-shot goal-conditioned planning on DROID/RoboArena. It reports that single-view latent models struggle with fine-grained spatial and *rotational* actions, which is our cube-yaw problem, and that adding the wrist view helps reach/grasp/lift. Difference: it uses a second physical camera, not a crop computed from proprioception. Cube's data has no wrist camera, so a projected crop is the software stand-in.
- **Foveation instead of a wrist camera, in policies.** [FoveaVLA](https://arxiv.org/abs/2610.20064) (Chen, Zha, Liu, Tevet, 2026) replaces π0.5's wrist camera with learned foveation actions. The policy predicts the next interaction region and gets a full-resolution crop of it next to the full views, scoring 70.8-77.1% vs 52.1% for the wrist-camera baseline on DROID. That is strong evidence that a crop can stand in for a wrist view. But it is a *policy*, and its crop location is *predicted*, not projected from the hand. [PALM](https://arxiv.org/abs/2601.19514) (Wang et al., RA-L 2026) splits a behaviour-cloning policy into global and local parts and enforces "local visual focus" for fine actions (a tool-centre-point crop per the search snippet; the abstract does not say how the crop is computed). It is also a policy, not a world model.
- **Classic glimpses.** [Mnih et al. 2014, Recurrent Models of Visual Attention](https://arxiv.org/abs/1406.6247): process only a sequence of high-resolution regions, with the location chosen by a policy trained with RL. Used for cluttered classification and simple tracking/control, not as a world model. [Shang & Ryoo 2023, Active Vision RL under Limited Visual Observability](https://arxiv.org/abs/2306.00975) (NeurIPS) learns a separate sensory policy (where to look) next to the motor policy, with a sensorimotor reward. Model-free; no world model.
- From the 2026-12-17 check above (abstracts not re-opened today): seq-JEPA (glimpse sequences for representation learning), EyeRobot 2.0 / ActiveVLA (foveated or zoomed policies), and Saccade (a world model that made little use of its glimpse).

**What this means for the test.** The wrist-camera and FoveaVLA results say the close-up view is worth having for fine, rotational manipulation. The open question for us is whether a JEPA *world model* actually uses it in its note and predictions; the Saccade warning says it may not. The probes (cube yaw), `fovea/cube_in_crop_frac` and the planning split on must-move / turn-needed episodes are what decide it.

## Connections
- The fixation signal = [I02](I02-reality-surprise.md)'s "where reality changed".
- Directly targets Strohm et al.'s "little of the frame moves" failure, as does [IDM](I03-sensor-grounding.md).
