# I07 · Look where you act: a foveal second view

**Source:** 🧠 foveal vision (sharp only in a tiny central spot) + eye-hand coordination (people fixate the object they're about to grasp) · **Targets:** partial collapse of small objects, efficiency · **Lit verdict:** Partly done · **Status:** ⭐ candidate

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
- An action-centered foveal view inside a JEPA world model for planning: not found.

## How it could fail
- The world model may ignore the fovea (the Saccade README reports exactly that). The fovea may need its own prediction target, i.e. predict the next *foveal* embedding too.
- Choosing the fixation from the gripper position leaks proprio; choosing it from pixel change is fair but noisier.

## Connections
- The fixation signal = [I02](I02-reality-surprise.md)'s "where reality changed".
- Directly targets Strohm et al.'s "little of the frame moves" failure, as does [IDM](I03-sensor-grounding.md).
