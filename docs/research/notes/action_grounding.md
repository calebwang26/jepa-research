# Action-grounded ("controllability" / efference-copy-inspired) representation learning

Notes compiled 2026-12-17/18. Coverage: work up to mid-December 2026.

**How to read the source tags.** Status: `[PR]` peer-reviewed venue, `[WS]` workshop paper, `[PP]` preprint, `[REV]` peer-reviewed review article. Verification: `[opened]` = I opened the abstract page and/or full HTML; `[snippet]` = seen only in a search result, not opened. Venues marked "per S2" come from a Semantic Scholar API lookup (e.g. `https://api.semanticscholar.org/graph/v1/paper/arXiv:2207.08229?fields=title,venue,year`), not from the paper page itself.

**Caveat on numbers.** Pages were read through an automated page reader that paraphrases and transcribes tables. Abstract-level claims are reliable; individual table cells should be spot-checked against the PDF before being quoted in a paper. Where two papers disagree I say so.

**All ten IDs/names in the brief were verified to exist** (arXiv abstract page or full HTML opened): 2610.03137, 2609.31161, 2610.03587, 2606.30068, 2611.24778, SADL (= arXiv 2611.21596), V-JEPA 2 (2506.09985), DINO-WM (2411.04983), PLDM (2502.14819), LeWorldModel (2603.19312).

---

## (a) What neuroscience idea is being copied?

### Takeaway
The brain keeps a copy of its own motor commands (efference copy / corollary discharge) and uses it to tell self-caused sensory change (reafference) from world-caused change (exafference); separate lines of work argue that perception is *learned through* and partly *constituted by* the lawful link between action and sensory change. Note the direction of use: biology mostly uses the motor copy to **predict and cancel** self-caused input, whereas inverse-dynamics losses use actions to **select what to keep**. These are related but not the same operation.

### Cited Findings
- Von Holst & Mittelstaedt (1950) distinguished *exafference* (input caused by the environment) from *reafference* (input caused by the animal's own movement); because sensors respond regardless of cause, the nervous system needs a copy of the motor command to disambiguate. Sperry (1950) independently proposed "corollary discharge". "Efference copy" implies a literal copy of the muscle command; "corollary discharge" (CD) is the broader term for any motor-related signal that influences sensory processing. — `[REV][opened]` [Crapse & Sommer 2008, Nat Rev Neurosci 9:587–600 (PMC author manuscript)](https://pmc.ncbi.nlm.nih.gov/articles/PMC5153363)
- What CD is used for: cancelling or suppressing self-generated input so external events stay detectable — crickets inhibit their auditory interneurons in phase with their own chirps; mormyrid electric fish learn a plastic "negative image" of expected reafference; primates show saccadic suppression and CD-assisted receptive-field remapping for visual stability. The review also defines *higher-order* CD used for sensory analysis and for sensorimotor learning/planning (so far identified only in vertebrates). — `[REV][opened]` [Crapse & Sommer 2008](https://pmc.ncbi.nlm.nih.gov/articles/PMC5153363)
- Active vs passive learning: Held & Hein (1963, J Comp Physiol Psychol 56:872–876, [doi:10.1037/h0040546](https://doi.org/10.1037/h0040546)) reared kittens in the dark, then yoked pairs in a carousel so an "active" kitten moved itself while a "passive" kitten received equivalent visual stimulation without self-produced movement; passive kittens failed the visual cliff, and the authors concluded self-generated movement with concurrent visual feedback is needed to develop visually guided behaviour. — `[REV][opened]` secondary source: [Bermejo, Hüg & Di Paolo 2020, Front. Psychol. 11:844](https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2020.00844/full). **I could not open the original** (PubMed returned a cookie wall, APA PsycNet did not render).
- Caveats on Held & Hein recorded by the same review: the study was "particularly difficult to replicate"; Walk et al. (1988) argued *attention*, not self-movement, may explain the deficit; passive kittens were not fully immobile. — `[REV][opened]` [Bermejo et al. 2020](https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2020.00844/full)
- Sensorimotor contingencies: O'Regan & Noë (2001, Behav Brain Sci 24(5):939–973) argue seeing is a way of exploring the environment and occurs "when the organism masters … the governing laws of sensorimotor contingency" (how sensory input changes with movement), rather than by activating an internal picture. — `[PR][opened]` (abstract page) [O'Regan & Noë 2001](https://www.cambridge.org/core/journals/behavioral-and-brain-sciences/article/abs/sensorimotor-account-of-vision-and-visual-consciousness/BA1638CB7389102A12B336CE687EC270)
- Cortical evidence often cited for "predict the sensory consequence of your own action": Keller, Bonhoeffer & Hübener (2012, Neuron, [doi:10.1016/j.neuron.2012.03.040](https://doi.org/10.1016/j.neuron.2012.03.040)) report layer-2/3 mouse V1 neurons that respond to a sudden mismatch between locomotion and visual flow; Muzzu & Saleem (2021) dispute the interpretation, arguing feature selectivity can explain these responses. — `[snippet]` only, via [Muzzu & Saleem, PMC8655498](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8655498/)
- Which of these the ML papers actually cite: the NeurIPS 2026 "Sensorimotor World Models" paper frames itself with Goodale & Milner, Prinz (common coding), Gibson (affordances), von Uexküll, Varela, and O'Regan & Noë; efference copy and Held & Hein do not appear in the text I could read. — `[PR][opened]` [Ivashkov, Balestriero & Schölkopf 2026](https://arxiv.org/abs/2606.20104)

### Inferences
- Mapping to JEPA parts: an **action-conditioned predictor** is the closest analogue of an efference-copy forward model (motor copy in, predicted sensory consequence out). An **inverse-dynamics loss on the encoder** is closer to the Held & Hein / sensorimotor-contingency idea (representations are shaped by what action-linked change they must explain).
- Biology uses the motor copy largely to *subtract* reafference and so highlight exafference. Inverse dynamics does roughly the opposite: it preserves what co-varies with the agent's action and gives no pressure to keep world-caused change. The 2026 preprint DWM (action-invariant "world effect" head, see KQ3) is the closest ML analogue of the subtraction direction.

### Gaps
- Original Held & Hein (1963) not opened; exposure details differ between secondary sources (one says up to 63 h in 3-h sessions, the Frontiers review says 3 h/day for 8 weeks). Check the original before quoting numbers.
- No ML paper found (13 searches, ~60 pages opened) that explicitly tests an "efference copy cancellation" objective under that name for JEPA encoders.

---

## KQ1. One-step vs multi-step inverse dynamics: what is kept, what is dropped, and what breaks with expert-only data?

### Takeaway
Theory says a **multi-step** inverse model plus a minimality bottleneck recovers exactly the "control-endogenous" (agent-centric) state and discards exogenous noise, but only under deterministic controllable dynamics, a data policy that ignores exogenous noise, and **full state-action coverage**. A **one-step** inverse model has no such guarantee: it can reach zero loss while merging distinct controllable states, and it is provably insufficient for control when reward depends on things the agent does not control. Expert-only data violates the coverage assumption, and under a deterministic policy the multi-step inverse model provably degenerates into behaviour cloning.

### Cited Findings
**ICM (Pathak et al.)**
- Learns the feature space with a self-supervised one-step inverse dynamics model so curiosity ignores things the agent cannot influence; tested on VizDoom and Super Mario Bros. No guarantee on what is retained. — `[PR, ICML 2017][opened]` [arXiv 1705.05363](https://arxiv.org/abs/1705.05363)
- Follow-up large-scale study rates inverse-dynamics features (IDF) as compact: yes, sufficient: "maybe", stable: no, and states the features "may not be sufficient, that is they do not represent important aspects of the environment that the agent cannot immediately affect". IDF beat random features in 55% of Atari games and transferred across Mario levels where random features did not (1-1 → 1-3). — `[PR, ICLR per S2][opened]` [Burda et al., arXiv 1808.04355](https://arxiv.org/abs/1808.04355)

**Exogenous-MDP theory and PPE (Efroni et al.)**
- EX-BMDP: latent state factors into a small endogenous (controllable) state and an arbitrarily large exogenous state that is unaffected by actions and does not affect the task; transitions factor as T(s'|s,a)·T_ξ(ξ'|ξ). — `[PR, ICLR 2022 oral/poster per [ICLR listing](https://iclr.cc/virtual/2022/poster/6733), snippet][opened arXiv]` [arXiv 2110.08847](https://arxiv.org/abs/2110.08847)
- PPE learns a generalised multi-step inverse model (classify which open-loop path produced an observation) and provably recovers an endogenous state decoder, policy cover and latent transition model with O(S²A²H·ln(|F|SAH/δ)) episodes, independent of the exogenous space, **assuming near-deterministic endogenous dynamics**. — `[opened]` [arXiv 2110.08847](https://arxiv.org/abs/2110.08847)
- Same paper on alternatives: one-step inverse dynamics can over-abstract (merge different endogenous states; appendix counterexample with two states that share no common parent); contrastive (HOMER) under-abstracts by splitting on exogenous state; bisimulation can merge everything without reward; autoencoders prefer to memorise high-entropy noise. — `[opened]` [arXiv 2110.08847](https://arxiv.org/abs/2110.08847)
- ExoMDP / ExoRL: sample complexity polynomial in the endogenous component and nearly independent of the exogenous one; the factorisation is unknown to the learner. — `[PR, COLT 2022][opened]` [arXiv 2206.04282](https://arxiv.org/abs/2206.04282)

**AC-State (Lamb et al.)**
- Objective: predict the first action a_t from f(x_t), f(x_{t+k}) and k, with k sampled up to a horizon, choosing the encoder with the smallest output range (implemented with an information bottleneck + vector quantisation). The minimal optimum "is the control-endogenous state". Assumptions: deterministic endogenous dynamics, finite state space with bounded diameter, data policy that does not depend on exogenous noise, and a high-coverage policy with π(a|s) ≥ π_min on all (s,a) (a uniform random policy satisfies this). — `[PR, TMLR per S2][opened]` [arXiv 2207.08229](https://arxiv.org/abs/2207.08229)
- One-step counterexample (Appendix B): a 6-state cycle where a one-step inverse model reaches zero error while merging s1/s4, s2/s5, s3/s6; it "is under-constrained and thus may incorrectly merge distinct states" that look locally alike but are far apart. — `[opened]` [arXiv 2207.08229](https://arxiv.org/abs/2207.08229)
- Real robot arm with TV/flashing-light/people distractors (~14k samples): ground-truth state accuracy 99.83 (AC-State) vs 86.75 (one-step inverse) vs 20.82 (autoencoder); dynamics-difference error 0.52% vs 16.6% vs 82.2% (column mapping inferred by the page reader; verify). — `[opened]` [arXiv 2207.08229](https://arxiv.org/abs/2207.08229)
- The paper's own caveat: the control-endogenous state "may not cover task-relevant information"; reward prediction may need to be added. — `[opened]` [arXiv 2207.08229](https://arxiv.org/abs/2207.08229)

**"Multistep Inverse Is Not All You Need" (Levine, Stone, Zhang)**
- AC-State can fail even with multi-step: the needed horizon ("witness distance") can exceed the diameter, and with periodic dynamics it can be infinite, so AC-State "may fail regardless of the number of steps K". Fix (ACDF): add a latent forward model; any infinite-sample minimiser is then a control-endogenous representation. Deep-RL check: periodic environment 1/20 successes for AC-State vs 19/20 for ACDF. Assumes a behaviour policy that depends only on endogenous state. — `[PR, RLJ/RLC 2024 per S2][opened]` [arXiv 2403.11940](https://arxiv.org/abs/2403.11940)

**ACRO (Islam et al.) — the closest classical analogue of our setting (offline, reward-free representation, pixels)**
- Multi-step inverse model predicting only the first action from φ(x_t), φ(x_{t+k}); invariance lemma: the optimal action predictor ignores exogenous noise when data comes from a uniform or exo-free policy. — `[PR, ICML per S2][opened]` [arXiv 2211.00164](https://arxiv.org/abs/2211.00164)
- **Lemma B.1: under a fixed, deterministic, exo-free policy the multi-step inverse model is equivalent to behaviour cloning** (the future observation adds nothing). — `[opened]` [arXiv 2211.00164](https://arxiv.org/abs/2211.00164)
- Ablation by dataset type (their Table 3, 5 seeds, pixel-based offline control; ACRO / one-step inverse / BC-from-x_t-only): **expert 525.8 / 187.5 / 496.8**; medium-replay 228.8 / 241.0 / 229.4; **random 82.9 / 94.7 / 0.5**. So on expert data a pure BC head is nearly as good as multi-step inverse and one-step inverse is far worse; on random data BC collapses and one-step ≈ multi-step. — `[opened]` [arXiv 2211.00164](https://arxiv.org/abs/2211.00164)
- Averaged over domains (no added distractors): ACRO 415.8, DrQv2 363.9, HOMER 327.4, CURL 299.7, one-step inverse 288.4, DRIML 270.0. Also notes multi-step inverse models have "an issue" when recent actions are visible in the observation. — `[opened]` [arXiv 2211.00164](https://arxiv.org/abs/2211.00164)

**Sufficiency for control (Rakelly et al.)**
- Forward information I(Z_{t+1}; Z_t, A_t) is sufficient for all reward functions; state-only information I(Z_{t+k}; Z_t) and **inverse information I(A_t; Z_{t+k} | Z_t) are not**. Counterexample: an encoder that aliases two states still maximises the inverse objective, yet value iteration on it reaches 0.5 vs optimal 1.0. — `[PR, NeurIPS per S2][opened]` [arXiv 2106.07278](https://arxiv.org/abs/2106.07278)

**Denoised MDPs (Wang et al.)**
- 2×2 of information: controllable × reward-relevant. The method keeps only the controllable-and-reward-relevant cell and needs rewards to define relevance; it does not analyse inverse dynamics directly. — `[PR, ICML 2022][opened]` [arXiv 2206.15477](https://arxiv.org/abs/2206.15477)

**Why action labels matter at all (Misra et al.)**
- Without actions, video-only objectives cannot separate agent state from exogenous noise; sample complexity "can be exponentially worse than learning from action-labeled trajectory data". Empirically temporal contrastive "completely fail[s]" with exogenous noise, forward modelling degrades, ACRO "achieves the strongest performance across all tasks". — `[PR, ICLR per S2][opened]` [arXiv 2403.13765](https://arxiv.org/abs/2403.13765)

**Expert / narrow-policy data specifically**
- Multitask **expert** demonstrations with an unobserved task context: inverse dynamics is "the only one that consistently outperforms" training from scratch among BC, forward dynamics, contrastive and others (six simulated visual manipulation datasets). Argument: BC is confounded by the latent context (the Bayes-optimal BC policy can ignore the observation), while conditioning on the outcome o' "breaks the confounding". The paper did not study suboptimal data. — `[PR, NeurIPS per S2][opened]` [Brandfonbrener, Nachum & Bruna, arXiv 2305.16985](https://arxiv.org/abs/2305.16985)
- Identifiability for action-conditioned JEPA needs, for every state, 2d+1 actions that change the latent transition mechanism in sufficiently diverse ways (d = latent dimension); recovery (MCC) rose from 0.857 with 5 actions to 0.959 with 50. — `[PP][opened]` [Liu, Huang & Shi, arXiv 2609.31161](https://arxiv.org/abs/2609.31161)
- Linear-systems result: H-step action reconstruction makes the encoder injective on the H-step reachable subspace **if** the conditional support of the action stack contains an open set for almost every initial state (an excitation condition a narrow policy need not satisfy), and exact recovery needs m·H ≤ latent dimension. — `[PP][opened]` [Toso, LeCun, Anderson & Bounou, arXiv 2610.07540](https://arxiv.org/abs/2610.07540)
- A controlled study found its inverse-dynamics JEPA variant is policy-dependent: under random-policy data an uncontrollable-but-reward-relevant feature stays at chance (probe 0.52), but with an informative (ε = 0.2) policy the same objective reaches 1.00, because the action labels now carry the information. — `[PP][opened]` [Pendharkar, arXiv 2606.30068](https://arxiv.org/abs/2606.30068)
- Stated risk: "biased behavior policies may create action-correlated but uncontrollable distractors". — `[PR][opened]` [SMWM, arXiv 2606.20104](https://arxiv.org/abs/2606.20104)
- On expert PushT demonstrations, inferring missing action labels with an IDM helped only under extreme label scarcity (48.4% vs 24.4% at 5% labels) and gave "little headroom" otherwise, because the unlabelled expert data adds little new state coverage. — `[WS, NeurIPS 2026 workshop][opened]` [IDM-JEPA](https://neurips.cc/virtual/2026/175834)
- Multimodal demonstrations can make squared-error action regression average incompatible actions. — `[PP][opened]` [DA-LeWM, arXiv 2608.18746](https://arxiv.org/abs/2608.18746)

### Inferences
- Plain-language version: a one-step inverse loss only asks "can I tell which action was just taken from these two snapshots?". Anything not needed for that question is free to be dropped, and nothing in the loss prevents two far-apart situations that look locally the same from being merged.
- Expert-only data changes *what the inverse loss is rewarding*. With a near-deterministic expert, the action is predictable from the current state alone (ACRO Lemma B.1), so the loss can be minimised by encoding "what the expert would do here" rather than "what my action changed". This is not necessarily bad — policy-relevant features include object pose — but it means a gain from IDM on expert data is not, by itself, evidence that controllability is the operative signal. A BC-style head (predict a_t from z_t only) is the natural control, and the ACRO expert row (BC 496.8 vs multi-step 525.8 vs one-step 187.5) suggests it could matter.
- OGBench-style scripted/expert data where the script depends on an unobserved goal resembles Brandfonbrener's "latent context" setting, where inverse dynamics is the more robust choice over BC.
- None of the formal guarantees (AC-State, ACRO, PPE, ACDF) apply as stated to our setting: continuous states and actions, one-step loss, expert-only coverage, SIGReg instead of a minimality bottleneck. SMWM's authors say the same about their own continuous one-step setting.

### Gaps
- No theory found for one-step inverse dynamics **combined with a distribution-matching regulariser (SIGReg)** on continuous latents. AC-State's guarantee depends on *minimality*; SIGReg pushes the opposite way (fill all dimensions). How the two interact is not analysed in anything I opened.
- No paper found that reruns an AC-State/ACRO-style multi-step inverse model inside a LeWM-style JEPA on manipulation with an ablation table (Delta-JEPA and AC-MTM mention multi-step variants without reported ablations; Toso et al. test endpoint multi-step IDM on CartPole/Walker2D/PointMaze only).
- The ACRO acronym: the page reader reported the paper title as "Principled Offline RL in the Presence of Rich Exogenous Information" and expanded ACRO as "Agent-Centric Representations for Offline-RL"; the brief's "Agent-Controller Representations" may be the earlier arXiv title. Not re-verified.
- Allen et al. (NeurIPS 2021 per S2, [arXiv 2106.04379](https://arxiv.org/abs/2106.04379)) combine an inverse model with temporal contrastive learning to get a Markov abstraction; the abstract does not say why the inverse model alone is insufficient and I did not open the full text.

---

## KQ2. Does inverse dynamics drop information about objects the agent is not touching, or slow/static task-relevant state? Does anyone measure it?

### Takeaway
Yes in theory and often in measurement: inverse-dynamics-shaped latents reliably keep the agent's own body and usually keep object *position*, but they under-encode variables the action barely moves (block orientation, button states) and can drop uncontrollable-but-relevant variables entirely. However, when the inverse loss is *added to* SIGReg rather than replacing it, the one paper that measured it found object position was restored, not lost. Nobody has published a clean measurement of cube *rotation* with and without an inverse loss on top of SIGReg.

### Cited Findings
**Direct measurements that inverse models drop non-controlled state**
- Pixel "catcher" game where the agent does not control the falling fruit: decoding error for the fruit is 0.37 under the inverse objective vs 0.10 under the forward objective (0.47 vs 0.14 with distractors); agent error is 0.15 vs 0.10. The paper's analogy: a representation that omits the (uncontrolled) stoplight colour would "run the light". — `[PR][opened]` [Rakelly et al., arXiv 2106.07278](https://arxiv.org/abs/2106.07278)
- OGBench Visual Puzzle 4x4: with a contrastive one-step inverse loss replacing SIGReg, button-state bits are at chance (R² ≤ 0) while SIGReg decodes them at R² ≈ 0.98; both decode arm pose at ≈ 0.99. Success 34 vs 50 (4x4) and 26 vs 52 (4x5), single-seed exploratory runs. — `[PP][opened]` [AC-MTM, Boylan & Hokamp, arXiv 2608.17542](https://arxiv.org/abs/2608.17542)
- PushT block **orientation**, linear probe R²: SIGReg 0.791 vs regression-IDM 0.508 vs contrastive-IDM 0.514 (agent position and most of block position are kept). The authors' summary: "a variable that actions barely move can be underweighted". — `[PP][opened]` [AC-MTM, arXiv 2608.17542](https://arxiv.org/abs/2608.17542)
- Independent replication of the same pattern: PushT block orientation linear R² 0.523 (inverse-only SMWM) vs 0.903 (SIGReg); TwoRoom agent position linear R² 0.749 vs 0.995. In OGBench-Cube, cube position and gripper opening *are* retained (linear R² 0.998, 0.989). The paper flags that the method "may discard information needed for downstream tasks". — `[PR, NeurIPS 2026][opened]` [SMWM, arXiv 2606.20104](https://arxiv.org/abs/2606.20104)
- Uncontrollable-but-reward-relevant feature ("cell 4" of a controllability × relevance design): linear probe ≈ chance for plain JEPA (0.51), action-conditioned JEPA (0.52), controllability head (0.52) and inverse dynamics under random policy (0.52); pixel reconstruction and a reward-grounded variant reach 1.00. Effective rank stays high (38–42), i.e. the feature is "selectively omitted rather than lost through representational collapse". Small synthetic environments, 3 seeds. — `[PP][opened]` [Pendharkar, arXiv 2606.30068](https://arxiv.org/abs/2606.30068)
- Single-step inverse dynamics and mutual-information methods are "myopic": they capture that an agent is about to hit a wall but not that the wall matters while still far away; action-bisimulation adds a recursive constraint to get multi-step controllability. — `[PR, RLC 2024][opened]` (abstract) [Rudolph et al., arXiv 2403.16369](https://arxiv.org/abs/2403.16369)

**Measurements pointing the other way (IDM added to SIGReg)**
- Multi-object pushing (SLIM), one-step encoder-side IDM added to LeWM with SIGReg kept: pusher position decode error 163 px → 8.5 px and **object position 168 px → 15.1 px** (a constant predictor scores ≈ 165 px). The authors call object restoration "an empirical finding" because "the action does not determine" object state, and give no mechanism. 33% of training transitions have no object moving. — `[PP][opened]` [Strohm et al., arXiv 2610.03137](https://arxiv.org/abs/2610.03137)
- Same paper, larger encoder (ViT-Small, same epochs): the action-sensitivity probe still passes (0.525) but object decode error worsens to 72 px and planning falls to 0.033, which the authors partly attribute to matched epochs rather than matched convergence. — `[PP][opened]` [arXiv 2610.03137](https://arxiv.org/abs/2610.03137)
- State R² probes are essentially unchanged by adding a 0.1-weight IDM head to LeWM (0.90 vs 0.90; differences ≤ 0.03 across non-collapsed variants). — `[PP][opened]` [DA-LeWM, arXiv 2608.18746](https://arxiv.org/abs/2608.18746)

**Cube rotation specifically (our failure case)**
- LeWM's own probing table on OGBench-Cube: block yaw is close to undecodable for every method — LeWM linear r 0.062 / MLP r 0.164; PLDM 0.061 / 0.106; DINO-WM 0.176 / 0.304. Block quaternion: LeWM 0.087 / 0.224. Block *position* is near-perfect (LeWM r 0.997). The authors write that "fine-grained rotational information remains difficult to encode in compact latent spaces regardless of the training strategy" and that decoded rollouts "lose finer details such as end-effector orientation at longer horizons". — `[PP][opened]` [LeWM, arXiv 2603.19312](https://arxiv.org/abs/2603.19312)
- Delta-JEPA (inverse-only, no SIGReg) on OGB-Cube: block yaw linear r 0.241 / MLP r 0.232 vs LeWM −0.294 / −0.076; block position r 0.983 vs 0.765; state-*delta* block yaw r 0.050. So an inverse loss gave at most a weak yaw signal. — `[PP][opened]` [Delta-JEPA, arXiv 2606.31232](https://arxiv.org/abs/2606.31232)
- **Conflict:** Delta-JEPA's table reports PLDM (VICReg + one-step IDM) decoding cube yaw well (linear r 0.742, MLP r 0.904), while the LeWM paper's table reports PLDM at r 0.061 / 0.106 on the same quantity. Different reproductions and protocols; unresolved. — [Delta-JEPA](https://arxiv.org/abs/2606.31232); contradicted by [LeWM](https://arxiv.org/abs/2603.19312)

### Inferences
- The pattern across four papers is consistent with the theory: an inverse loss puts the strongest pressure on the agent's own body, some on things the agent is currently moving, and little on (i) things actions barely change per step (orientation), (ii) latent switches that change rarely (buttons), (iii) things the agent never changes (uncontrolled cues).
- The "drop" results come from models where inverse dynamics **replaces** SIGReg. With SIGReg kept, the two losses plausibly divide labour: SIGReg keeps variance alive without choosing which, and the inverse loss biases *which* variance survives. That reading fits Strohm's object-restoration result and DA-LeWM's unchanged probes, but no paper tests it directly.
- An object at rest that the arm could push is technically "controllable" (endogenous) in the Ex-MDP sense, so multi-step inverse theory says it should be kept — but only if the horizon is long enough to reach contact and the data covers such interactions. A one-step loss sees no gradient for it on the (majority of) frames with no contact.
- Our observation (IDM roughly doubling success on rotation-dependent tasks) is not predicted by the one-step theory. Candidate explanations to test, none established: (a) expert-policy leakage — the scripted policy's actions depend on cube pose, so predicting the action requires encoding pose (KQ1); (b) the inverse loss improves action sensitivity of the predictor/cost landscape without improving yaw encoding at all (KQ5, Strohm/DA-LeWM); (c) contact frames are frequent enough in manipulation demonstrations.

### Gaps
- No paper found that reports cube yaw/quaternion probes for **SIGReg vs SIGReg + inverse dynamics** on OGBench-Cube (checked in the 12 JEPA+inverse-dynamics papers opened: SMWM probes cube position and gripper only; AC-MTM reports no object-pose probes on Scene; AVL-JEPA and DA-LeWM report no yaw probes).
- No paper found that reports success broken out by "tasks needing rotation" for any action-grounded JEPA.
- No measurement found of whether an inverse loss changes encoding of the *goal-relevant but static* parts of a scene (e.g. target location markers) in manipulation; SMWM explicitly lists static goals/untouched objects as untested.
- Strohm et al. cite "Yeom et al. (2026)" alongside Levine et al. for one-step inverse models missing parts of the controllable state. The likely match is Yeom et al., "What Makes Video World Model Latents Action-Relevant" ([arXiv 2606.07687](https://arxiv.org/abs/2606.07687), CoRL 2026 per its arXiv comment), but I could not confirm it is the same reference (1 search).

---

## KQ3. Applications in JEPA / latent world models up to December 2026

### Takeaway
Between June and November 2026 about a dozen papers added an inverse-dynamics or other action-recovery signal to LeWM-style JEPA world models (PLDM had already included a one-step inverse term in 2025); one of the 2026 papers is peer-reviewed at a main conference (SMWM, NeurIPS 2026), two are workshop papers, the rest are preprints, all simulation-heavy. They agree that plain prediction + anti-collapse can leave latents action-insensitive and that action-grounding raises planning success, most consistently on OGBench-Cube; they disagree on whether it should replace or sit alongside SIGReg.

### Cited Findings
**Papers named in the brief**

- **Strohm, Wagner, Schwab & Huber — "Keeping JEPA World Models Plannable When Little of the Frame Moves"** — `[PP][opened abs + HTML]` [arXiv 2610.03137](https://arxiv.org/abs/2610.03137), submitted 2 Oct 2026, cs.AI, no venue listed.
  - Claim: when only a tiny fraction of pixels moves per step (0.37% on their SLIM benchmark vs 0.64% on PushT), LeWM's latent becomes almost action-insensitive even though SIGReg prevents global collapse; SIGReg "prevents global collapse without choosing which variance survives".
  - Mechanism: one shared 3-layer MLP head (~167K params). Encoder-side one-step IDM ‖h(z_t, z_{t+1}) − a_t‖² on every consecutive pair, plus a predictor-side term on (stop-grad z_t, predicted ẑ_{t+1}). Loss = L_pred + 0.09·SIGReg + 1·enc-IDM + 1·pred-IDM. Head discarded at test time.
  - Evidence (3 training seeds, 400 trials per model per seed): SLIM trial-mean success 0.003 ± 0.001 → 0.348 ± 0.016 (SEM); tiers easy 0.007 → 0.990, medium 0 → 0.243, hard 0.003 → 0.157, very hard 0 → 0. PushT horizon 5: 0.98 vs 0.97 (no change); horizon 10: 0.53 ± 0.03 → 0.83 ± 0.01; horizon 15: both 0.04. Ablations: encoder-IDM only 0.298 ± 0.005; predictor-IDM only 0.010 (n.s.); shuffled-action control 0.002; frozen DINOv2-S 0.048 → 0.163 with IDM. IDM weight 0 / 0.1 / 0.3 / 1 → 0.000 / 0.118 / 0.293 / 0.368. Changing SIGReg weight (0.03, 0.09, 0.27) does not rescue the plain model.
  - Diagnostics: "action-sensitivity probe" = variance of the predicted latent across 32 random actions divided by mean squared displacement; all 28 configurations below ≈ 0.05 failed to plan, but passing does not guarantee success ("a gate on plannability, not a ranking"). 10-step rollout error / true motion: 12.4 → 1.6–1.7.
  - Training data: scripted, goal-agnostic primitive policy (not random, not a learned expert).
  - Stated limits: weak pushing tiers "consistent with the limits of one-step inverse models" (not tested with a multi-step loss); fails at ViT-Small scale; 1 of 5 seeds fails with walls; no rank/effective-dimension analysis.

- **Liu, Huang & Shi — "I Act Therefore I Am: When Is JEPA's Action-Conditioning Enough to Learn Causal Mechanisms?"** — `[PP][opened abs + HTML]` [arXiv 2609.31161](https://arxiv.org/abs/2609.31161), 25 Sep 2026, cs.LG.
  - Claim: accurate prediction "does not, in general, necessarily imply recovery of underlying causal states"; action-conditioning is enough only under conditions.
  - Mechanism: objective = conditional likelihood of the action-conditioned transition + λ·entropy of z (entropy implemented as a contrastive surrogate). Theorem 3.3: with an invertible observation map and, for each state, 2d+1 actions inducing sufficiently diverse changes to the transition mechanism, the latent is identified up to permutation and component-wise invertible maps. Instantiated as A-JEPA (action-modulated Gaussian additive-noise transitions). Not an inverse-dynamics method.
  - Evidence: synthetic MCC 0.857 (5 actions) → 0.959 (50 actions); dropping observed coordinates cuts MCC 0.958 → 0.531; on an OGBench visual task PLDM reaches nonlinear state R² 0.989 but component-wise MCC only 0.485; RoboNet held-out-robot rollout R² > 0.90 at horizon 20.
  - Limits: authors say the rollout benefit is "an empirical association rather than" a proven consequence; graph recovery degrades with dimension.

- **Qiao, Zhang, Song & Huang — AVL-JEPA, "Preventing Causal Dynamics Information Collapse in JEPA World Models"** — `[PP][opened abs + HTML]` [arXiv 2610.03587](https://arxiv.org/abs/2610.03587), v1 2 Oct 2026, v2 17 Nov 2026.
  - Claim: JEPA losses reward predictability, not causal relevance; marginal regularisers (SIGReg, VICReg) cannot detect loss of action-conditional information ("causal dynamics information collapse").
  - Mechanism: action head reads [z_t, Δz] with Δz = z_{t+H} − z_t, subtracts its response to [z_t, 0] to remove the state-only component, and regresses the executed H = 5 action-block sequence (SmoothL1). Loss = L_pred + 0.09·SIGReg + 5·L_action. A second stage adds a noise-invariance pathway (perturb the current frame, predict the clean target).
  - Evidence (10 eval seeds × 50 episodes; two training seeds): clean success LeWM vs AVL — TwoRoom 88.4 vs 93.2, PushT 96.0 vs 96.0, Reacher 86.4 vs 85.2, **Cube 73.2 ± 6.8 vs 78.2 ± 5.3**. Under Gaussian noise σ = 0.10: PushT 15.3 vs 81.5, Cube 52.6 vs 72.7. Predicted-vs-physical rank correlation on TwoRoom 0.346 → 0.508 (action-grounded only) → 0.531.
  - Limits: builds on SIGReg; simulation only; Top-1 action selection does not improve (47%); no rollout-error or rank analysis; data source (expert or not) not stated.

- **Pendharkar — "Predictive Objectives Discard Exogenous Control-Relevant Features: A Controlled Mechanistic Study"** — `[PP + code repo][opened abs + HTML]` [arXiv 2606.30068](https://arxiv.org/abs/2606.30068), 29 Jun 2026, single author.
  - Claim/mechanism/evidence: see KQ2. Six objectives (reconstruction, JEPA, action-conditioned JEPA, controllability head, inverse dynamics, reward-grounded JEPA); every reward-free predictive objective leaves the uncontrollable-but-relevant feature near chance; reward labels on 2% of transitions recover it (probe 0.77; 1.00 at ≥ 5%); holds for latent dimension 16–1024.
  - Limits: small synthetic grid environments, 3 seeds, no robotics; the inverse-dynamics result depends on the data policy.

- **SADL — Sun et al., "On the Demand-Supply Geometry of Representation Collapse"** — `[PP][opened abs]` [arXiv 2611.21596](https://arxiv.org/abs/2611.21596), v1 16 Nov 2026, v2 17 Dec 2026, cs.RO.
  - Claim: constraining the projector output does not prevent collapse because, from initialisation, the encoder output is dominated by a component shared across inputs, which a batch-normalised projector removes — so post-projector regularisation cannot fix it.
  - Mechanism: adds an encoder-side constraint only when the encoder's ability to pass on differences ("supply") falls short of what the projector output needs ("demand"). No action signal involved.
  - Evidence: LeWM and INTACT collapse rate over ten seeds 50% → 0%; encoder effective rank 3.4–6.4× baseline after one epoch; latent prediction error 1/20–1/303 of baseline.
  - Relevance: an *action-free* explanation of LeWM instability; a competing account to "missing action grounding".

- **V-JEPA 2-AC** — `[PP][opened abs + HTML]` [arXiv 2506.09985](https://arxiv.org/abs/2506.09985), 11 Jun 2025.
  - Mechanism: "we freeze the video encoder and learn a new action-conditioned predictor" on ~62 h of DROID video; actions (7-D end-effector deltas) and proprioception are predictor *inputs*; loss = L1 teacher-forcing + rollout loss. No inverse-dynamics or action-prediction loss; actions never shape the encoder.
  - Evidence: zero-shot Franka planning with image goals (CEM, L1 latent energy): reach 100%; grasp cup 65% / box 25%; pick-and-place cup 80% / box 65%.
  - Limits: camera-pose sensitivity; "autoregressive prediction suffers from error accumulation".

- **DINO-WM** — `[PR, ICML per S2][opened abs]` [arXiv 2411.04983](https://arxiv.org/abs/2411.04983).
  - Mechanism: predicts future DINOv2 patch features from offline trajectories; other papers that use it as a baseline describe the encoder as frozen ([SMWM](https://arxiv.org/abs/2606.20104)). Actions enter only the predictor. No action-grounding of the representation.
  - Later evidence on it: adding an IDM to a frozen DINOv2-S encoder helped less than half as much as on a trained encoder (0.048 → 0.163 vs 0.348), because the gradient only shapes a thin projector. — [Strohm et al.](https://arxiv.org/abs/2610.03137)

- **PLDM** — `[PR, NeurIPS per S2][opened HTML]` [arXiv 2502.14819](https://arxiv.org/abs/2502.14819).
  - Mechanism: loss = prediction + VICReg variance + covariance + temporal smoothness + **one-step inverse dynamics** (MLP on (Z_t, Z_{t+1}) → a_t). Stated purpose: "To prevent representation collapse, we use a VICReg-inspired objective, and inverse dynamics modeling."
  - Evidence: removing the IDM term leaves Two-Rooms unchanged (98.0 ± 1.5) but drops Diverse Maze 98.7 ± 2.8 → 75.5 ± 8.2. Navigation only; manipulation explicitly out of scope.

- **LeWorldModel** — `[PP][opened HTML]` [arXiv 2603.19312](https://arxiv.org/abs/2603.19312), v3 June 2026.
  - Mechanism: next-embedding prediction + SIGReg (λ = 0.1), ViT-Tiny, 192-d, CEM planning. No inverse dynamics; it is mentioned only as future work to reduce dependence on action labels.
  - Evidence relevant here: cube yaw probe near zero (KQ2); "Low data diversity weakens SIGReg in simple, low-dimensional environments"; planning "remains restricted to short horizons".

- **Balestriero, LeCun & Varaku — "Counterfactual World Models: JEPAs That Reason About 'What If'"** — `[PP][opened abs]` [arXiv 2611.24778](https://arxiv.org/abs/2611.24778), 18 Nov 2026.
  - Claim: models trained on factual transitions cannot answer counterfactuals regardless of data/capacity; but to first order, counterfactual outcome ≈ observed outcome + (prediction under alternative action − prediction under factual action). No extra data, parameters or retraining.
  - Evidence: O(h²) error bound with matching minimax lower bound; failure cases at discontinuities, coordinate folds, and disturbances that scale the command. With JEPA predictors on frozen DINOv2/MAE, counterfactual R² 38–46% → 86–96% on four simulators.
  - Relevance: uses the *difference of action-conditioned predictions* as the signal; does not shape the encoder.

**Additional instances found (not in the brief)**

- **Sensorimotor World Models (SMWM)** — Ivashkov, Balestriero & Schölkopf — `[PR, NeurIPS 2026 poster][opened abs + HTML + NeurIPS page]` [arXiv 2606.20104](https://arxiv.org/abs/2606.20104), [NeurIPS page](https://neurips.cc/virtual/2026/poster/153770).
  - Mechanism: L = L_fwd + 10·L_inv, single-step inverse (z_t, z_{t+1}) → a_t, **no SIGReg, EMA or frozen encoder**. Collapse argument: a collapsed encoder gives the inverse head identical inputs, so it can only predict a constant.
  - Evidence (5 seeds): **OGBench-Cube 80.6 ± 3.6 vs SIGReg 59.2 ± 3.4 vs DINO-WM 67.0**; PushT 83.6 vs 89.8 (worse); TwoRoom 96.8 vs 94.4; Reacher 68.4 vs 69.2. **Combining with SIGReg**: TwoRoom 98.8, Reacher 74.4, PushT 91.0, Cube 77.0 — the two "can be combined successfully, although their combination does not consistently outperform inverse dynamics regularization alone". Random-moving distractor dot is ignored; PCA spectrum matches the controllable dimension.
  - Data: Cube = benchmark scripted dataset (10k × 200); PushT = DINO-WM expert demos; Reacher = SAC episodes; TwoRoom = noisy scripted.
  - Limits: see KQ5.

- **AC-MTM, "No Gaussian Required: Contrastive Inverse Dynamics for JEPA World Models"** — Boylan & Hokamp — `[PP + code][opened abs + HTML]` [arXiv 2608.17542](https://arxiv.org/abs/2608.17542).
  - Mechanism: one-step inverse head trained with Action-NCE (identify the true action block among all in the batch); L = L_fwd + 0.30·L_NCE; no SIGReg.
  - Evidence (3 seeds): TwoRoom 90.7 vs SIGReg 85.5; Reacher 68.3 vs 68.8; **PushT 86.7 vs 93.2**; **OGB-Cube 78.8 vs 66.2**; **OGB-Scene 80.0 ± 2.0 vs 58.0 ± 2.0**. Regression IDM without SIGReg (MTM-MSE): Cube 79.3, Scene 75.3, PushT 85.5, but Reacher 31.0 ± 26.2 (two of three seeds near 12%). Under the official OGBench Scene protocol both methods score 0/250.

- **Delta-JEPA** — Zhang et al. — `[PP][opened abs + HTML]` [arXiv 2606.31232](https://arxiv.org/abs/2606.31232).
  - Mechanism: decode the action from the latent *difference* z_{t+1} − z_t (not the concatenation); L = L_pred + 10·L_action; no other regulariser.
  - Evidence (3 seeds): TwoRoom 100.0, Reacher 81.3, PushT 89.1, **OGB-Cube 79.3 ± 1.8 vs LeWM 64.1 ± 1.9**. Difference vs concatenation decoding: PushT 89.1 vs 76.5; Cube 79.3 vs 78.6. λ = 0 "nearly collapses"; very large λ degrades.

- **DA-LeWM, "Decision-Metric Alignment in Latent World Models"** — Wang et al. — `[PP][opened abs + HTML]` [arXiv 2608.18746](https://arxiv.org/abs/2608.18746).
  - Mechanism: LeWM (SIGReg 0.09) + 0.1·inverse-action head + 0.1·goal-conditioned action head (predict the demonstrated action from [z_t, z_goal]).
  - Evidence: trained on **expert** data for PushT and Cube (`pusht_expert_train`, `ogbench/cube_single_expert`). Ten-epoch success LeWM vs DA-LeWM: PushT 96 vs 98.7; **Cube 74 vs 80.7**; TwoRoom 87 vs 96.0; Reacher 86 vs 87.3. One-epoch: PushT 49.3 vs 92.7. Rank agreement between latent cost and real cost on random plans (Plan-Real Spearman): LeWM +0.28, inverse-only +0.42, DA-LeWM +0.41. Probe R² unchanged.
  - Limits: one training run per configuration.

- **Toso, LeCun, Anderson & Bounou — "Preserving Unstable Modes Through Inverse Dynamics in JEPA World Models"** — `[PP][opened abs + HTML]` [arXiv 2610.07540](https://arxiv.org/abs/2610.07540).
  - Claim: for some open-loop unstable linear systems, an encoder that discards the unstable subspace minimises both prediction loss and SIGReg (existence result). Endpoint multi-step IDM (reconstruct the whole H-step action sequence from z_t, z_{t+H}) makes the encoder injective on the H-step reachable subspace.
  - Evidence: CartPole latent-LQR success 0% for prediction + SIGReg vs 100% with endpoint IDM; Walker2D 0.08 m/s vs 2.91 m/s (ground truth 3.61).

- **AD-WM** — Qiu et al. — `[PP][opened abs]` [arXiv 2609.30264](https://arxiv.org/abs/2609.30264): predictor-level action-recovery regularisation (inverse dynamics + a normalised recovery objective motivated by conditional mutual information). **OGBench-Cube hard-start success 3.7% → 52.0%** over a matched LeWM; with a frozen V-JEPA 2 encoder, real Franka pick-and-place 42.2% → 71.1%. Also reports that factual prediction error does not track closed-loop success.
- **DWM** — Zhang et al. — `[PP][opened abs]` [arXiv 2607.18715](https://arxiv.org/abs/2607.18715): auxiliary action-*invariant* "world head" plus an orthogonality constraint, decomposing each predicted transition into an action-driven part and a world-effect part (sliding, inertia, drift). Matches baselines on standard tasks; +13.1% mean CEM success on variants with persistent action-independent dynamics.
- **Σ-LeWM** — Zu et al. — `[PP][opened abs]` [arXiv 2611.12732](https://arxiv.org/abs/2611.12732): LeWM + backward dynamics predictor + inverse-dynamics action predictor; abstract reports gains without numbers.
- **CF-JEPA** — Byrd, Wright & Ha — `[PP][opened abs]` [arXiv 2610.00727](https://arxiv.org/abs/2610.00727): factorises the latent into controllable and uncontrollable subspaces; claims comparable nominal performance and to be the only model that does not collapse under distractors. The abstract does not state the mechanism; a search snippet says it uses an inverse-dynamics loss (`[snippet]`).
- **FICReg** — Seo, Choe & Kim — `[WS, ICML 2026 workshop][opened]` [ICML page](https://icml.cc/virtual/2026/83734): argues IDMs trained jointly with the encoder risk "co-adaptation and shortcut solutions"; instead applies a *frozen* IDM to predicted states so gradients reach only the predictor. Preliminary results, no numbers in the abstract.
- **IDM-JEPA** — Perrier & Marceau Caron — `[WS, NeurIPS 2026 workshop][opened]` [NeurIPS page](https://neurips.cc/virtual/2026/175834): uses an IDM to infer missing action labels (see KQ1).
- **MotionJEPA** — Karmann et al. — `[PP + code][opened abs]` [arXiv 2609.23881](https://arxiv.org/abs/2609.23881): says inverse dynamics "relies on action labels and offers little incentive to embed general, unlabeled dynamics"; proposes an action-free alternative that predicts embeddings of temporal difference images.
- **Yeom et al.** — `[PR, CoRL 2026 per arXiv comment][opened abs]` [arXiv 2606.07687](https://arxiv.org/abs/2606.07687): probe study across video-model encoders; temporal video pretraining (not reconstruction fidelity) drives action recoverability; inverse-dynamics supervision "substantially improves robustness to visual corruption".
- **JEPA-WMs study** — Terver et al. — `[PR, TMLR][opened abs]` [arXiv 2512.24497](https://arxiv.org/abs/2512.24497): ablates architecture, objective and planner for JEPA world models; the abstract does not mention inverse dynamics.

### Inferences
- OGBench-Cube is where action-grounding helps most consistently: six papers with non-overlapping author lists report gains of roughly +5 to +20 points over their own LeWM/SIGReg baseline (SMWM 59.2 → 80.6; AC-MTM 66.2 → 78.8; Delta-JEPA 64.1 → 79.3; DA-LeWM 74 → 80.7; AVL-JEPA 73.2 → 78.2; AD-WM hard-start 3.7 → 52.0). Our first-run result sits inside this pattern. PushT is where inverse-only methods most often *lose* to SIGReg.
- Baselines are not comparable across papers: the "same" LeWM on PushT is reported as 96.0, 93.2, 89.8, 84.5 and 0.98/0.53 (by horizon), and on Cube as 73.2, 66.2, 59.2, 64.1 and 74. Only within-paper deltas are meaningful.
- For "sigreg + idm" as a baseline, the three closest published recipes are Strohm et al. (weight 1, encoder + predictor terms), DA-LeWM (weight 0.1), and SMWM + SIGReg (Appendix D.1). Strohm's weight sweep suggests 0.1 recovers only about a third of the effect in their setting.
- Two action-free explanations of LeWM failures compete with the action-grounding story and should be kept in view: SADL (encoder dominated by a shared component at initialisation) and MotionJEPA (slow-feature bias).

### Gaps
- Not verified (named only inside Strohm et al.'s related work; 1 search, not found): "ATM (Chen, 2026)" (said to find a predicted-latent IDM head is a shortcut), "ACPC (An et al., 2026)" (action sensitivity as a post-hoc screen), "ActSWM (Gan et al., 2026)" (action sensitivity as a rollout constraint). Also seen only as a snippet: LeWAM, [arXiv 2610.12407](https://arxiv.org/pdf/2610.12407).
- Almost everything here is a 2026 preprint evaluated in simulation with ≤ 5 training seeds; several (DA-LeWM, parts of AC-MTM) use one training run per configuration. None reports 95% CIs over ≥ 3 training seeds in the form our project requires, except partially Strohm (SEM over 3 seeds) and SMWM (std over 5 seeds).
- Σ-LeWM, CF-JEPA, AD-WM, DWM, MotionJEPA, SADL, Counterfactual World Models: abstract pages only; full texts not read.

---

## KQ4. Related signals in the same family: what do they add over inverse dynamics?

### Takeaway
The family splits by where the action enters: *inverse* signals (decode the action from latents) decide what the encoder keeps; *forward-sensitivity* signals (does the prediction change when the action changes?) decide whether the predictor is usable for planning; *contrastive/mutual-information* versions add sufficiency or robustness; *latent-action* models run the idea without labels but lose the guarantee that "action" means the agent's action. The forward-side signals address a failure inverse dynamics cannot: a latent can encode the action perfectly while the planner's cost landscape stays flat.

### Cited Findings
**Forward-model action sensitivity**
- Probe: variance of predicted latents across 32 random actions ÷ mean squared displacement; an empirical necessary (not sufficient) condition for planning — all 28 configurations below ≈ 0.05 failed. A predictor-side IDM term alone does nothing (0.010 vs 0.003 plain). — `[PP][opened]` [Strohm et al.](https://arxiv.org/abs/2610.03137)
- Argument that MPC needs to *compare alternative actions from the same state*, which factual prediction error does not measure; predictor-level action recovery raised Cube hard-start success 3.7% → 52.0%; a CEM-aligned "elite regret" metric tracks success better than prediction error or whole-bank ranking. — `[PP][opened abs]` [AD-WM](https://arxiv.org/abs/2609.30264)
- Counterfactual-by-differencing: use the difference of predictions under two actions; O(h²) error with matching lower bound. — `[PP][opened abs]` [Balestriero, LeCun & Varaku](https://arxiv.org/abs/2611.24778)
- Frozen-IDM consistency on predicted states (gradients to predictor only). — `[WS][opened]` [FICReg](https://icml.cc/virtual/2026/83734)
- Separating the action-invariant part of a transition explicitly. — `[PP][opened abs]` [DWM](https://arxiv.org/abs/2607.18715)
- Forward information I(Z_{t+1}; Z_t, A_t) is sufficient for control where inverse information is not, but does not by itself discard distractors. — `[PR][opened]` [Rakelly et al.](https://arxiv.org/abs/2106.07278)

**Empowerment / mutual information between actions and future latents**
- Empowerment is defined through mutual information between actions and resulting states and estimated with a variational lower bound scaled to pixels with convnets. — `[PR, NIPS 2015][opened abs]` [Mohamed & Rezende, arXiv 1509.08731](https://arxiv.org/abs/1509.08731)
- InfoPower adds a variational-empowerment term to a reconstruction-free, mutual-information-based latent state-space model so that action-correlated (controllable, "functionally relevant") factors are captured first; reports higher sample efficiency and returns with natural-video backgrounds, and faster exploration. — `[PR, ICLR 2022][opened abs]` [Bharadhwaj et al., arXiv 2204.08585](https://arxiv.org/abs/2204.08585)
- AD-WM's "normalized recovery objective" is motivated by conditional mutual information between actions and planned transitions. — `[PP][opened abs]` [AD-WM](https://arxiv.org/abs/2609.30264)

**Contingency awareness**
- Bellemare, Veness & Bowling (AAAI 2012) learn which screen regions are "contingent" on the agent's actions and build value-function features from them; evaluated on 46 Atari games. — `[PR][snippet]` [AAAI page](https://ojs.aaai.org/index.php/AAAI/article/view/8321)
- Contingency-aware exploration: an attentive dynamics model trained to predict the agent's action localises the controllable element; adding that to the state for count-based exploration gave > 11,000 on Montezuma's Revenge without demonstrations. — `[PR, ICLR 2019][opened abs]` [Choi et al., arXiv 1811.01483](https://arxiv.org/abs/1811.01483)

**Action-conditioned contrastive learning**
- TACO maximises mutual information between (state, action-sequence) representations and the future state representation, learning state and action encoders jointly; ≈ 40% gain at 1M steps averaged over nine DeepMind Control pixel tasks, and works as a plug-in for offline visual RL. The abstract does not discuss inverse dynamics. — `[PR, NeurIPS 2023][opened abs]` [Zheng et al., arXiv 2306.13229](https://arxiv.org/abs/2306.13229)
- Contrastive inverse dynamics (Action-NCE) vs regression inverse dynamics inside a JEPA: similar means, but the contrastive form was far more seed-stable on Reacher (68.3 ± 3.1 vs 31.0 ± 26.2) and nominally higher on OGB-Scene (80.0 vs 75.3; paired episode test p ≈ 0.23, i.e. not significant). A CPC-style variant kept more block orientation (R² 0.655) but planned worse (62.5%). — `[PP][opened]` [AC-MTM](https://arxiv.org/abs/2608.17542)
- Action-free temporal contrastive objectives split states on exogenous noise (HOMER, per [Efroni et al.](https://arxiv.org/abs/2110.08847)) and "completely fail" with exogenous noise in gridworld/ViZDoom (per [Misra et al.](https://arxiv.org/abs/2403.13765)). — `[PR][opened]`
- ATC ("Decoupling Representation Learning from Reinforcement Learning", ICML per S2) is temporal-contrastive without action conditioning. — venue/title only via S2, page not opened: [arXiv 2009.08319](https://arxiv.org/abs/2009.08319)

**Latent action models**
- LAPA learns discrete latent actions between frames with a VQ-VAE objective, pretrains a VLA to predict them, then fine-tunes on a small labelled robot set. — `[PR, ICLR 2025 per arXiv comment][opened abs]` [Ye et al., arXiv 2410.11758](https://arxiv.org/abs/2410.11758)
- Genie's latent action model is trained on unlabelled internet video and gives a frame-by-frame controllable action space. — `[PR, ICML per S2][opened abs]` [Bruce et al., arXiv 2402.15391](https://arxiv.org/abs/2402.15391)
- With action-correlated distractors, LAPO-style latent actions degrade badly; a modified objective (LAOM) improves latent-action quality ≈ 8× by linear probe, and supervising with ground-truth actions on 2.5% of data improves downstream performance ≈ 4.2×. Conclusion: integrate real-action supervision *during* latent-action learning. — `[PR, ICML 2025][opened abs]` [Nikulin et al., arXiv 2502.00379](https://arxiv.org/abs/2502.00379)
- Theory side: latent actions "can capture exogenous noise instead of actions" when noise predicts frame changes better. — `[PR][opened]` [Misra et al.](https://arxiv.org/abs/2403.13765)
- In a JEPA, cycle consistency on imagined transitions "does not replace grounding" latent action codes in recorded actions. — `[WS][opened]` [IDM-JEPA](https://neurips.cc/virtual/2026/175834)

**Multi-step controllability and geometry**
- Action-bisimulation: recursive extension of one-step controllability that "gradually discounts distant state features that are still relevant to control"; pretrained on reward-free uniformly random data. — `[PR, RLC 2024][opened abs]` [Rudolph et al., arXiv 2403.16369](https://arxiv.org/abs/2403.16369)
- PcLast: multi-step inverse latents filter distractors but "ignore state reachability, hampering their performance" for goal-conditioned planning; a second stage reshapes the space so reachable states are close in ℓ2. — `[PR, ICML 2024][opened abs]` [Koul et al., arXiv 2311.03534](https://arxiv.org/abs/2311.03534)

**Signals outside the family that cover its blind spot**
- Reward labels on 2% of transitions recover the uncontrollable-but-relevant feature that every action-based objective missed. — `[PP][opened]` [Pendharkar](https://arxiv.org/abs/2606.30068)
- Regressing the task's success-criterion quantities with a linear head during training raised success by 3.5 points (PushT) and 3.4 (cube); in all four latent world models examined, end-effector position was encoded with more error than the success criterion tolerates. — `[PP, under review][opened abs]` [Hara & Suzuki, arXiv 2610.01224](https://arxiv.org/abs/2610.01224)

### Inferences
- Rough ordering by what each adds over one-step inverse dynamics: multi-step inverse (reach beyond immediate contact; guarantees under coverage) → action-bisimulation (same, with soft discounting) → action-contrastive forms (seed stability, less sensitivity to action scale) → forward-sensitivity / counterfactual differencing (acts on the predictor and cost landscape, which is what CEM actually uses) → reachability shaping (makes latent *distance* meaningful, which goal-image planning assumes).
- Empowerment and inverse dynamics are close relatives: both are about how much the action can be recovered from its consequence. I did not verify in an opened source the commonly stated link that the variational empowerment bound uses an inverse model as its variational distribution, so it is not listed as a finding.
- Latent-action models invert the logic of action-grounding: "action" becomes whatever best explains the frame change, so the exogenous-noise failure returns. They are a way to use unlabelled video, not a stronger definition of usefulness.

### Gaps
- No head-to-head found comparing inverse dynamics, empowerment-style terms, TACO-style contrastive and action-bisimulation inside one JEPA world model on manipulation.
- InfoPower, TACO, Choi et al., LAPA, Genie, Mohamed & Rezende, Rudolph et al., PcLast: abstract pages only.
- Bellemare et al. 2012 seen only as a search snippet.

---

## KQ5. Reported downsides and what action-grounding cannot capture

### Takeaway
I found no paper showing that an inverse-dynamics loss makes multi-step latent rollouts worse; the one paper that measured multi-step rollout error reports improvement, and most do not measure it. The documented costs are different: under-encoding of weakly controlled variables (hurting PushT), a more compact/low-variance latent when the inverse loss replaces SIGReg, seed instability of regression IDM without another regulariser, and — most important for goal-image planning — that action-decodability does not make latent *distance* a good cost.

### Cited Findings
**Rollout drift / long-horizon prediction**
- IDM added to LeWM: 10-step rollout error relative to true motion 12.4 → 1.6–1.7 (improves); but on PushT the IDM advantage disappears at a 15-step planning horizon (both 0.04), and very-hard tasks stay at 0. — `[PP][opened]` [Strohm et al.](https://arxiv.org/abs/2610.03137)
- Contrastive IDM: one-step forward MSE ≈ 0.002 vs 0.004 for SIGReg on OGB-Scene (authors note the Scene gain "may partly reflect lower one-step forward error rather than better geometry"); on a long-budget TwoRoom test, SIGReg 17.0 vs regression-IDM 28.0 vs contrastive-IDM 24.2. Multi-step rollout error not reported. — `[PP][opened]` [AC-MTM](https://arxiv.org/abs/2608.17542)
- General (not IDM-specific) statements: "autoregressive prediction suffers from error accumulation" ([V-JEPA 2](https://arxiv.org/abs/2506.09985)); LeWM planning "remains restricted to short horizons" ([LeWM](https://arxiv.org/abs/2603.19312)); SMWM lists compounding model error at long horizons as a limitation ([SMWM](https://arxiv.org/abs/2606.20104)). — `[opened]`
- A search snippet (not opened in full) attributes to a video-world-model study an ablation where an L1 inverse-dynamics auxiliary raised action R² (0.629 vs 0.578) at "essentially identical rollout PSNR" (18.84 vs 18.85 dB). — `[snippet]` [arXiv 2606.07687](https://arxiv.org/abs/2606.07687)

**Latent rank / compression**
- Inverse-only SMWM yields a compact spectrum that matches the controllable dimension (2 components in a 64-d latent for a 2-D dot world; 4 for Reacher), whereas SIGReg spectra "lack a sharp elbow" with state spread over many components. Presented as interpretability, with the caveat that it "may discard information needed for downstream tasks". — `[PR][opened]` [SMWM](https://arxiv.org/abs/2606.20104)
- Final embedding standard deviation on OGB-Scene: ≈ 0.99 (SIGReg) vs ≈ 0.24 (contrastive IDM, no SIGReg). Effective rank not reported. — `[PP][opened]` [AC-MTM](https://arxiv.org/abs/2608.17542)
- A feature can be dropped with no rank signature: effective rank stayed 38–42 while the uncontrollable-relevant feature was at chance. — `[PP][opened]` [Pendharkar](https://arxiv.org/abs/2606.30068)
- For comparison, an action-free fix raised encoder effective rank 3.4–6.4× after one epoch. — `[PP][opened abs]` [SADL](https://arxiv.org/abs/2611.21596)
- Not measured: Strohm et al., Delta-JEPA, AVL-JEPA and DA-LeWM report no effective-rank or spectrum analysis for their IDM variants. — `[opened]` [Strohm](https://arxiv.org/abs/2610.03137), [Delta-JEPA](https://arxiv.org/abs/2606.31232), [AVL-JEPA](https://arxiv.org/abs/2610.03587), [DA-LeWM](https://arxiv.org/abs/2608.18746)

**Task-level regressions**
- PushT success, inverse-only vs SIGReg: 86.7 / 85.5 vs 93.2 ([AC-MTM](https://arxiv.org/abs/2608.17542)); 83.6 vs 89.8 ([SMWM](https://arxiv.org/abs/2606.20104)). Combined with SIGReg the gap closes (91.0, [SMWM](https://arxiv.org/abs/2606.20104); 0.97 vs 0.98 at horizon 5, [Strohm](https://arxiv.org/abs/2610.03137)). Contradicted in direction by [Delta-JEPA](https://arxiv.org/abs/2606.31232), which reports its inverse-only model *above* its LeWM reproduction on PushT (89.1 vs 84.5). — `[opened]`
- Button-puzzle tasks: 34 vs 50 and 26 vs 52 (inverse-only vs SIGReg, single seed). — `[PP][opened]` [AC-MTM](https://arxiv.org/abs/2608.17542)
- Reacher slightly lower with action-grounding in AVL-JEPA (85.2 vs 86.4, within spread). — `[PP][opened]` [AVL-JEPA](https://arxiv.org/abs/2610.03587)

**Stability and shortcuts**
- Regression IDM without SIGReg is bimodal across seeds on Reacher (68.0, 11.5, 13.5). — `[PP][opened]` [AC-MTM](https://arxiv.org/abs/2608.17542)
- Small inverse weights "can lead to representation collapse, particularly on Reacher" when IDM is the only regulariser. — `[PR][opened]` [SMWM](https://arxiv.org/abs/2606.20104)
- With SIGReg kept: one of five seeds fails in a walled variant; at ViT-Small the action-sensitivity probe passes while planning fails ("the sharpest instance of the probe's insufficiency"). — `[PP][opened]` [Strohm et al.](https://arxiv.org/abs/2610.03137)
- Joint training of IDM and encoder risks "co-adaptation and shortcut solutions". — `[WS][opened]` [FICReg](https://icml.cc/virtual/2026/83734)

**Action-decodable ≠ plannable by latent distance**
- Inverse-dynamics latents "ignore state reachability". — `[PR][opened abs]` [PcLast](https://arxiv.org/abs/2311.03534)
- The inverse regulariser "does not prescribe the geometry of the embedding space". — `[PR][opened]` [SMWM](https://arxiv.org/abs/2606.20104)
- Inverse-only training raises latent-cost/real-cost rank agreement on random plans (+0.28 → +0.42) but not among the elite candidates CEM ends up choosing between (elite-stage Spearman ≈ 0, differences not significant). Sufficient condition for correct ranking depends on encoder distortion (bi-Lipschitz ratio), terminal rollout error and candidate margin. — `[PP][opened]` [DA-LeWM](https://arxiv.org/abs/2608.18746)
- Action grounding improved Top-3 but not Top-1 candidate selection (47% both). — `[PP][opened]` [AVL-JEPA](https://arxiv.org/abs/2610.03587)

**What action-grounding cannot capture (consolidated, each from an opened source)**
- State the agent does not control but the task depends on (stoplight, falling fruit, uncontrollable reward cue). — [Rakelly et al.](https://arxiv.org/abs/2106.07278); [Pendharkar](https://arxiv.org/abs/2606.30068); [AC-State Appendix E](https://arxiv.org/abs/2207.08229)
- Important aspects "that the agent cannot immediately affect" (one-step myopia). — [Burda et al.](https://arxiv.org/abs/1808.04355); [Rudolph et al.](https://arxiv.org/abs/2403.16369)
- State reachable only beyond the inverse horizon, or under periodic dynamics at any horizon. — [Levine et al.](https://arxiv.org/abs/2403.11940); [Toso et al.](https://arxiv.org/abs/2610.07540)
- Variables that actions move only slightly per step (orientation) or rarely (switches). — [AC-MTM](https://arxiv.org/abs/2608.17542); [SMWM](https://arxiv.org/abs/2606.20104)
- Cases where "distinct actions induce the same visible change", unobserved actuators, no-op-heavy or duplicate-action data, and velocities from a single frame. — [SMWM](https://arxiv.org/abs/2606.20104); [AC-MTM](https://arxiv.org/abs/2608.17542)
- Stochastic controllable dynamics (guarantees need near-determinism). — [Efroni et al.](https://arxiv.org/abs/2110.08847); [AC-State](https://arxiv.org/abs/2207.08229)
- Dynamics not caused by the labelled action (inertia, drift, other agents). — [MotionJEPA](https://arxiv.org/abs/2609.23881); [DWM](https://arxiv.org/abs/2607.18715)
- Distances/reachability structure. — [PcLast](https://arxiv.org/abs/2311.03534)
- Counterfactual accuracy at discontinuities, coordinate folds and disturbances that scale the command (for prediction-differencing). — [Balestriero et al.](https://arxiv.org/abs/2611.24778)

### Inferences
- For our hard rule ("if probes improve but dream drift gets worse, the method has not won"): published evidence so far says an inverse loss on top of SIGReg does not worsen drift, but this rests on one preprint's single metric (Strohm). Rollout drift needs to be measured in-house for `sigreg + idm`; it cannot be assumed from the literature.
- The compression results suggest a concrete risk for SUR-vs-IDM comparisons: an inverse loss can look good on action-centric probes while lowering variance in dimensions that carry weakly controlled state. Reporting orientation/yaw probes and a spectrum (or effective rank) alongside success would expose this. Pendharkar's result is a warning that effective rank alone will not.
- Because goal-image CEM uses latent distance as its cost, the most relevant open risk is geometric, not informational: the latent can contain cube yaw and still not rank candidate action sequences by yaw error. DA-LeWM's and AD-WM's elite-stage metrics are the nearest published tools for checking this.

### Gaps
- Not found (1 targeted search plus full-text reads of 7 JEPA + inverse-dynamics papers): any study that isolates the effect of an inverse-dynamics loss on k-step latent rollout error as a function of k, with SIGReg held fixed.
- Not found: effective-rank or covariance-spectrum comparison of SIGReg vs SIGReg + inverse dynamics. SMWM's spectrum comparison is inverse-only vs SIGReg.
- Not found (1 search): a paper that names and tests "expert-policy leakage" as a confound for inverse-dynamics gains in JEPA world models; the closest are ACRO's Lemma B.1 with its dataset-type ablation and Pendharkar's policy-dependence note.
- AC-MTM's "surprise ratio" diagnostics show much weaker action-counterfactual and state-discontinuity responses for the inverse-trained model (e.g. PushT 9.6× vs 151.7×), but the authors say the ratios are normalised within each model and not comparable across models, so I have not listed this as a downside.
