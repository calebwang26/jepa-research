# Value-, consequence- and goal-relevance signals for shaping a learned state representation (reward-free emphasis)

Research run 2026-12-17/18. Scope: signals that tell an encoder "this matters for reaching goals", with emphasis on versions that need no reward labels and can run on offline expert demonstrations with hindsight goals.

How to read the source tags (every bullet carries one):

- **[V]** = I opened the page this session (arXiv abs or HTML, ar5iv, Europe PMC record, journal page, project page).
- **[S]** = seen only in a search-result snippet; the page itself was not opened.
- **[B]** = background knowledge; the page was not opened this session. Verify before citing.
- Type: **PR** peer-reviewed, **PP** preprint, **BL** blog, **PJ** project page.

Two caveats on [V]: pages were read through an automated fetch-and-summarise tool, and long HTML pages were cut at 100k characters (appendices often missing). Numbers copied from tables should be re-checked against the paper before they go into anything public. Venue labels are from the arXiv page unless marked [S].

No novelty claims are made anywhere below. "Not found in N searches" means exactly that.

---

## (a) What neuroscience is being copied? (dopamine RPE, three-factor plasticity, nucleus basalis pairing, critic circuits)

### Takeaway
The brain appears to use a broadcast scalar ("that was better/worse/more surprising than expected") to decide which recently active synapses change, and pairing such a signal with a stimulus enlarges that stimulus's share of cortex even without a task. The machine analogues are a TD error (dopamine), a per-sample or per-feature gate on the representation update (third factor), and a learned value function (critic).

### Cited Findings

Six-sentence summary, one citation per sentence:

1. Midbrain dopamine neurons fire in a way that signals errors in the prediction of rewarding events, which matches the error term of temporal-difference learning — [Schultz, Dayan & Montague 1997, Science](https://doi.org/10.1126/science.275.5306.1593) [V, Europe PMC record; PR].
2. In a three-factor learning rule a synapse changes only when presynaptic activity, postsynaptic state and a shared neuromodulatory signal coincide; the pre/post coincidence leaves a short-lived "eligibility trace" so a later signal can still act on it, and dopamine (reward prediction error), acetylcholine, noradrenaline and serotonin (novelty, surprise) are all candidate third factors, with the authors warning the mapping is not one-to-one and the timing evidence is incomplete — [Frémaux & Gerstner 2016, Front. Neural Circuits](https://www.frontiersin.org/journals/neural-circuits/articles/10.3389/fncir.2015.00085/full) [V; PR].
3. Later experiments support eligibility traces lasting on the order of seconds, which is what is needed to link millisecond spikes to behavioural outcomes — [Gerstner et al. 2018, Front. Neural Circuits](https://doi.org/10.3389/fncir.2018.00053) [V, Europe PMC record; PR].
4. Repeatedly pairing a tone with electrical stimulation of the nucleus basalis (the cholinergic "this is important" broadcast) caused large, progressive reorganisation of adult rat auditory cortex, the kind of change depended on the features of the paired sound, and no behavioural task was needed — [Kilgard & Merzenich 1998, Science](https://doi.org/10.1126/science.279.5357.1714) [V, Europe PMC record; PR].
5. Pairing a tone with stimulation of ventral tegmental dopamine neurons enlarged the cortical area for that tone, sharpened responses to it, and selectively reduced responses to neighbouring frequencies — [Bao, Chan & Merzenich 2001, Nature](https://doi.org/10.1038/35083586) [V, Europe PMC record; PR].
6. Human fMRI during instrumental learning maps the ventral striatum onto the "critic" (predicts future reward) and the dorsal striatum onto the "actor" — [O'Doherty et al. 2004, Science](https://doi.org/10.1126/science.1094285) [V, Europe PMC record; PR]; a review of basal-ganglia actor-critic models cautions that proposed critic circuits rest on assumptions inconsistent with known anatomy and offers an alternative in which the basal ganglia do reinforcement-biased dimensionality reduction of cortical input — [Joel, Niv & Ruppin 2002, Neural Networks](https://doi.org/10.1016/s0893-6080(02)00047-3) [V, Europe PMC record; PR].

Related (used in the geometry section): the visual system makes natural video trajectories straighter in its internal representation, measured perceptually in humans and then in macaque V1 population activity; artificial sequences get more curved — [Hénaff, Goris & Simoncelli 2019, Nat. Neurosci.](https://doi.org/10.1038/s41593-019-0377-4) [V, Europe PMC; PR]; [Hénaff et al. 2021, Nat. Commun.](https://doi.org/10.1038/s41467-021-25939-z) [V, Europe PMC; PR].

### Inferences
- The nucleus-basalis and VTA pairing results are the closest biological match to our need: a scalar "this mattered" signal, paired with a stimulus, reallocates representational capacity toward that stimulus and away from its neighbours. In ML terms that is a re-weighting of the encoder's update, not a new prediction target.
- The Joel/Niv/Ruppin "reinforcement-biased dimensionality reduction" reading is conceptually the same thing as a value-shaped latent: compress, but keep what predicts outcomes.
- Eligibility traces map to hindsight goal relabelling: the "outcome" arrives later in the same trajectory and is credited back to earlier states.

### Gaps
- No ML paper was found that implements an explicit three-factor or nucleus-basalis-style gate (for example a TD-error-weighted or surprise-weighted encoder loss) inside a self-supervised world model: not found in 1 search. The search returned only spiking-network reviews ([arXiv 2504.05341](https://arxiv.org/abs/2504.05341v2) [S; PP]) and circuit models.
- Original Schultz recording papers and the Kilgard/Bao full texts were not opened; only abstracts.

---

## Q1. Reward/value-defined representations: what each keeps, what it drops, and the known cost

### Takeaway
All of these define "useful" as "needed to predict reward or value", so they keep reward-relevant state and are free to drop everything else; the recurring costs are a weak or degenerate training signal when reward is sparse, and a latent that is only as general as the set of rewards/value functions it was trained on. None can be used as-is on reward-free demonstrations; the only route is to invent a goal-reaching pseudo-reward, which turns them into the goal-conditioned methods of Q2.

### Cited Findings

| Method | Keeps | Drops | Cost / caveat | Source |
|---|---|---|---|---|
| Bisimulation metrics / DBC | Latent distances are trained to match bisimulation distances (behavioural similarity), so information that matters for control is kept | Task-irrelevant detail such as distractor backgrounds; no pixel reconstruction | See Kemertas and Zang rows | [Zhang et al., ICLR 2021 oral](https://arxiv.org/abs/2006.10742) [V; PR] |
| Robust bisimulation | n/a | n/a | Embedding pathologies traced to an under-constrained dynamics model; embedding norm depends unstably on reward when rewards are sparse; fixes are a norm constraint, intrinsic rewards and latent regularisation | [Kemertas & Aumentado-Armstrong, NeurIPS 2021](https://arxiv.org/abs/2110.14096) [V; PR] |
| Bisimulation offline | n/a | n/a | Works online, underperforms offline because of missing transitions; needs an expectile operator and reward scaling to avoid feature collapse | [Zang et al., NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/5a1667459d0cdeb2fe6b2f0dffc5cb9d-Abstract.html) [S; PR] |
| Value Prediction Network | Abstract states trained to predict future value and reward under options | Observations are never predicted | Motivation given: observation models are hard, planning only needs value-relevant outcomes | [Oh, Singh & Lee, NeurIPS 2017](https://arxiv.org/abs/1707.03497) [V; PR] |
| MuZero | Model predicts reward, policy and value, "the quantities most directly relevant to planning" | The abstract does not say observations are not reconstructed; that is [B] | EfficientZero adds a self-supervised consistency loss on top of MuZero for the low-data regime; the abstract I opened does not state this, so it is [B] | [Schrittwieser et al.](https://arxiv.org/abs/1911.08265) [V; PP on the page]; [EfficientZero, NeurIPS 2021](https://arxiv.org/abs/2111.00210) [V for existence; claim is B] |
| Value-aware model learning | Model errors are weighted by their effect on the value function | Value-irrelevant prediction error | Not opened | [Farahmand et al., AISTATS 2017](https://proceedings.mlr.press/v54/farahmand17a.html) [B; PR] |
| Value equivalence principle | Two models are equivalent if they give identical Bellman updates for a chosen set of policies and functions | Anything that set cannot see | As the set of policies/functions grows the equivalent class shrinks to the one true model, so "value-relevant" is always relative to the chosen set; named as the principle behind VPN, TreeQN, MuZero | [Grimm, Barreto, Singh & Silver, NeurIPS 2020](https://arxiv.org/abs/2011.03506) [V; PR] |
| TD-MPC | Latent dynamics "shaped by the task" and a terminal value function, trained jointly by TD learning | No reconstruction | See sparse-reward rows | [Hansen, Wang & Su](https://arxiv.org/abs/2203.04955) [V; PP on the page] |
| TD-MPC2 | Decoder-free world model; losses are joint-embedding prediction + reward prediction + TD value ([S] for the loss list) | Observations | A 2026 paper argues the consistency objective alone admits constant representations, so reward/value supervision is what keeps the latent informative ([arXiv 2603.18202 or 2603.07083](https://arxiv.org/pdf/2603.18202) [S; PP], attribution between the two IDs not resolved) | [Hansen, Su & Wang, ICLR 2024](https://arxiv.org/abs/2310.16828) [V; PR] |
| TD-MPC + reconstruction | n/a | n/a | Adding a reconstruction loss to TD-MPC is reported to give a more stable training signal and better sample efficiency on DMControl | [Matthies et al. 2023](https://arxiv.org/abs/2304.07219) [V; PP] |
| TIA | Two models reconstruct cooperatively; one holds reward-correlated features | The other model is trained adversarially to be independent of reward and absorbs distractors | Needs reward; evaluated on visual control with natural distractors | [Fu, Yang, Agrawal & Jaakkola](https://arxiv.org/abs/2106.15612) [V; PP on the page] |
| DreamerV3 | Abstract opened says only "learns a model of the environment"; reconstruction + reward + continue heads are [B] | n/a | n/a | [Hafner et al.](https://arxiv.org/abs/2301.04104) [V abs only; heads are B] |
| RePo | Latent is maximally predictive of dynamics and reward while information flowing in from the observation is constrained | Redundant image information | Authors state the encoder is "not invariant under significant distribution shift" and add a reward-free test-time alignment step | [Zhu, Simchowitz, Gadipudi & Gupta](https://arxiv.org/abs/2309.00082) [V; PP on the page] |

### Inferences
- With no reward labels, the only reward one can write down for our data is the goal-reaching indicator (−1 per step until the goal frame). That is maximally sparse, which is exactly the regime where bisimulation and decoder-free value-only models are reported to degrade. Using it anyway gives goal-conditioned value learning (HILP, VF-JEPA in Q2/Q4).
- The value-equivalence result is the cleanest statement of the "too task-specific" cost: a representation shaped by one family of goals is only guaranteed to keep what that family distinguishes. If cube rotation never changes time-to-goal in the data, a value-defined latent has no reason to keep it.

### Gaps
- No controlled head-to-head of reward-only versus reconstruction signals under sparse reward was found (1 search; closest is the TD-MPC + reconstruction paper).
- VAML, the DreamerV3 heads and the EfficientZero consistency-loss claim were not verified this session.
- None of these methods was found applied to a SIGReg-regularised JEPA.

---

## Q2. Reward-free goal-relevance signals: which can be trained from expert-only demonstrations with hindsight goals, what they do to small objects, and how they score on OGBench cube

### Takeaway
Temporal-distance and goal-conditioned value objectives are the standard reward-free stand-in for a critic and most need only (state, next state, later state) triples, but the published evidence says they depend heavily on state coverage, and the ones built on pure metric/contrastive structure (QRL, CRL) score poorly on OGBench cube manipulation. Importantly, the official OGBench cube success test ignores cube orientation, so no leaderboard number says anything about rotation.

### Cited Findings

**What each method learns and what data it needs**

- Time-contrastive networks: simultaneous views of the same moment are pulled together and temporal neighbours pushed apart, giving features that vary with time and ignore viewpoint, lighting, background; trained on unlabeled multi-view video — [Sermanet et al.](https://arxiv.org/abs/1704.06888) [V; PP on the page].
- R3M: time-contrastive loss + video-language alignment + L1 sparsity on Ego4D human video, used frozen; +20% over from-scratch on 12 simulated manipulation tasks — [Nair et al., CoRL 2022](https://arxiv.org/abs/2203.12601) [V; PR].
- VIP: casts representation learning from video as offline goal-conditioned RL in dual form; needs no actions or rewards; acts as an implicit time-contrastive objective; embedding distance to a goal image is the reward; trained on Ego4D — [Ma et al., ICLR 2023](https://arxiv.org/abs/2210.00030) [V; PR]. LIV extends this to language and image goals on action-free annotated video — [Ma et al., ICML 2023 extended version](https://arxiv.org/abs/2306.00958) [V; PR].
- HILP: learn φ so that ‖φ(s) − φ(g)‖ equals the optimal temporal distance, by fitting V(s,g) = −‖φ(s) − φ(g)‖ with an IQL-style expectile TD loss, reward −1 per step, hindsight-relabelled goals. The representation loss has no action term; only the later policy stage needs actions — [Park, Kreiman & Levine, ICML 2024](https://arxiv.org/html/2402.15567v2) [V; PR].
- QRL: uses the fact that optimal goal-reaching values are a quasimetric (an asymmetric distance) and trains a quasimetric model with a dedicated objective — [Wang, Torralba, Isola & Zhang, ICML 2023](https://arxiv.org/abs/2304.01203) [V; PR].
- Contrastive RL: contrastive learning on action-labelled trajectories makes the inner product of representations equal a goal-conditioned value function — [Eysenbach et al., NeurIPS 2022](https://arxiv.org/abs/2206.07568) [V; PR]. C-learning: train a classifier to tell future states from random ones, which estimates the future-state density — [Eysenbach, Salakhutdinov & Levine, ICLR 2021](https://arxiv.org/abs/2011.08909) [V; PR].
- ICVF: a TD objective over "intentions" learned from passive data with no actions or rewards, producing state representations for later value learning — [Ghosh, Bhateja & Levine](https://arxiv.org/abs/2304.04782) [V; PP on the page].
- HIQL: one action-free goal-conditioned value function; a high-level policy predicts a latent subgoal representation taken from that value function; argued to be robust because values for nearby goals are more accurate than for far ones — [Park, Ghosh, Eysenbach & Levine, NeurIPS 2023](https://arxiv.org/abs/2307.11949) [V; PR].
- Forward-backward representations: learned by TD without reward; give near-optimal policies for any reward specified afterwards; assumes an exploration scheme or replay buffer — [Touati & Ollivier](https://arxiv.org/abs/2103.07945) [V; PP on the page].
- Laplacian representation: smallest eigenvectors of the state-transition graph Laplacian under the behaviour policy, approximated model-free at scale; improves goal-achieving RL — [Wu, Tucker & Nachum](https://arxiv.org/abs/1810.04586) [V; PP on the page]. Proto-value functions (Mahadevan & Maggioni 2007) and successor features (Barreto et al. 2017) were not opened [B].
- Temporal Representation Alignment: a loss tying the representation of the current state to that of a future state, without RL — [Myers et al. 2025](https://arxiv.org/abs/2502.05454) [V; PP].
- Dual goal representations: describe a goal by its temporal distances from all other states; provably sufficient for an optimal goal-reaching policy and able to filter exogenous noise; improves offline goal reaching on 20 state- and pixel-based OGBench tasks — [Park, Mann & Levine, ICLR 2026](https://arxiv.org/abs/2510.06714) [V; PR]. A secondary summary gives cube-double-play going from about 35% to 60% [S].
- Counter-evidence on goal representations: on OGBench navigation, degrading an exact temporal-distance goal representation barely changes performance, while the same interventions on the current-state representation more than double success — [Sakib et al., Sept 2026](https://arxiv.org/abs/2609.39901) [V; PP]. Navigation only.

**OGBench facts that matter for us**

- Benchmark: 8 environment types, 85 datasets, six reference algorithms (GCBC, GCIVL, GCIQL, QRL, CRL, HIQL) — [Park, Frans, Eysenbach & Levine, ICLR 2025](https://arxiv.org/abs/2410.20092) [V; PR].
- **Cube success ignores orientation.** The appendix states that for cubes only the distance between goal and current positions counts, and cube orientations are ignored — [OGBench, ar5iv](https://ar5iv.labs.arxiv.org/html/2410.20092) [V; PR].
- Cube "play" data: open-loop, non-Markovian scripted policy that repeatedly picks a random block and places it at a random location or on another block, with temporally correlated action noise; cube-single-play is 1M transitions in 1,000 episodes of length 1,000; pixel tasks use 64×64×3 images — [OGBench, ar5iv](https://ar5iv.labs.arxiv.org/html/2410.20092) [V; PR].
- Goal sampling for value learning mixes (current state, same-trajectory future, geometric future, random dataset state) at (0.2, 0, 0.5, 0.3); policy extraction uses same-trajectory futures only — [OGBench, ar5iv](https://ar5iv.labs.arxiv.org/html/2410.20092) [V; PR]. Note that 30% of value-learning goals are random dataset states, i.e. not hindsight goals from the same trajectory.
- Success rates (%), averaged over five evaluation goals — [OGBench, ar5iv](https://ar5iv.labs.arxiv.org/html/2410.20092) [V; PR]:

| Task | GCBC | GCIVL | GCIQL | QRL | CRL | HIQL |
|---|---|---|---|---|---|---|
| cube-single-play | 6 | 53 | 68 | 5 | 19 | 15 |
| cube-double-play | 1 | 36 | 40 | 1 | 10 | 6 |
| cube-triple-play | 1 | 1 | 3 | 0 | 4 | 3 |
| cube-quadruple-play | 0 | 0 | 0 | 0 | 0 | 0 |
| cube-single-noisy | 8 | 71 | 99 | 25 | 38 | 41 |
| visual-cube-single-play | 5 | 60 | 30 | 41 | 31 | 89 |
| visual-cube-double-play | 1 | 10 | 1 | 5 | 2 | 39 |
| visual-cube-triple-play | 15 | 14 | 15 | 16 | 17 | 21 |
| visual-cube-quadruple-play | 8 | 0 | 7 | 5 | 4 | 14 |

- Authors' reading: CRL "excels in locomotion but underperforms in manipulation"; HIQL is strongest on pixel manipulation and much weaker from states; GCIQL "tends to work best in manipulation tasks" from states — [OGBench, ar5iv](https://ar5iv.labs.arxiv.org/html/2410.20092) [V; PR].
- Zero-shot RL protocol (not the same as the table above): on OGBench cube-single from pixels, TD-JEPA 67.8, FB 62.0, HILP 56.4, BYOL-γ 76.4; from proprioception TD-JEPA 34.2, FB 49.6, HILP 74.2, BYOL-γ 79.4; cube-double from proprioception TD-JEPA 3.6, FB 2.6, HILP 20.0 — [Bagatella et al., TD-JEPA](https://arxiv.org/html/2510.00739v1) [V; venue ICLR 2026 per S].

**World-model planners on OGBench cube (each paper uses its own protocol)**

- LeWM's cube data is its own collection: single-cube variant, 10,000 episodes of 200 steps from the benchmark's data-collection heuristic; planning cost is ‖ẑ_H − z_g‖² optimised with CEM; cube success rates appear only in a figure. The project page says DINO-WM "retains an edge" on OGBench-Cube — [LeWM HTML](https://arxiv.org/html/2603.19312) and [project page](https://le-wm.github.io/) [V; venue NeurIPS 2026 per S; PJ]. A search snippet instead says the paper claims LeWM beats DINO-WM on Cube at fixed FLOPs [S]; the two statements were not reconciled.
- LeWM baseline 52% → 68% with a temporal spectral kernel (CEM, goals 25 steps ahead, 100 tasks, official play data plus generated failure rollouts) — [SpecWM, arXiv 2610.15429](https://arxiv.org/abs/2610.15429) [V; PP].
- DINO-WM 72.5, LeWM 67.7, SCALE-All 74.6, SWIM 75.9 on Cube; 16 to 34% on Cube-Double/Triple/Quadruple (CEM, 5 seeds × 600 episodes) — [SWIM, arXiv 2610.36662](https://arxiv.org/html/2610.36662) [V; PP].
- SIGReg-BN (LeWM-style) 87.4 ± 0.8, stop-gradient 80.4, stop-gradient + straightening 85.4, VICReg 69.6, Slow SVReg 89.1 ± 1.6 (six seeds, 80k steps) — [Content-Geometry Tradeoff, arXiv 2611.35007](https://arxiv.org/html/2611.35007) [V; PP].
- Flat LeWM 32.0% → 63.3% when the Euclidean goal cost is replaced by a learned temporal metric (gradient planner) — [Time-to-Goal, arXiv 2611.05847](https://arxiv.org/html/2611.05847) [V; PP].
- PSG-JEPA 95.0% vs LeWM 80.7% [S, [arXiv 2608.06799](https://arxiv.org/abs/2608.06799)]; physically grounded JEPA 87% — [arXiv 2609.03565](https://arxiv.org/abs/2609.03565) [V abs; PP].

**What these signals do to small task-relevant objects (direct evidence is thin)**

- In SpecWM's probing on OGBench Scene, the temporal kernel averages R² ≈ 0.84 against 0.93 for a simulator-state kernel; the cube row reads about 0.79 (temporal) vs 0.96 (state), with the caveat that the table was garbled in extraction; proprioception kernels keep the robot configuration and largely omit object states; SpecWM "does not always beat LeWM on probing" — [SpecWM HTML](https://arxiv.org/html/2610.15429) [V; PP].
- Plain predictive JEPAs already keep cube position but not cube rotation: LeWM's own probe table on OGBench-Cube gives linear-probe Pearson r of 0.997 for block position, 0.991 for end-effector position, 0.938 for gripper, but 0.087 for block quaternion and 0.062 for block yaw; PLDM is similar (0.066, 0.061) and DINO-WM only slightly better (0.257, 0.176). The paper says all three methods struggle to recover block orientation — [LeWM HTML, Table 4](https://arxiv.org/html/2603.19312) [V].

### Inferences
- **Which can run on expert-only demos with hindsight goals (mechanically):** anything whose loss needs only ordered frames from one trajectory: time-contrastive/R3M-style losses, VIP, ICVF, the HILP representation stage, QRL-style metric learning, temporal ranking heads (Time-to-Goal), temporal spectral kernels (SpecWM), TRA. CRL as published uses actions in the critic, and FB/TD-JEPA learn policies, so they need actions too (we have them). "Mechanically possible" is not "works": see the coverage evidence in Q6.
- The official OGBench GCRL numbers and the world-model planner numbers are not comparable. GCRL uses five fixed long-horizon evaluation goals; the JEPA papers use goal images 25 steps ahead sampled from data, often on a different dataset. LeWM's own cube number ranges from 32% to 87% across the papers above, so protocol dominates.
- Because OGBench cube success ignores orientation, a model that learns to encode rotation cannot show it through the standard success rate. Showing it needs a rotation-sensitive goal test plus a probe.
- A temporal-distance signal rewards encoding rotation only to the extent that rotation changes time-to-goal in the data. If arm pose and cube position already predict steps-to-goal, rotation adds little and may stay unencoded. This is a prediction, not a finding.

### Gaps
- No paper opened reports cube orientation probes under any temporal-distance, value or contrastive objective. LeWM Table 4 is the only orientation probe found.
- No head-to-head of a world-model planner and HIQL/GCIQL/CRL/QRL on OGBench cube under one protocol: not found in 2 searches. LeWM's Figure 6 includes GCBC/GCIVL/GCIQL but the numbers are not in the text.
- Whether the OGBench scripted cube policy deliberately varies cube yaw was not checked.
- VIP/R3M/LIV behaviour on small objects: no direct evidence found.
- OGBench has since had leaderboard updates I did not look for.

---

## Q3. Latent geometry for planning: straightening, temporal-distance alignment, spectral alignment, content-geometry tradeoff

### Takeaway
Both named papers exist and were opened. 2026 work shows that making latent distance track progress (straightening, temporal kernels, learned metrics) improves planning, and also that better geometry can cost content: the pose of a mostly-resting manipulated object is the first thing lost.

### Cited Findings
- **Temporal Straightening for Latent Planning** (Wang, Bounou, Zhou, Balestriero, Rudner, LeCun, Ren; arXiv March 2026; ICML 2026 per [S]): adds L_curv = 1 − cos(v_t, v_{t+1}) with v_t = z_{t+1} − z_t to a stop-gradient JEPA prediction loss. Encoder is frozen DINOv2 plus a trainable projector, or a ResNet from scratch. Gradient-descent planner open-loop/MPC success with straightening: Wall 90.67/100, UMaze 94.00/100, Medium 82.67/98.67, PushT 77.33/85.33, against DINO-WM 52.67/76.67, 35.33/80.67, 40.83/76.67, 56.00/66.00. Straightened latent distances match A* geodesic distance. Theory covers linear dynamics only (better-conditioned planning Hessian). Stated limits: symmetric Euclidean cost is suboptimal for irreversible dynamics (quasimetrics suggested); only 2D goal-reaching tasks; cites Hénaff et al. 2019 as motivation — [arXiv 2603.12231 HTML](https://arxiv.org/html/2603.12231v2) [V; PR per S].
- **Control-Geometry Straightening** (Fu & Ning, Sept 2026): one auxiliary loss matching pairwise cosine similarities among actions to those among latent differences; up to +20 points over LeWM and +12.6 over LeWM + temporal straightening with 128 candidates, four environments — [arXiv 2609.35603](https://arxiv.org/abs/2609.35603) [V abs; PP].
- **World Modeling through Spectral Alignment / SpecWM** (Molin, Peng, Bagatella, Balestriero; 11 Oct 2026): exists as arXiv 2610.15429. Encoder Gram matrix is trained to match a tempered, double-centred target kernel K = exp(−d/σ); the self-supervised "temporal kernel" uses d = |i − j| within a trajectory and excludes cross-trajectory pairs; a cosine prediction loss is kept; no SIGReg (collapse is handled by the spectral target plus fixed-norm embeddings). Setup is ViT-T/14, 192-d latent, 6-layer predictor, i.e. LeWM-sized. In an idealised setting the temporal kernel's optimum is the behavioural successor measure. CEM success LeWM → SpecWM: Cube 52 → 68, Scene 49 → 77, CALVIN 29 → 51. Kernel choice controls which physical quantities are recoverable. Stop-gradient on the target lowers planning success. Authors note planning success is "not entirely correlated with probing accuracy" — [abs](https://arxiv.org/abs/2610.15429), [HTML](https://arxiv.org/html/2610.15429) [V; PP].
- **The Content-Geometry Tradeoff in World Models: When JEPA Learns Latent Maps** (Ren, Wang, Hoang, Kuang, LeCun; 19 Nov 2026): exists as arXiv 2611.35007. Defines geometry as latent distance changing smoothly with progress, and content as task factors staying decodable. SVReg (a one-sided variance floor on random projections, no stop-gradient) gives smooth, progress-tracking latents but can discard "slowly changing, hard-to-predict factors, such as the pose of a manipulated object". Stated reason: a manipulated object rests most of the time and moves only through contact, so the action explains little of its variance and the latent trades it for an action-driven factor such as the arm. Slow SVReg adds a slowness term on a few "slow channels" and a gated residual predictor. On OGBench-Cube, SIGReg-BN plans second best despite weaker geometry, which the authors call a content effect. The text discusses cube height and gripper contact, not rotation. Temporal straightening is compared; value or temporal-distance objectives are not — [abs](https://arxiv.org/abs/2611.35007), [HTML](https://arxiv.org/html/2611.35007) [V; PP].
- **SD-JEPA** (Thil, Read, Kaddah, Doquet; May 2026): splits a LeWM-style latent into a small "progression" subspace shaped by a temporal triplet loss and a large content subspace shaped by a distributional regulariser; plans about as well as the unsplit model on four benchmarks — [arXiv 2605.31111](https://arxiv.org/abs/2605.31111) [V abs; PP]. Per-environment deltas (Two-Room +3, Reacher +2, Push-T +1.3, Cube −2 at k = 2) and the remark that a triplet loss on the whole latent removed the gains are [S].
- **Intrinsic-energy JEPAs induce quasimetric spaces** (Kobanda & Radji, Feb 2026): theory-only; argues symmetric energies are structurally mismatched with one-way reachability and recommends asymmetric energies when direction matters — [arXiv 2602.12245](https://arxiv.org/abs/2602.12245) [V abs; PP].
- **One-step prediction fidelity is a poor proxy for planning** (Cheung & He, Oct 2026): across checkpoints, correlation between one-step error and planning success was r = −0.010 in one environment; a matched continued-training control absorbed the whole fidelity gain previously credited to an auxiliary objective — [arXiv 2610.19375](https://arxiv.org/abs/2610.19375) [V abs; PP].
- JEPA-WMs study (Terver et al.): examines architecture, objective and planner choices and reports a combined model beating DINO-WM and V-JEPA 2-AC — [arXiv 2512.24497](https://arxiv.org/abs/2512.24497) [V abs; PP].

### Inferences
- SpecWM is the closest published test of "temporal-distance alignment inside a LeWM-sized JEPA on OGBench cube from pixels", and its temporal kernel needs only frame order within a trajectory, so it is compatible with expert demonstrations in principle. It replaces SIGReg; whether a temporal kernel can be added alongside SIGReg was not reported in the portion read.
- The Content-Geometry paper gives a mechanism for our observation: objects that rarely move are cheap to drop under predictive plus variance pressure. Rotation of a cube is an even smaller, rarer signal than height, so the same mechanism plausibly applies, but the paper does not test rotation.
- Geometry-only fixes (straightening, CGS) act on how the latent moves, not on what it contains, so they should not be expected to add rotation information that the encoder dropped.

### Gaps
- Appendices of both SpecWM and Content-Geometry were truncated; per-kernel planning numbers and the with/without-failure-data ablation numbers (SpecWM Figure 7) were not readable.
- No straightening result on OGBench cube with an end-to-end SIGReg encoder was read directly, apart from "SG + straightening" 85.4 in the Content-Geometry table and "LeWM+TS" in the CGS abstract.

---

## Q4. LeCun (2022): what the intrinsic cost and trainable critic do, and has anyone trained a JEPA encoder with a critic/cost signal?

### Takeaway
In the 2022 proposal the cost module is a fixed intrinsic cost plus a trainable critic that predicts future intrinsic cost, and the world model is trained by self-supervised criteria that do not involve the cost. In practice the main JEPA planners (V-JEPA 2-AC, DINO-WM, PLDM, LeWM) use no critic at all; the only opened work that trains a JEPA encoder directly with a goal-conditioned value loss is a small December 2025 preprint on two navigation tasks.

### Cited Findings
- Cost module: the intrinsic cost is "hard-wired and immutable (not trainable)" and computes immediate discomfort; the critic is "a trainable module that predicts future values of the intrinsic cost"; short-term memory stores past states and intrinsic costs to tune the critic; the JEPA is trained with regularised self-supervised criteria (informative representations, predictability, limited latent information), learned "largely by passive observation"; the cost is differentiable so its gradient can be back-propagated through other modules "for planning, reasoning, or learning" — [Meta AI blog summarising the paper](https://ai.meta.com/blog/yann-lecun-advances-in-ai-research/) [V; BL].
- Critic training as described in the paper: the critic retrieves a past state vector together with an intrinsic energy at a later time and is adjusted to reduce the prediction gap — quoted in a search snippet of the paper text [S]; the [OpenReview page](https://openreview.net/forum?id=BZ5a1r-kVsf) itself returned a browser-verification wall and was not read.
- V-JEPA 2-AC: encoder frozen; only the action-conditioned predictor is trained (teacher-forcing + two-step rollout L1 losses) on under 62 hours of Droid video; planning minimises L1 distance between predicted and goal-image representation with CEM; no reward, value function, critic or learned cost. Averages over two labs: reach 100%, grasp cup 65%, grasp box 25%, pick-and-place cup 80% and box 65% (Octo: 15% and 10%). Pick-and-place relied on sub-goal images; sensitive to camera position — [V-JEPA 2 HTML](https://arxiv.org/html/2506.09985v1) [V; PP].
- PLDM: JEPA-style latent dynamics with a VICReg-inspired objective and inverse dynamics, planning with MPPI on latent goal distance plus an ensemble-variance penalty; authors state it "is not using rewards, neither explicitly nor implicitly"; no value or critic. Compared with HIQL, CRL, GCIQL, GCBC and HILP on navigation: model-free RL wins with plentiful good data, planning generalises better to unseen layouts and is more data-efficient; HILP's representation captured distances in training mazes but failed on unseen mazes; manipulation was not tested — [Sobal et al., abs](https://arxiv.org/abs/2502.14819), [HTML](https://arxiv.org/html/2502.14819v4) [V; PP].
- DINO-WM: frozen DINOv2 patch features with a learned predictor (as described by the Temporal Straightening paper that uses it as baseline) — [arXiv 2603.12231 HTML](https://arxiv.org/html/2603.12231v2) [V, indirect; DINO-WM's own paper not opened].
- **Value-guided action planning with JEPA world models** (Destrade, Bounou, Le Lidec, Ponce, LeCun; 28 Dec 2025; workshop poster per [S]): the encoder itself is trained so that V(s,g) = −‖E(s) − E(g)‖ via IQL expectile regression with cost 1[s ≠ g] (no reward labels), goals being trajectory end states and random batch states; a quasimetric variant is also tried. Success on Wall-small / Wall-big / Maze: VCReg prediction baseline 0.55 / 0.89 / 0.54; value loss 0.63 / 0.94 / 0.49; quasimetric value loss 0.71 / 0.96 / 0.63. Adding the JEPA prediction loss to the value loss hurt in most settings (0.61 / 0.85 / 0.43 for the quasimetric variant), adding VCReg hurt, and a two-encoder design did not help. The best variant trains the encoder with the value loss first and the predictor afterwards. No seeds or confidence intervals reported; names HILP as its main inspiration — [arXiv 2601.00844 HTML](https://arxiv.org/html/2601.00844v1) [V; PP].
- **TD-JEPA** (Bagatella et al.; ICLR 2026 per [S]): reward-free TD training of a state encoder, task encoder, policy-conditioned multi-step predictor and policies; the predictor recovers successor features in latent space; an idealised analysis shows covariances are preserved so the latent does not collapse under suitable initialisation; guarantees rely on symmetry; behaviour-cloning regularisation is used on OGBench. OGBench pixel average: TD-JEPA 41.34, FB 39.89, HILP 32.56, BYOL-γ 41.58 — [arXiv 2510.00739 HTML](https://arxiv.org/html/2510.00739v1) [V].
- **"JEPA for RL"** (Kenneweg, Kenneweg & Hammer; ESANN 2025): adapts JEPA to RL from images, discusses collapse and its prevention, example data on CartPole only; the abstract page does not say whether a reward or critic signal trains the encoder — [arXiv 2504.16591](https://arxiv.org/abs/2504.16591) [V abs; PR].
- **BeJEPA** (Oct 2026): JEPA world model trained jointly with a goal-conditioned policy online; a "Successor Predictor" compresses the policy's discounted future state embeddings and "increasingly organizes" the representation around long-term behaviour; humanoid tracking — [arXiv 2610.23127](https://arxiv.org/abs/2610.23127) [V abs; PP]. Online, not offline.
- **CriticJEPA** (Nov 2026): uses a frozen hierarchical JEPA's rollout cost as a critic to rank action proposals from a flow-matching model trained on reward-free trajectories with hindsight goals; nothing in the encoder is trained. OGBench Cube 49.3 → 92.0 (two levels) and 48.7 → 100 (three levels) against the H-JEPA gradient planner — [arXiv 2611.32357 HTML](https://arxiv.org/html/2611.32357) [V; PP].
- **Time-to-Goal** (Nov 2026): a 0.18M-parameter MLP on a frozen LeWM, trained with a margin ranking loss on (anchor, nearer, farther) frames from offline trajectories, replaces the Euclidean goal cost. Success flat LeWM → T2G: Cube 32.0 → 63.3, AntMaze 18.0 → 58.7, FourRoom 40.7 → 78.7, Push-T 40.0 → 51.3. A dense version of the cost collapses on Cube to 4.0% — [arXiv 2611.05847 HTML](https://arxiv.org/html/2611.05847) [V; PP].

### Inferences
- A learned critic can enter a JEPA planner at three points, with decreasing invasiveness: (1) train the encoder with it (VF-JEPA, SpecWM's temporal kernel, SD-JEPA's progression subspace); (2) keep the encoder frozen and learn a new cost head (Time-to-Goal); (3) keep everything frozen and only rank proposals (CriticJEPA). Only option 1 can change what the encoder contains. Options 2 and 3 can only re-weight information already there, so they cannot fix a rotation probe of r ≈ 0.06.
- The one direct test of option 1 with an IQL value loss found that the value loss and the JEPA prediction loss interfered when summed. That is two toy navigation tasks without seeds, so it is a warning, not a result to rely on.

### Gaps
- LeCun's paper text was not opened (OpenReview blocked automated access; two mirror attempts failed). The description rests on Meta's blog and a snippet.
- No work was found that trains an end-to-end SIGReg/LeWM-style encoder with a goal-conditioned value (critic) loss on OGBench cube: not found in 2 searches. SpecWM (temporal kernel, no SIGReg) and Time-to-Goal (frozen encoder) are the nearest.
- "JEPA for RL" full text not read.

---

## Q5. Goal-conditioned or cost-shaped world-model objectives (2025 to 2026) aimed at "the planner cost ignores a small but task-critical variable"

### Takeaway
Several 2026 preprints attack this exact symptom on LeWM-style models, and they split into reward-free fixes (inverse dynamics, temporal kernels, slowness, learned temporal cost) and fixes that use privileged simulator state or proprioception. None of the ones opened evaluates cube rotation.

### Cited Findings
- **Inverse dynamics on encoder and predicted latents** (Strohm et al., Oct 2026): on a pushing benchmark with several small objects, a LeWM that solves PushT succeeds on under 1% of trials; probes show the latent is nearly action-insensitive and pusher/object positions cannot be decoded. One inverse-dynamics auxiliary loss raises success from 0.003 to 0.35 (0.16 on the hard tier). A cheap action-sensitivity probe acts as an empirical necessary condition for planning — [arXiv 2610.03137](https://arxiv.org/abs/2610.03137) [V abs; PP]. Reward-free.
- **Temporal spectral kernel** (SpecWM): Cube 52 → 68; "kernel choice strongly controls which physical quantities can be recovered" — [arXiv 2610.15429](https://arxiv.org/abs/2610.15429) [V; PP]. Reward-free in its temporal form.
- **Slowness term + gated residual predictor** (Slow SVReg): built specifically to retain slowly changing object pose; Cube 89.1 vs 87.4 for SIGReg-BN — [arXiv 2611.35007](https://arxiv.org/html/2611.35007) [V; PP]. Reward-free.
- **Learned temporal metric as planning cost** (Time-to-Goal): Cube 32.0 → 63.3 on a frozen LeWM — [arXiv 2611.05847](https://arxiv.org/html/2611.05847) [V; PP]. Reward-free.
- **Progression subspace** (SD-JEPA): a few percent of dimensions track task progress and change most at grasps and releases — [arXiv 2605.31111](https://arxiv.org/abs/2605.31111) [V abs; PP]. Reward-free.
- **Behaviour-weighted state distances** (SWIM, Oct 2026): learns a gate per simulator-state coordinate from an inverse-dynamics model ("which state changes explain the recorded actions"), then makes latent distances correlate with the gated state distance on top of LeWM's prediction + SIGReg losses. Needs simulator state at training time; no reward. Gains over uniform state weighting are about one point (Cube 74.6 → 75.9); LeWM is 67.7 — [arXiv 2610.36662 HTML](https://arxiv.org/html/2610.36662) [V; PP].
- **State grounding**: PSG-JEPA ties latents to proprioceptive state and multi-horizon joint-angle changes during training only — [arXiv 2608.06799](https://arxiv.org/abs/2608.06799) [V abs; PP]; "physically grounded" JEPA adds inverse dynamics plus state alignment, with state alignment improving over inverse dynamics alone on all four tasks, 87% on OGBench-Cube — [arXiv 2609.03565](https://arxiv.org/abs/2609.03565) [V abs; PP]. Both use state labels of some kind.
- Position paper: a world-model latent should be judged by the sufficiency constraint it was built for; predictive sufficiency and control sufficiency are different things — [Kim, arXiv 2605.01694](https://arxiv.org/abs/2605.01694) [V abs; PP, no experiments].
- Seen in snippets only, not opened: Hamiltonian JEPA ([2609.33497](https://arxiv.org/pdf/2609.33497)), WARP-JEPA ([2611.10806](https://arxiv.org/pdf/2611.10806)), temporal context-aware grounding ([2610.28483](https://arxiv.org/pdf/2610.28483)), WorldDP object-centric planning ([2606.08775](https://arxiv.org/html/2606.08775)), WA-JEPA ([2611.19183](https://arxiv.org/pdf/2611.19183)), "Short Hops, Long Plans" ([2612.11606](https://arxiv.org/pdf/2612.11606)) [all S; PP].

### Inferences
- The reward-free fixes share one idea: add a second question the latent must answer besides "what comes next" (which action caused this, how far apart in time are these frames, what stays the same). Each is a different stand-in for "this matters".
- SWIM is the nearest thing to a learned "which variables matter" signal, and it derives it from behaviour (inverse dynamics), not value. Its small gain over uniform weighting suggests that on OGBench cube the hard part is getting the state into the latent at all, not weighting it.
- For rotation, the inverse-dynamics family has a structural limit: if the demonstrator's actions do not depend on cube yaw, inverse dynamics has no reason to encode it either.

### Gaps
- No opened paper reports the effect of any of these objectives on cube orientation probes.
- Whether PSG-JEPA and the physically grounded JEPA need privileged simulator state or only robot proprioception is not stated on their abstract pages.
- DINO-WM's and JEPA-WMs' full texts were not read.

---

## Q6. Failure modes

### Takeaway
The best-documented risk for our setting is coverage: goal-conditioned value learning and latent predictors both degrade sharply on noise-free expert data. The shortcut risk (time-to-goal read off the gripper alone) is plausible and consistent with several findings but was not found documented directly.

### Cited Findings

**Expert-only data, no negative examples**
- Removing action noise from expert data drops success on cube-single-noisy from 99% to 6%; the authors conclude state coverage matters a great deal and may need to take priority over optimality when collecting offline goal-conditioned data. GCIQL nearly solves cube-single-noisy (99) but gets 68 on cube-single-play — [OGBench, ar5iv](https://ar5iv.labs.arxiv.org/html/2410.20092) [V; PR]. The algorithm in the ablation is not named in the passage read.
- SpecWM's authors note predictors "tend to generalize poorly to random actions when trained on expert-only data" and therefore add 1M frames of generated failure rollouts (recorded actions with noise σ = 0.3 or 0.6 after a random onset); failure data raised planning success for both LeWM and SpecWM in every environment — [SpecWM HTML](https://arxiv.org/html/2610.15429) [V; PP]. Numbers are in a figure not read.
- VF-JEPA's stated limits: value estimates are inaccurate for distant goals (few distant triples, small gradients); highly suboptimal data makes nearby states look far; expert data helps but reduces diversity; training states must cover the state space — [arXiv 2601.00844 HTML](https://arxiv.org/html/2601.00844v1) [V; PP].
- Hindsight relabelling with future states is not optimal under sparse goal-reaching reward and learning a generalisable value function from few samples is hard ([Yang et al., ICLR 2022](https://arxiv.org/html/2202.04478v2) [S; PR]); relabelling suffers hindsight bias in stochastic offline settings ([GoFAR, NeurIPS 2022](https://papers.neurips.cc/paper_files/paper/2022/file/022a39052abf9ca467e268923057dfc0-Paper-Conference.pdf) [S; PR]).

**Shortcut features and non-monotone progress**
- A direct report of a temporal-distance or value representation keying on arm/gripper position and ignoring object state: **not found in 2 searches.**
- Consistent indirect evidence: resting objects are traded for arm-driven factors under predictive + variance pressure ([Content-Geometry](https://arxiv.org/html/2611.35007) [V]); LeWM encodes end-effector position (r = 0.991) and block position (0.997) but not block yaw (0.062) ([LeWM Table 4](https://arxiv.org/html/2603.19312) [V]); proprioception-based kernels keep the robot and omit objects ([SpecWM](https://arxiv.org/html/2610.15429) [V]).
- Time-to-goal is not monotone along good manipulation trajectories: a dense temporal-metric cost scores 4.0% on Cube against 63.3% for the last-steps version, attributed to penalising grasp-preparation states ([Time-to-Goal](https://arxiv.org/html/2611.05847) [V]); pre-trained temporal embeddings (VIP, R3M, LIV) lose monotonicity at subtask transitions ([UVD](https://arxiv.org/abs/2310.08581), claim is [S]; the abstract opened only says subgoals are found from phase shifts in embedding space).

**Symmetry, irreversibility, stochasticity**
- HILP's authors: the Hilbert metric is symmetric but temporal distances can be asymmetric; exact isometry may not exist; value learning may be optimistically biased in stochastic or partially observable environments; may struggle in highly asymmetric or disconnected MDPs — [HILP HTML](https://arxiv.org/html/2402.15567v2) [V; PR]. Same concern raised for Euclidean goal costs by [Temporal Straightening](https://arxiv.org/html/2603.12231v2) [V] and argued formally by [Kobanda & Radji](https://arxiv.org/abs/2602.12245) [V]. TD-JEPA's guarantees assume symmetry ([HTML](https://arxiv.org/html/2510.00739v1) [V]). VF-JEPA notes IQL is biased in random environments ([HTML](https://arxiv.org/html/2601.00844v1) [V]).

**Interference with the JEPA objective**
- Summing an IQL value loss with the JEPA prediction loss, or with VCReg, lowered success in most settings ([VF-JEPA](https://arxiv.org/html/2601.00844v1) [V]). Stop-gradient on the prediction target lowers planning success in SpecWM ([HTML](https://arxiv.org/html/2610.15429) [V]). A triplet loss applied to the whole latent, not a dedicated subspace, removed SD-JEPA's gains ([S]).

**Loss of generality / over-specific latents**
- Value equivalence is defined relative to a chosen set of policies and functions ([Grimm et al.](https://arxiv.org/abs/2011.03506) [V]); RePo's encoder is "not invariant under significant distribution shift" ([arXiv 2309.00082](https://arxiv.org/abs/2309.00082) [V]); HILP's distances held on training mazes and failed on unseen ones ([PLDM study](https://arxiv.org/html/2502.14819v4) [V]); bisimulation embeddings are unstable under sparse reward ([Kemertas](https://arxiv.org/abs/2110.14096) [V]).

**Measurement traps**
- Probe accuracy and planning success are not tightly linked ([SpecWM](https://arxiv.org/html/2610.15429) [V]); one-step prediction error does not predict planning success, and a matched continued-training control erased the gain credited to an auxiliary loss ([arXiv 2610.19375](https://arxiv.org/abs/2610.19375) [V]).
- OGBench cube success ignores orientation ([ar5iv](https://ar5iv.labs.arxiv.org/html/2410.20092) [V]).
- Effect sizes in this literature are often small or unreplicated: SWIM's gain over its ablation is about one point; VF-JEPA reports single numbers without seeds.

### Inferences
- For expert-only demonstrations, the documented fix is to add off-expert coverage (noised replays of recorded actions, as SpecWM does). Without it, a goal-conditioned value signal sees only states on the expert manifold and has nothing to say about the states a planner wanders into.
- If rotation is to matter to a value-like signal, the hindsight goals must sometimes differ from the current state mainly in rotation. Otherwise the signal is satisfiable without it.
- Any new auxiliary loss should be compared against a matched-compute "just train longer" control and judged on planning plus a rotation-sensitive test, since probes and one-step error can both mislead. This also fits the project rule that probes improving while dream drift worsens is not a win.
- A dense "closer in time is better" cost is risky for pick-and-place, where a good trajectory first moves away from the goal configuration. Terminal or last-few-steps costs are the reported safe form.

### Gaps
- No quantitative study of goal-conditioned value learning on strictly expert-only (no noise, no play) pixel manipulation data was opened; the OGBench noise ablation is the closest.
- Shortcut-feature evidence is indirect (see above).
- Whether adding failure rollouts changes what the encoder represents (as opposed to helping the predictor) is unclear; SpecWM says failure data "does not explain the difference" between models but the probe numbers were not readable.
