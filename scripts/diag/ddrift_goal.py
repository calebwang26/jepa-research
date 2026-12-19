"""How much of the goal cost is the square? Squared note distances on the 200 planning rows, painted as PlanningPainter paints them."""
import sys, json, numpy as np, torch, pandas as pd
sys.path.insert(0, "/scratch/repo/src"); import h5py, hdf5plugin  # noqa
from pathlib import Path
from omegaconf import OmegaConf
import jepa_research.evaluation as ev
from jepa_research.distractor import Distractor
from jepa_research.cube_planning import GOAL_KEY
H5 = "/scratch/cube_single_expert.h5"; dev = torch.device("cuda"); out = {}
dcfg = OmegaConf.load("/scratch/outputs/cube-sigreg-idm-ddrift-s0/config.yaml"); D = Distractor.from_cfg(dcfg)
for run in sys.argv[2:]:
    R = Path("/scratch/outputs") / run; cfg = OmegaConf.load(R / "config.yaml"); model, _ = ev.load_model(str(ev.pick_checkpoint(R)), dev); model.eval()
    p = pd.read_csv(f"/scratch/repo/results/phase3/eval/{run}/planning_episodes.csv").iloc[:200]
    with h5py.File(H5, "r") as f:
        r0 = f["ep_offset"][:][p.episode.values] + p.start_step.values; c0, c1 = f["privileged_block_0_pos"][:][r0], f["privileged_block_0_pos"][:][r0 + 25]
        assert np.allclose(100 * np.linalg.norm(c1 - c0, axis=1), p.move_cm, atol=.2), "rows do not match the csv"
        S, G = (np.stack([f["pixels"][r + o] for r in r0]) for o in (0, 25))
    paint = lambda F, ks: np.concatenate([D.apply(F[i:i + 1], int(k), [int(s)])[0] for i, (k, s) in enumerate(ks)])
    ob = lambda F, o: paint(F, [(e, s + o) for e, s in zip(p.episode, p.start_step)]); gk = [(GOAL_KEY + e, s + 25) for e, s in zip(p.episode, p.start_step)]
    def enc(x):
        with torch.no_grad(): return model.encode({"pixels": ev.prepare_pixels(torch.from_numpy(x).to(dev).permute(0, 3, 1, 2), int(cfg.img_size))[:, None]})["emb"][:, 0].float().cpu().numpy().astype(float)
    s, g, gq, so, g25, g50 = enc(S), enc(G), enc(paint(G, gk)), enc(ob(S, 0)), enc(ob(G, 25)), enc(ob(G, 50)); sq = lambda a, b: ((a - b) ** 2).sum(1); m = (p.move_cm > 4).values
    V = {"start to goal, clean": sq(s, g), "start to goal, both with their squares": sq(so, gq), "goal clean vs same goal with its square": sq(g, gq), "perfect arrival at step 25 (same scene, the two different squares)": sq(g25, gq), "perfect arrival at step 50": sq(g50, gq), "same scene, own square 25 steps apart": sq(g25, g50)}
    out[run] = {k: {"all": [float(x) for x in np.percentile(v, [50, 10, 90])], "must_move": [float(x) for x in np.percentile(v[m], [50, 10, 90])]} for k, v in V.items()}
    out[run]["perfect arrival costs more than not moving, share of must-move rows"] = float((V["perfect arrival at step 25 (same scene, the two different squares)"][m] > V["start to goal, both with their squares"][m]).mean())
    print(f"[dd] {run}"); [print(f"[dd]   {k:68s} must-move median {v['must_move'][0]:7.1f} (10-90%: {v['must_move'][1]:.1f}-{v['must_move'][2]:.1f})  all {v['all'][0]:.1f}" if isinstance(v, dict) else f"[dd]   {k}: {v:.2f}") for k, v in out[run].items()]
json.dump(out, open(sys.argv[1], "w"), indent=1)
