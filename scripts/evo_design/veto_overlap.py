"""Evo design check 4: does the dream veto leave anything to reset? On a really trained LeWM, how many of the
slots the IDM judge calls unfit are ALSO unused by the dream? Needs the pairs file written by real_judge.py.
Run: PYTHONPATH=src python scripts/evo_design/veto_overlap.py /tmp/pairs.pt"""
import os, sys
import h5py, hdf5plugin, numpy as np, torch  # noqa: E401, F401
from torch.nn.attention import SDPBackend, sdpa_kernel

from jepa_research.data import prepare_pixels
from jepa_research.load_pretrained import load_lewm
from jepa_research.regularizers.aux import IDMHead
from jepa_research.regularizers.evo import EvoTerm
from jepa_research.regularizers.sur import SURTerm

D = 192
# 1. the judge, trained on frozen notes; held-out episodes decide which slots are unfit
Z0, Z1, A, E = torch.load(sys.argv[1])
T = E < 900
tr, va = [x[T] for x in (Z0, Z1, A)], [x[~T][::4][:1000] for x in (Z0, Z1, A)]
torch.manual_seed(0)
head = IDMHead(D, A.size(-1))
opt = torch.optim.AdamW(head.parameters(), lr=1e-4, weight_decay=1e-3)
for _ in range(4000):
    i = torch.randint(len(tr[0]), (384,))
    loss = (head(tr[0][i], tr[1][i]) - tr[2][i]).pow(2).mean()
    opt.zero_grad(); loss.backward(); opt.step()  # noqa: E702
F, err = EvoTerm(D, 100).slot_fitness(head, *va, torch.arange(D))
unfit = F < 0.5 * err / D**0.5

# 2. the dream's use of every slot, on four separate batches of 32 real clips
f = h5py.File(os.path.expanduser("~/.stable-wm/tworoom.h5"))
off, ln, act = f["ep_offset"][:], f["ep_len"][:], f["action"][:200000]
mean, std = np.nanmean(act, 0), np.nanstd(act, 0)
rng = np.random.default_rng(1)
starts = [off[e] + rng.integers(0, ln[e] - 20) for e in rng.permutation(np.where(ln > 25)[0])[:128]]
px = torch.from_numpy(np.stack([[f["pixels"][s + 5 * k] for k in range(4)] for s in starts])).permute(0, 1, 4, 2, 3)
a = torch.nan_to_num(torch.from_numpy(np.stack([((f["action"][s : s + 20] - mean) / std).reshape(4, -1) for s in starts])).float())
model, sur, R = load_lewm(device="cpu"), SURTerm(D, [1]), []
with torch.no_grad(), sdpa_kernel(SDPBackend.MATH):
    for b in range(0, 128, 32):
        cls = model.encoder(prepare_pixels(px[b : b + 32], 224).flatten(0, 1), interpolate_pos_encoding=True).last_hidden_state[:, 0]
        z, ae, r = model.projector(cls).view(32, 4, D), model.action_encoder(a[b : b + 32]), []
        for s in torch.arange(D).split(16):
            x, base, scale, _ = sur.slot_effects(model, z[:, :3], ae, s)
            r.append(x[:, 0])
        r = torch.cat(r)
        share = ((base[0] - z[:, 3]).norm(dim=-1).mean() / scale[0]).clamp(max=1) / D**0.5
        R.append(r)
        print(f"batch {b // 32}: equal share {share:.4f}", *(
            f"| veto_frac {c}: unfit and unused {(unfit & (r < c * share)).sum()} of {unfit.sum()} unfit" for c in (0.5, 1.0)))
print("correlation of r between batches:", torch.corrcoef(torch.stack(R))[0, 1:].tolist())
