"""Evo design check 1: can the threshold tell useful from useless slots? Trains an IDM head on
synthetic notes (192 slots, 40 carry the action) at three noise levels. Run: PYTHONPATH=src python scripts/evo_design/threshold_sim.py"""
import torch, math, sys, time
sys.path.insert(0,'src')
from jepa_research.regularizers.aux import IDMHead
torch.set_num_threads(4)
D,A,K=192,25,40
def run(maxr2, steps=12000, B=384):
    g=torch.Generator().manual_seed(0); torch.manual_seed(0)
    M=torch.randn(K,A,generator=g)/math.sqrt(K)     # action -> slot change readout
    M=M*torch.linspace(.1,2,K)[:,None]               # slots differ in how much they matter
    h=IDMHead(D,A); o=torch.optim.AdamW(h.parameters(),lr=5e-5*4,weight_decay=1e-3)
    def data():
        z=torch.randn(B,D,generator=g); z2=.9*z+.436*torch.randn(B,D,generator=g)
        s=((z2-z)[:,:K]/.447)@M; s=s/ (M.pow(2).sum(0).sqrt())
        return z,z2,math.sqrt(maxr2)*s+math.sqrt(1-maxr2)*torch.randn(B,A,generator=g)
    for t in range(steps+1):
        z,z2,a=data(); l=(h(z,z2)-a).pow(2).mean()
        if t in (0,1000,4000,steps):
            x=torch.cat([z,z2],-1)[:64]
            J=torch.func.vmap(torch.func.jacrev(h.net))(x).detach()    # B,A,2D
            n=J.norm(dim=1).mean(0); f=torch.maximum(n[:D],n[D:])/math.sqrt(A)
            e=l.item(); r2=1-e
            eq_err=math.sqrt(e/D); print(f"maxR2={maxr2} t={t} R2={r2:.2f} | useful: min {f[:K].min():.3f} med {f[:K].median():.3f} | useless: med {f[K:].median():.3f} max {f[K:].max():.3f} | err/sqrtD {eq_err:.3f} frac useless<thr {(f[K:]<eq_err).float().mean():.2f} useful<thr {(f[:K]<eq_err).float().mean():.2f} | mean f {f.mean():.3f}",flush=True)
        o.zero_grad(); l.backward(); o.step()
for r in (.95,.6,.3): run(r)
