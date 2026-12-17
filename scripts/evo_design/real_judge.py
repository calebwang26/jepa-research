"""Evo design check 3: how many slots of a really trained LeWM would evo call unfit? Trains an IDM head on
frozen notes of 1000 Two-Room episodes (~5 min on an M1). Run: PYTHONPATH=src python scripts/evo_design/real_judge.py /tmp/pairs.pt"""
import os,sys,torch,h5py,hdf5plugin,numpy as np,time
from jepa_research.load_pretrained import load_lewm
from jepa_research.data import prepare_pixels
from jepa_research.regularizers.aux import IDMHead
from jepa_research.regularizers.evo import EvoTerm
dev='mps'; m=load_lewm(device=dev); f=h5py.File(os.path.expanduser('~/.stable-wm/tworoom.h5'))
rng=np.random.default_rng(1); off,ln=f['ep_offset'][:],f['ep_len'][:]
A=f['action'][:200000]; am,sd=np.nanmean(A,0),np.nanstd(A,0)
Z0,Z1,AC,E=[],[],[],[]; t=time.time()
for n,e in enumerate(rng.permutation(np.where(ln>25)[0])[:1000]):
    o,L=int(off[e]),int(ln[e]); px=torch.from_numpy(f['pixels'][o:o+L]).permute(0,3,1,2).to(dev)
    with torch.no_grad(): z=m.projector(m.encoder(prepare_pixels(px,224),interpolate_pos_encoding=True).last_hidden_state[:,0]).cpu()
    a=torch.nan_to_num(torch.from_numpy((f['action'][o:o+L]-am)/sd).float()); k=L-5
    Z0.append(z[:k]);Z1.append(z[5:]);AC.append(torch.stack([a[i:i+5].flatten() for i in range(k)]));E.append(torch.full((k,),n))
    if n%200==0: print(n,round(time.time()-t),flush=True)
Z0,Z1,AC,E=map(torch.cat,(Z0,Z1,AC,E)); torch.save((Z0,Z1,AC,E),S:=sys.argv[1]); print(Z0.shape)
T=E<900; tr=[x[T] for x in(Z0,Z1,AC)]; va=[x[~T][::4] for x in(Z0,Z1,AC)]
for lr in (1e-4,):
    torch.manual_seed(0); h=IDMHead(192,AC.size(-1)); N=12000; o=torch.optim.AdamW(h.parameters(),lr=lr,weight_decay=1e-3); evo=EvoTerm(192,100)
    for s in range(N+1):
        if s in(500,1000,2000,4000,8000,N):
            F,e=evo.slot_fitness(h,*[x[:1000] for x in va],torch.arange(192)); r=1-((h(*va[:2])-va[2]).pow(2).mean()/va[2].var()).item(); r0=1-((h(*[x[::20] for x in tr[:2]])-tr[2][::20]).pow(2).mean()/tr[2].var()).item(); thr=.5*e/192**.5
            print(lr,s,'R2 train %.2f val %.2f thr %.4f unfit %d/192'%(r0,r,thr,(F<thr).sum()),[round(x,3) for x in F.sort().values[[0,19,48,96,144,172,191]].tolist()],flush=True)
        i=torch.randint(len(tr[0]),(384,)); l=(h(tr[0][i],tr[1][i])-tr[2][i]).pow(2).mean(); o.zero_grad(); l.backward(); o.step()
