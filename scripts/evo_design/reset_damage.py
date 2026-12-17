"""Evo design check 2: how much does resetting k slots hurt the OTHER slots, per way of disconnecting
the predictor? Published Two-Room LeWM, 256 real clips. Run: PYTHONPATH=src python scripts/evo_design/reset_damage.py"""
import sys,os; sys.path.insert(0,'src')
import torch,h5py,hdf5plugin,numpy as np,copy
from jepa_research.load_pretrained import load_lewm
from jepa_research.data import prepare_pixels
dev='mps' if torch.backends.mps.is_available() else 'cpu'
m=load_lewm(device=dev)
f=h5py.File(os.path.expanduser('~/.stable-wm/tworoom.h5'))
rng=np.random.default_rng(0); off,ln=f['ep_offset'][:],f['ep_len'][:]
am=np.nanmean(f['action'][:100000],0); sd=np.nanstd(f['action'][:100000],0)
P,Ac=[],[]
eps=rng.choice(np.where(ln>25)[0],256,replace=False)
for e in eps:
    s=off[e]+rng.integers(0,ln[e]-20)
    P.append(np.stack([f['pixels'][s+5*k] for k in range(4)])); Ac.append(((f['action'][s:s+20]-am)/sd).reshape(4,-1))
px=prepare_pixels(torch.from_numpy(np.stack(P)).permute(0,1,4,2,3),224); ac=torch.nan_to_num(torch.from_numpy(np.stack(Ac)).float())
with torch.no_grad():
    cls=torch.cat([m.encoder(px[i:i+32].flatten(0,1).to(dev),interpolate_pos_encoding=True).last_hidden_state[:,0] for i in range(0,256,32)])
    lin=m.projector.net[-1]; h=m.projector.net[:-1](cls); z=lin(h).view(256,4,-1); ae=m.action_encoder(ac.to(dev))
    def err(mod,zz,keep): 
        p=mod.predict(zz[:,:3],ae[:,:3]); return ((p-zz[:,1:])[...,keep].pow(2).mean()/ zz[:,1:].var(dim=(0,1))[keep].mean()).item()
    D=192; allk=torch.arange(D); print('z std',z.std((0,1)).median().item(),'mean |mu|',z.mean((0,1)).abs().mean().item(),'base rel err',err(m,z,allk))
    g=torch.Generator().manual_seed(0)
    tr=lambda x:x.predictor.transformer
    def cols(mod,which):
        L=list(tr(mod).layers); L=L[:1] if which=='block0' else L
        out=[w for b in L for w in (b.attn.to_qkv.weight,b.mlp.net[1].weight)]
        if which=='all': out.append(mod.pred_proj.net[0].weight)
        return out
    for k in (1,4,16):
        R={}
        for t in range(12 if k==1 else 4):
            ix=torch.randperm(D,generator=g)[:k]; keep=torch.tensor([j for j in range(D) if j not in set(ix.tolist())])
            w=(torch.rand(k,2048,generator=g)*2-1).to(dev); raw=h@w.T; raw=(raw-raw.mean(0))/raw.std(0)
            zn=z.clone(); zn[...,ix]=raw.view(256,4,k); zm=z.clone(); zm[...,ix]=0
            b=err(m,z,keep); R.setdefault('base',[]).append(b)
            R.setdefault('new slot, readers kept',[]).append(err(m,zn,keep))
            R.setdefault('slot removed (=0), readers kept',[]).append(err(m,zm,keep))
            for which in ('block0','blocks','all'):
                q=copy.deepcopy(m)
                for W in cols(q,which): W[:,ix]=0
                R.setdefault('new slot, zero '+which,[]).append(err(q,zn,keep))
        print('k',k,{a:round(float(np.mean(v)),4) for a,v in R.items()},'max',{a:round(max(v),4) for a,v in R.items()},flush=True)
