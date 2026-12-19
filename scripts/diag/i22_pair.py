"""Paired: first plans, false arrivals and episodes solved on the 394 I22 dev rows, idm-s0 (L4) against idm-ddrift-s0 (A10G). Reads ~/jepa-eval-logs/i22/."""
import numpy as np,os,csv
from scipy.stats import binomtest
R=os.path.expanduser("~/jepa-eval-logs/i22/"); sq=lambda a,b:((a.astype(float)-b)**2).sum(-1)
D={}
for r,y in (("idm-s0",40.4),("idm-ddrift-s0",None)):
    d=np.load(R+r+"/record_g1.npz"); f=d["plan"]==0; o=np.argsort(d["row"][f]); g=lambda k:d[k][f][o]
    facts={int(x["row"]):x for x in csv.DictReader(open(R+r+"/record_g1_episodes.csv"))}
    row=g("row"); c=lambda k:np.array([float(facts[int(i)][k]) for i in row]); m=c("move_cm")>4; t=m&(np.abs(c("goal_yaw_change_deg"))>5); k=c("contact_at_start")>0
    arr=(g("success_step")>0)&(g("success_step")<=25); real=sq(g("z")[:,-1],g("zg")); y=y or np.quantile(real[arr&m],.9)
    fa=~arr&(sq(g("zhat")[:,-1],g("zg"))<=y); D[r]=(row,arr,fa,m,t,k)
a,b=D["idm-s0"],D["idm-ddrift-s0"]; assert (a[0]==b[0]).all()
_,_,_,m,t,k=a
for n,q in (("all",m|True),("no contact, no turn",m&~t&~k),("no contact, turn",t&~k),("contact, turn",t&k),("contact, no turn",m&~t&k)):
    for what,i,s in (("first plan arrives",1,1),("false arrival",2,-1)):
        x,y=a[i][q],b[i][q]; u,v=int((y&~x).sum()),int((x&~y).sum()); print(f"{n:20s} {what:20s} idm {x.sum():3d} dd {y.sum():3d}  dd only {u}, idm only {v}, p {binomtest(u,u+v).pvalue if u+v else 1:.2g}")
print("solved within two plans")
S={}
for r in ("idm-s0","idm-ddrift-s0"):
    d=np.load(R+r+"/record_g1.npz"); rows=np.unique(d["row"]); S[r]=np.array([(d["success_step"][d["row"]==i]>0).any() for i in rows])
    import json; print(r, {k:v for k,v in json.loads(str(d["meta"])).items() if k in ("gpu","card","device","seeding","num_eval","batch","time")})
assert (rows==a[0]).all()
for n,q in (("all",m|True),("must",m),("turn",t),("no contact, no turn",m&~t&~k),("no contact, turn",t&~k),("contact, turn",t&k),("contact, no turn",m&~t&k)):
    x,y=S["idm-s0"][q],S["idm-ddrift-s0"][q]; u,v=int((y&~x).sum()),int((x&~y).sum()); print(f"{n:20s} n {q.sum():3d} idm {100*x.mean():.1f} dd {100*y.mean():.1f}  +{u}/-{v} p {binomtest(u,u+v).pvalue if u+v else 1:.2g}")
