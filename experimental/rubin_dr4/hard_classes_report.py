"""Score the runs of modal_hard_classes.py by hard_classes_protocol.md. usage: hard_classes_report.py OUT_DIR STARS_DIR stars|types RESULT.json"""
import sys,pickle,json,warnings; warnings.filterwarnings("ignore")
import numpy as np,pandas as pd
from pathlib import Path
O,S,part,dest=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],sys.argv[4]
RANK=["AGN","RRL","EB","Delta-Scuti","Dwarf-Nova","other"]; FAM=["Ia","II","Ibc","SLSN","TDE"]; load=lambda f:pickle.load(open(f,"rb"))
def boot(hit,base,y,classes,cell,draws=2000,seed=0):
    """mean over classes of the change in the share found, in points, resampling groups"""
    c=pd.factorize(pd.Series(cell))[0]; K=c.max()+1; N=np.zeros((K,len(classes))); D=N.copy()
    for j,k in enumerate(classes): m=y==k; np.add.at(N[:,j],c[m],1); np.add.at(D[:,j],c[m],hit[m].astype(float)-base[m])
    p=100*np.nanmean(D.sum(0)/N.sum(0)); r=np.random.default_rng(seed).integers(0,K,(draws,K)); n,d=N[r].sum(1),D[r].sum(1)
    with np.errstate(all="ignore"): b=100*np.nanmean(np.where(n>0,d/n,np.nan),axis=1)
    return [round(float(p),1)]+[round(float(v),1) for v in np.nanpercentile(b,[2.5,97.5])]
out={}
if part=="stars":
    T=pd.read_parquet(S/"table.parquet"); q=T[T.row>=0]; net=pd.DataFrame(np.nan,q.index,RANK)
    for k in range(5):
        r=load(O/f"star_net_{k}.pkl"); net.loc[r["id"]]=r["p"]
    for gaia in (True,False):
        P={}
        for k in range(5):
            r=load(O/f"star_trees_{k}_{int(gaia)}.pkl")
            for c,p in r["p"].items(): P.setdefault(c,pd.DataFrame(np.nan,q.index,RANK)).loc[r["id"]]=p
        if gaia: P={c:p.where(q.matched) for c,p in P.items()}
        P["fine-tuned network"]=net; g=lambda a,b:np.exp((np.log(a+1e-6)+np.log(b+1e-6))/2); P["current + fine-tuned network"]=g(P["current"],net); P["four learners + fine-tuned network"]=g(P["mean of four learners"],net)
        ok=np.all([p.notna().all(axis=1) for p in P.values()],axis=0); t=q[ok]; y=t.y.to_numpy(); H={c:p[ok].to_numpy().argmax(1) for c,p in P.items()}; rows={}
        for half in (0,1):
            m=(t.half==half).to_numpy()
            for c,a in H.items():
                w=rows.setdefault(c,{}); found={RANK[k]:round(100*float((a[m&(y==k)]==k).mean()),1) for k in range(6)}; w["pick" if half==0 else "confirm"]=dict(score=round(float(np.mean([found[k] for k in RANK[1:]])),1),found=found,change=boot((a==y)[m],(H["current"]==y)[m],y[m],range(1,6),t.cell[m]))
        prec={c:{RANK[k]:round(100*float((y[a==k]==k).mean()),1) if (a==k).any() else None for k in range(6)} for c,a in H.items()}
        out["Gaia visible" if gaia else "Gaia hidden"]=dict(n={h:{RANK[k]:int(((t.half==i)&(y==k)).sum()) for k in range(6)} for i,h in ((0,"pick"),(1,"confirm"))},cells=t.groupby("half").cell.nunique().tolist(),methods=rows,precision_all=prec)
        print("\n","GAIA",gaia,"n",out["Gaia visible" if gaia else "Gaia hidden"]["n"]); print(pd.DataFrame({c:{**{h+" score":w[h]["score"] for h in w},**{h+" change":w[h]["change"] for h in w},**{"c "+k:w["confirm"]["found"][k] for k in RANK}} for c,w in rows.items()}).T.to_string())
else:
    from sklearn.linear_model import LogisticRegression; from sklearn.preprocessing import StandardScaler; from sklearn.pipeline import make_pipeline; import lightgbm as lgb
    L=load(O/"types_live.pkl"); seen=np.load(S/"seen.npy"); LV="SNIa SNIa-91bg SNIax SNIbc SNII KN M-dwarf Dwarf-Nova uLens-Single uLens-Binary SLSN-I TDE".split(); F=[[0,1,2],[4],[3],[10],[11]]; fam=lambda p:(lambda g:g/np.maximum(g.sum(1,keepdims=True),1e-9))(np.column_stack([p[:,i].sum(1) for i in F]))
    rows,y,fold,group=L["rows"],L["y"],L["fold"],L["group"].astype(str); P={"live network":dict(zip(rows,fam(L["p"])))}
    known={r:float(np.mean(np.abs(seen[np.clip(np.searchsorted(seen,f),1,len(seen)-1)[:,None]+np.array([-1,0])]-f[:,None]).min(1)<1e-5)) for r,f in zip(rows,L["flux"]) if f is not None and len(f)}
    # the same transient can appear as several rows: join rows that share an encoded flux
    typed=[r for r,g in zip(rows,group) if g=="typed"]; fx={r:f for r,f in zip(rows,L["flux"]) if f is not None}; par={r:r for r in typed}
    def root(r):
        while par[r]!=r: r=par[r]
        return r
    vals={r:set(np.round(fx[r],5).tolist()) for r in typed}
    for i,r in enumerate(typed):
        for q in typed[:i]:
            if len(vals[r]&vals[q])>=max(2,.5*min(len(vals[r]),len(vals[q]))): par[root(r)]=root(q)
    X=np.column_stack([L["emb"],np.nan_to_num(L["bs"]),np.log1p(L["n"]),np.log(fam(L["p"])+1e-3)]); real=np.isin(group,["typed","typed | derived","ztf","ztf short","ztf faint"]); simrow=~real; out["learner sizes"]=dict(real=int(real.sum()),simulated=int(simrow.sum()))
    for nm,use in (("trees, real only",real),("trees, real and simulated",real|simrow),("logistic, real only",real)):
        res={}
        for k in range(5):
            a,t=use&(fold!=k),(fold==k)&np.isin(group,["typed","ztf","ztf short","ztf faint"]); n=np.bincount(y[a],minlength=5); w=(n.max()/np.maximum(n,1))[y[a]]*np.where(simrow[a],.3,1)
            p=lgb.train(dict(objective="multiclass",num_class=5,learning_rate=.05,num_leaves=8,min_data_in_leaf=30,feature_fraction=.3,lambda_l2=5,verbose=-1,num_threads=2,seed=1),lgb.Dataset(X[a],y[a],weight=w),120).predict(X[t]) if "trees" in nm else make_pipeline(StandardScaler(),LogisticRegression(C=.01,max_iter=400)).fit(X[a],y[a],logisticregression__sample_weight=w).predict_proba(X[t]); res.update(zip(rows[t],p))
        P[nm]=res
    for v in ("earlier recipe","corrected simulations","corrected simulations, more ZTF","types only"):
        P[v]={}
        for k in range(5):
            f=O/f"types_{v.replace(',','').replace(' ','_')}_{k}.pkl"
            if f.exists(): r=load(f); P[v].update(zip(r["rows"],fam(r["p"])))
        if not P[v]: del P[v]; continue
        P["live + "+v]={r:(p+P["live network"][r])/2 for r,p in P[v].items()}
    Y=dict(zip(rows,y)); clean=[r for r in typed if known.get(r,0)<.2]; ob={}
    for r in clean: ob.setdefault(root(r),[]).append(r)
    tests={"Rubin, never trained on by the live network":(clean,[root(r) for r in clean]),"ZTF, as faint as Rubin":([r for r,g in zip(rows,group) if g=="ztf faint"],None),"ZTF, at most 8 detections":([r for r,g in zip(rows,group) if g=="ztf short"],None),"ZTF, whole light curve":([r for r,g in zip(rows,group) if g=="ztf"],None)}
    print("typed rows",len(typed),"objects",len({root(r) for r in typed}),"never seen",len(ob))
    for nm,(rr,obj) in tests.items():
        rr=np.array(rr); ob_=np.array(obj if obj is not None else rr); yy=np.array([Y[r] for r in rr]); one=pd.Series(yy).groupby(ob_).first(); n={FAM[k]:int((one==k).sum()) for k in range(5)}; tab={}
        def score(c):
            A=np.array([P[c].get(r,[np.nan]*5) for r in rr]); h=np.where(np.isfinite(A).all(1),A.argmax(1)==yy,np.nan); return pd.Series(h.astype(float)).groupby(ob_).mean()
        base=score("live network"); oy=one.to_numpy(); have=[k for k in range(5) if (oy==k).sum()>=5]
        for c in list(P)+["always Ia"]:
            h=(one==0).astype(float) if c=="always Ia" else score(c); d=(h-base); r=np.random.default_rng(0).integers(0,len(d),(4000,len(d))); tab[c]=dict(right=round(100*h.mean(),1),change=[round(100*d.mean(),1)]+[round(float(v),1) for v in np.percentile(100*d.to_numpy()[r].mean(1),[2.5,97.5])],mean_over_types=round(100*np.mean([h[oy==k].mean() for k in have]),1),change_mean_over_types=boot(h.to_numpy(),base.to_numpy(),oy,have,np.arange(len(oy))),found={FAM[k]:round(100*float(h[oy==k].mean()),1) for k in range(5) if (oy==k).any()},missing=int(h.isna().sum()))
        out[nm]=dict(n=n,methods=tab); print("\n",nm,n); print(pd.DataFrame(tab).T.to_string())
json.dump(out,open(dest,"w"),indent=1)
