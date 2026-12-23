"""Step 5C.3. Place in scripts/. Validation only. Never call the UCI CLI."""
import argparse, hashlib, json, os, sys, platform
from pathlib import Path
os.environ.setdefault("OMP_NUM_THREADS","2")
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
import numpy as np
import pandas as pd
import try_boosting as hist
import try_catboost as cat
from loadcast import dataset as ds

IDS="MAC001035 MAC001695 MAC001775 MAC002129 MAC002406 MAC003053 MAC003948 MAC004983 MAC004987 MAC005348".split()
EXPECTED=[(364,78),(364,78),(362,70),(363,79),(354,78),(356,79),(349,79),(365,79),(363,79),(363,79)]
N=384*24
GRID=pd.date_range("2012-07-01",periods=N+82*24,freq="h")
CFG=dict(target="load_kw",missing=dict(max_input_fill_hours=2),
         window=dict(input_hours=168,horizon_hours=24,issue_stride_hours=1,daily_issue_hour=0))
SPLITS={"train":dict(start=GRID[0],end=GRID[N-1]),"val":dict(start=GRID[N],end=GRID[-1])}
SEEDS=[17,29,43]
ALPHA=1000

def check(condition,message):
    if not condition: raise ValueError(message)

def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def save(p,obj):
    tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False,default=str)+"\n")
    tmp.replace(p)

def source_dir(arg):
    if arg: return Path(arg).resolve()
    folders=sorted(p.parent for p in (ROOT/"reports/london_preparation").glob("*/preparation.json"))
    check(len(folders)==1,"Use --prep reports/london_preparation/YOUR_FOLDER to choose a preparation run")
    return folders[0]

def read_data(src):
    meta=json.loads((src/"preparation.json").read_text())
    check(meta["selected"]==IDS and meta["days"]==dict(train=384,val=82,test=83),"Unexpected preparation")
    # Read just the first 466 days. No London test rows are passed into the pipeline.
    d=pd.read_csv(src/"hourly_kw.csv.gz",nrows=len(GRID),parse_dates=["timestamp"],index_col="timestamp")
    check(d.index.equals(GRID) and list(d)==IDS,"Wrong household order or dates")
    check((d.isna()|((d>=0)&np.isfinite(d))).all().all(),"Invalid hourly power")
    return d

def prepare(series):
    ft=ds.build_feature_table(series.to_frame("load_kw"),CFG,SPLITS)
    sc=ds.fit_scaler(ft,SPLITS)
    check(sc["std"]>0 and pd.Timestamp(sc["fit_end"])<GRID[N],"Scaler check failed")
    samples,_=ds.build_samples(ft,CFG)
    tr=samples[samples.split=="train"]
    daily=tr[tr.daily_issue==1]
    va=samples[(samples.split=="val")&(samples.daily_issue==1)]
    check((len(daily),len(va))==EXPECTED[IDS.index(series.name)],f"Count mismatch for {series.name}")
    check(tr.target_end.max()<GRID[N]<=va.issue_time.min() and va.target_end.max()<=GRID[-1],"Split overlap")
    check((samples.input_end<samples.issue_time).all(),"Future inputs")
    # Independently reproduce the eligible midnight issue timestamps.
    raw=series.to_numpy()
    filled=series.ffill(limit=2).to_numpy()
    eligible=[i for i in range(168,len(series),24) if np.isfinite(filled[i-168:i]).all()
              and np.isfinite(raw[i:i+24]).all()]
    np.testing.assert_array_equal(eligible,samples.loc[samples.daily_issue==1,"row"])
    return ft,sc,tr,daily,va

def trees(ft,issues):
    a=ft.load_input_kw.to_numpy()
    rows=issues.row.to_numpy()
    x=np.vstack([hist.features(a[i-168:i],ft.index[i]) for i in rows])
    y=ft.load_kw.to_numpy()[rows[:,None]+np.arange(24)].ravel()
    check(np.isfinite(x).all() and np.isfinite(y).all(),"Missing model input or target")
    return x,y

def score(y,p):
    check(p.shape==y.shape and np.isfinite(p).all(),"Invalid forecasts")
    e=abs(y-p)
    mask=y>=.05
    return dict(mae_kw=float(e.mean()),rmse_kw=float(np.sqrt((e**2).mean())),
                mape_pct=float(100*(e[mask]/y[mask]).mean()) if mask.any() else None,
                mape_n=int(mask.sum()),wape_pct=float(100*e.sum()/y.sum()) if y.sum()>0 else None,
                n=len(y),negative_predictions=int((p<0).sum()))

def fit(series,out,cfg,device):
    import torch,joblib
    from loadcast import baselines as base,model as lm
    from train_lstm import train_run
    ft,sc,tr,daily,va=prepare(series)
    out.mkdir(parents=True,exist_ok=True)
    a=ds.build_arrays(ft,tr.row.to_numpy(),sc,CFG)
    b=ds.build_arrays(ft,va.row.to_numpy(),sc,CFG)
    x,y=trees(ft,daily)
    v,truth=trees(ft,va)
    np.testing.assert_allclose(b["y_kw"].ravel(),truth,rtol=1e-6)
    cut,f,m=ds.holdout_split(tr.issue_time.to_numpy(),tr.target_end.to_numpy(),
                            cfg["training"]["early_stopping"]["holdout_fraction"])
    check(tr.target_end.to_numpy()[f].max()<cut,"Early stopping overlap")
    details=dict(scaler=sc,train_hourly=len(tr),train_midnight=len(daily),validation_midnight=len(va),
                 holdout_start=str(cut),fit=int(f.sum()),holdout=int(m.sum()),lstm={})
    pred={"seasonal_naive_168h":base.seasonal_naive(ft,va.row.to_numpy(),168).ravel()}
    ridge=base.RidgeDirect().fit(a,tr.issue_time.to_numpy(),tr.target_end.to_numpy(),sc,[ALPHA],.10)
    np.savez(out/"ridge.npz",**ridge.params)
    with np.load(out/"ridge.npz") as data:
        pred["ridge"]= (ridge._apply(dict(data),base.flatten(b))*sc["std"]+sc["mean"]).ravel()
    np.testing.assert_allclose(pred["ridge"],ridge.predict(b).ravel())
    h=hist.HistGradientBoostingRegressor(**hist.PARAMS).fit(x,y)
    joblib.dump(h,out/"hist.joblib")
    pred["hist"]=joblib.load(out/"hist.joblib").predict(v)
    np.testing.assert_allclose(pred["hist"],h.predict(v))
    for seed in SEEDS:
        name=f"cat_{seed}"
        cb=cat.catboost.CatBoostRegressor(**{**cat.PARAMS,"random_seed":seed,"verbose":False})
        cb.fit(cat.frame(x),y,cat_features=cat.CATS)
        cb.save_model(str(out/(name+".cbm")))
        loaded=cat.catboost.CatBoostRegressor()
        loaded.load_model(str(out/(name+".cbm")))
        pred[name]=loaded.predict(cat.frame(v))
        np.testing.assert_allclose(pred[name],cb.predict(cat.frame(v)),rtol=0,atol=1e-7)
    def tensors(mask):
        return lm.to_tensors({k:a[k][mask] for k in ("X_seq","X_fut","X_ctx","y_z")},device)
    tf,th=tensors(f),tensors(m)
    tv=lm.to_tensors(b,device)[:3]
    for seed in SEEDS:
        name=f"lstm_B_{seed}"
        net,info=train_run(name,cfg["configs"]["B"],seed,tf,th,cfg["training"],sc,device,out/"logs")
        check(info["n_params"]==68568,"Unexpected LSTM-B architecture")
        details["lstm"][name]=info
        path=out/(name+".pt")
        lm.save_checkpoint(path,net,dict(seed=seed,config="B",scaler=sc,best_epoch=info["best_epoch"]))
        restored,_=lm.load_checkpoint(path,device)
        pred[name]=(lm.predict_z(restored,*tv)*sc["std"]+sc["mean"]).ravel()
        np.testing.assert_allclose(pred[name],(lm.predict_z(net,*tv)*sc["std"]+sc["mean"]).ravel(),
                                   rtol=0,atol=cfg["reload_tolerance_kw"])
        del net,restored
    for kind in ("cat","lstm_B"):
        pred[kind+"_ensemble"]=np.mean([pred[f"{kind}_{s}"] for s in SEEDS],axis=0)
    times=ft.index[(va.row.to_numpy()[:,None]+np.arange(24)).ravel()]
    frame=pd.DataFrame(dict(issue_time=np.repeat(va.issue_time.to_numpy(),24),target_time=times,
                            horizon=np.tile(np.arange(1,25),len(va)),y_true=truth,**pred))
    check(frame.target_time.is_unique and times.max()<=GRID[-1],"Overlapping or out-of-range forecasts")
    metrics=[dict(household=series.name,model=k,**score(truth,p)) for k,p in pred.items()]
    frame.to_csv(out/"validation.csv",index=False)
    pd.DataFrame(metrics).to_csv(out/"metrics.csv",index=False)
    save(out/"training.json",details)
    save(out/"done.json",{str(p.relative_to(out)):digest(p) for p in out.rglob("*") if p.is_file() and p.name!="done.json"})

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prep")
    ap.add_argument("--check",action="store_true",help="Check the data and model setup without fitting")
    ap.add_argument("--cpu",action="store_true",help="Use CPU for LSTM instead of CUDA")
    args=ap.parse_args()
    src=source_dir(args.prep)
    d=read_data(src)
    import torch,train_lstm
    from loadcast import baselines,model
    cfg=json.loads((ROOT/"config/lstm.json").read_text())
    bc=json.loads((ROOT/"config/baselines.json").read_text())
    check(cfg["seeds"]==SEEDS and ALPHA in bc["ridge"]["alphas"],"Config mismatch")
    device=torch.device("cpu" if args.cpu else "cuda")
    check(args.cpu or torch.cuda.is_available(),"CUDA unavailable. Use --cpu for an explicit CPU run.")
    torch.set_num_threads(2)
    print("Preparation:",src,"Device:",torch.cuda.get_device_name(0) if not args.cpu else "CPU")
    for name in IDS:
        ft,sc,tr,day,val=prepare(d[name])
        print(name,"hourly train",len(tr),"daily train",len(day),"daily validation",len(val))
    hp=cfg["configs"]["B"]
    net=model.LSTMForecaster(**{k:v for k,v in hp.items() if k!="size"}).to(device)
    check(model.n_params(net)==68568,"Configuration B has changed")
    net(torch.zeros(2,168,7,device=device),torch.zeros(2,24,7,device=device),
        torch.zeros(2,2,device=device)).sum().backward()
    del net
    print("PASS: input checks, LSTM forward/backward, 3603 training and 778 validation midnight issues")
    if args.check: return
    spec=dict(data_sha256=hashlib.sha256(d.to_csv().encode()).hexdigest(),device=str(device),
              versions=[platform.python_version(),torch.__version__,cat.catboost.__version__,hist.sklearn.__version__,np.__version__,pd.__version__],
              code={Path(p).name:digest(p) for p in [__file__,ds.__file__,model.__file__,baselines.__file__,train_lstm.__file__,cat.__file__,hist.__file__]},
              lstm=cfg,baseline_config=bc,cat=cat.PARAMS,hist=hist.PARAMS,ridge_alpha=ALPHA,window=CFG,
              evaluation="London validation only. No test scoring.",households=IDS)
    key=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:16]
    out=ROOT/"reports/london_training"/key
    out.mkdir(parents=True,exist_ok=True)
    print("Output:",out,flush=True)
    save(out/"protocol.json",spec)
    reports=[]
    for i,name in enumerate(IDS,1):
        sub=out/name
        done=sub/"done.json"
        if done.exists():
            files=json.loads(done.read_text())
            check(files and all((sub/k).is_file() and digest(sub/k)==v for k,v in files.items()),
                  f"Saved files changed in {sub}. Inspect before resuming.")
            print("Verified completed household",name)
        else:
            print(f"Training {i}/10 {name}",flush=True)
            fit(d[name],sub,cfg,device)
        reports.append(pd.read_csv(sub/"metrics.csv"))
        if device.type=="cuda": torch.cuda.empty_cache()
    metrics=pd.concat(reports,ignore_index=True)
    check(len(metrics)==110 and metrics.groupby("model").n.sum().eq(18672).all(),"Incomplete comparison")
    metrics.to_csv(out/"household_metrics.csv",index=False)
    table=metrics.groupby("model")[["mae_kw","rmse_kw","mape_pct","wape_pct"]].mean().sort_values("mae_kw")
    table.to_csv(out/"validation_summary.csv")
    print("Equal household weights, validation only")
    print(table.round(6).to_string())
    print("PASS: 80 fits, 10 households, 18,672 hourly validation targets per model. Output:",out)

if __name__=="__main__":
    main()
