"""Run from elec-copilot root with python scripts/verify_step5b.py.
Read-only inputs. Outputs go to a new timestamped folder. No test forecasts.
"""
import sys
sys.dont_write_bytecode = True
import hashlib, json, re
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import try_boosting as h
import try_catboost as c

SEEDS = (17,29,43)
REPS = 10000
DAYS = pd.date_range(h.VAL,h.END,freq="D",inclusive="left")
BASE = Path("predictions/baselines_val_daily.csv")
FROZEN = Path("artifacts/lstm")
def require(ok,msg):
    if not ok:
        raise ValueError(msg)

def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest() if hasattr(hashlib,"file_digest") else hashlib.sha256(f.read()).hexdigest()

def snapshot():
    return {str(p):sha(p) for p in sorted(FROZEN.rglob("*")) if p.is_file()}

def check_features(s,times):
    require(s.index.equals(h.GRID) and s.index.max()==pd.Timestamp("2010-04-23 23:00"),"Unexpected data boundary")
    require(times.equals(pd.date_range(h.VAL,h.END,freq="h",inclusive="left").intersection(times).sort_values())
            and np.array_equal(times.hour,np.tile(np.arange(24),197)),"Incomplete validation days")
    x,y,v=h.build(s,times)
    require(x.shape==(958*24,23) and v.shape==(4728,23),"Unexpected sample counts or width")
    # Reconstruct every row using only the prefix strictly before its midnight.
    raw=s.to_numpy()
    ti=vi=0
    eligible=[]
    for i in range(168,len(raw),24):
        day=s.index[i]
        hist=s.iloc[i-170 if i>=170 else 0:i].ffill(limit=2).to_numpy()[-168:]
        target=raw[i:i+24]
        if not (np.isfinite(hist).all() and np.isfinite(target).all()):
            continue
        if day<h.VAL:
            require(day+pd.Timedelta(hours=24)<=h.VAL,"Training crosses validation")
            np.testing.assert_array_equal(y[ti:ti+24],target)
            rows=x[ti:ti+24]
            ti+=24
        else:
            eligible.append(day)
            rows=v[vi:vi+24]
            vi+=24
        days=hist.reshape(7,24)
        fixed=[day.weekday(),int(day.weekday()>=5),day.month,hist[-1],hist[-3:].mean(),
               hist[-24:].mean(),hist[-24:].max(),hist.mean(),hist.std(),np.median(hist),
               days[:,18:23].mean()]
        expected=np.column_stack([np.arange(24),days.T,days.mean(0),np.median(days,axis=0),
                                  days.std(0),days[-3:].mean(0),np.tile(fixed,(24,1))])
        np.testing.assert_allclose(rows,expected,rtol=0,atol=1e-10)
    require(ti==len(y) and vi==len(v) and pd.DatetimeIndex(eligible).equals(times[::24]),
            "Eligible days differ from the saved validation grid")
    # Change later observations and verify training and all forecasts through the changed day.
    for j in (0,98,196):
        alt=s.copy()
        alt.loc[times[24*j]:]+=100
        xx,yy,vv=h.build(alt,times)
        for a,b in [(xx,x),(yy,y),(vv[:24*j+24],v[:24*j+24])]:
            np.testing.assert_array_equal(a,b)
    print("PASS: 958 training days, 197 validation days, all 23 input columns and 3 future perturbations")
    return x,y,v

def norm(s):
    return re.sub("[^a-z0-9]","",str(s).lower())

def read_table(path):
    d=pd.read_csv(path)
    d.columns=[norm(k) for k in d.columns]
    require("targettime" in d and "ytrue" in d,f"{path}: expected target_time and y_true, found {list(d.columns)}")
    d["targettime"]=pd.to_datetime(d.targettime)
    return d

def aligned(d,times,y,col="ypred"):
    a=d.set_index("targettime").sort_index()
    require(a.index.equals(times) and col in a,"Prediction timestamps or columns differ")
    np.testing.assert_allclose(a.ytrue,y,atol=1e-5,rtol=0)
    p=a[col].to_numpy(dtype=float)
    require(np.isfinite(p).all(),"Nonfinite predictions")
    return p

def extract(d,key,times,y):
    for k in [key,"ypred"+key,key+"pred","pred"+key]:
        if k in d:
            return aligned(d,times,y,k)
    for k in ("model","modelname","modelid","run","runid","name","method","predictor"):
        if k in d:
            part=d[d[k].map(norm)==key]
            if not part.empty:
                return aligned(part,times,y)
    return None

def bootstrap(losses,dates,length=7):
    # Circular moving blocks of calendar days, retaining gaps as missing.
    # Each paired daily difference averages the same 24 targets.
    daily=losses.reshape(len(dates),24,-1).mean(axis=1)
    grid=np.full((len(DAYS),daily.shape[1]),np.nan)
    grid[DAYS.get_indexer(dates)]=daily
    rng=np.random.default_rng(20261223)
    draws=[]
    for _ in range(REPS//100):
        starts=rng.integers(len(DAYS),size=(100,(len(DAYS)+length-1)//length))
        ix=(starts[:,:,None]+np.arange(length))%len(DAYS)
        draws.append(np.nanmean(grid[ix.reshape(100,-1)[:,:len(DAYS)]],axis=1))
    return np.quantile(np.vstack(draws),[.025,.975],axis=0)

def run(out,notes):
    s,times=h.load()
    x,y,v=check_features(s,times)
    truth=s.loc[times].to_numpy()
    pred={}
    hist=read_table(Path("reports/exploratory_boosting/validation.csv"))
    cat=read_table(Path("reports/exploratory_catboost/validation.csv"))
    pred["hist"]=aligned(hist,times,truth)
    old=aligned(cat,times,truth)
    np.testing.assert_allclose(aligned(cat,times,truth,"histpred"),pred["hist"],atol=1e-9,rtol=0)
    for p,expected in [(old,[.45778435806713813,.6672481775012292,47.367690073080865]),
                       (pred["hist"],[.46363691073018415,.6752144655019158,49.181755612576026])]:
        m=c.metrics(truth,p)
        np.testing.assert_allclose([m["mae_kw"],m["rmse_kw"],m["mape_pct"]],expected,atol=1e-7,rtol=0)
        require(m["mape_count"]==4728,"Unexpected MAPE denominator")
    print("PASS: saved CatBoost and histogram metrics reproduced, targets aligned")
    ridge=extract(read_table(BASE),"ridge",times,truth)
    if ridge is not None:
        pred["ridge"]=ridge
    else:
        notes.append("Missing Ridge predictions")
    keys=["lstmbensemble"]+["lstmbs"+str(i) for i in SEEDS]
    files=[p for p in Path("predictions").glob("*.csv*")
           if p.name.lower().startswith("lstm") and "val" in p.name.lower()
           and "test" not in p.name.lower() and "hourly" not in p.name.lower()
           and p.name.endswith((".csv",".csv.gz"))]
    for path in sorted(files):
        d=read_table(path)
        print("Reading",path,list(d.columns))
        for k in keys:
            a=extract(d,k,times,truth)
            if a is not None:
                if k in pred:
                    np.testing.assert_allclose(a,pred[k],atol=1e-6,rtol=0)
                pred[k]=a
    if all(k in pred for k in keys[1:]):
        combined=np.mean([pred[k] for k in keys[1:]],axis=0)
        if keys[0] in pred:
            np.testing.assert_allclose(pred[keys[0]],combined,atol=1e-5,rtol=0)
        else:
            pred[keys[0]]=combined
    else:
        notes.append("Missing LSTM-B seed predictions. Mean-seed comparison unavailable.")
    if keys[0] not in pred:
        notes.append("Missing LSTM-B ensemble. Check predictions/lstm*val*daily*.csv")
    for name,expected in zip(keys+["ridge"],[.4836,.4856,.4986,.4892,.4844]):
        if name in pred:
            require(abs(c.metrics(truth,pred[name])["mae_kw"]-expected)<.00006,name+" differs from reported MAE")
    print("Refitting histogram model on training data only",flush=True)
    hp=h.HistGradientBoostingRegressor(**h.PARAMS).fit(x,y).predict(v)
    drift={"hist":float(np.max(abs(hp-pred["hist"])))}
    if drift["hist"]>1e-6:
        notes.append("Histogram replay differs. Comparisons use saved predictions.")
    cn=[]
    for seed in SEEDS:
        name=f"cat_{seed}"
        cn.append(name)
        print("Training",name,flush=True)
        model=c.catboost.CatBoostRegressor(**{**c.PARAMS,"random_seed":seed,"verbose":False})
        model.fit(c.frame(x),y,cat_features=c.CATS)
        pred[name]=model.predict(c.frame(v))
        require(np.isfinite(pred[name]).all(),"Nonfinite CatBoost output")
    drift["cat_17"]=float(np.max(abs(old-pred["cat_17"])))
    if drift["cat_17"]>1e-6:
        notes.append("CatBoost seed 17 replay differs from saved predictions")
    pred["cat_ensemble"]=np.mean([pred[k] for k in cn],axis=0)
    pd.DataFrame({"target_time":times,"y_true":truth,**pred}).to_csv(out/"validation.csv",index=False)
    metrics={k:c.metrics(truth,p) for k,p in pred.items()}
    losses={k:abs(p-truth) for k,p in pred.items()}
    for prefix,group in [("cat",cn),("lstm_b",keys[1:])]:
        if all(k in pred for k in group):
            name=prefix+"_mean_seed"
            losses[name]=np.mean([losses[k] for k in group],axis=0)
            metrics[name]={col:float(np.mean([metrics[k][col] for k in group])) for col in metrics[group[0]]}
            metrics[name]["seed_mae_sd"]=float(np.std([metrics[k]["mae_kw"] for k in group],ddof=1))
    print(pd.DataFrame(metrics).T.round(6).to_string(na_rep="-"))
    pairs=[("cat_mean_seed","lstm_b_mean_seed"),("cat_ensemble",keys[0]),
           ("cat_ensemble","hist"),("cat_ensemble","ridge"),("cat_17","hist"),
           ("cat_mean_seed","hist"),("cat_mean_seed","ridge")]
    pairs=[(a,b) for a,b in pairs if b in losses]
    diffs=np.column_stack([losses[a]-losses[b] for a,b in pairs])
    lo,hi=bootstrap(diffs,times[::24])
    intervals={}
    print("Paired MAE differences in kW, exploratory 95% intervals")
    for j,(a,b) in enumerate(pairs):
        label=a+" minus "+b
        intervals[label]=[float(diffs[:,j].mean()),float(lo[j]),float(hi[j])]
        print(label,"%+.6f [%+.6f, %+.6f]"%tuple(intervals[label]))
    return dict(metrics=metrics,delta_low_high_kw=intervals,maximum_replay_error_kw=drift,
                bootstrap=dict(block_calendar_days=7,replicates=REPS,seed=20261223),
                catboost=c.catboost.__version__,sklearn=h.sklearn.__version__,
                seeds=SEEDS,params=c.PARAMS,categorical=c.CATS,hist_params=h.PARAMS)

def main():
    out=Path("reports/verification_5b")/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True,exist_ok=False)
    print("Output:",out,flush=True)
    before=snapshot()
    notes=[]
    if not before.get("artifacts/lstm/frozen.json","").startswith("2ffbcbf8d051e1b4"):
        notes.append("Missing or changed Step 5 frozen.json relative to summary")
    if len(before)<2:
        notes.append("No additional LSTM files found to monitor")
    if sha(BASE)!="1b57ea9a58f1670f0733a041a05aa65cffb527537de1e03313c06f2dbd57856b":
        notes.append("Step 4 baseline CSV checksum differs")
    result={}
    try:
        result.update(run(out,notes))
    except Exception as e:
        notes.append(f"{type(e).__name__}: {e}")
        raise
    finally:
        after=snapshot()
        if before!=after:
            notes.append("ALERT: LSTM artifact hashes changed during run")
        result.update(exploratory=True,issues=notes,frozen_before=before,frozen_after=after,
                      status="REVIEW" if notes else "CHECKS PASSED")
        (out/"verification.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
        print("LSTM files unchanged during run:",before==after,"files:",len(before))
        print(result["status"],*notes,sep="\n")
    if notes:
        sys.exit(2)

if __name__=="__main__":
    main()
