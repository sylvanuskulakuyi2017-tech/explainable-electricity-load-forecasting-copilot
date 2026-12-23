"""Run python scripts/verify_london.py from the project root. Requires pandas and NumPy."""
import json, hashlib
from pathlib import Path
import pandas as pd
import numpy as np

source=Path("reports/london_training/b3960addb1158da7")
def check(ok,msg):
    if not ok: raise ValueError(msg)
cfg=json.loads((source/"protocol.json").read_text())
ids=cfg["households"]
check(len(set(ids))==len(ids)==10 and cfg["lstm"]["seeds"]==[17,29,43],"Protocol")
check(sorted(ids)=="MAC001035 MAC001695 MAC001775 MAC002129 MAC002406 MAC003053 MAC003948 MAC004983 MAC004987 MAC005348".split(),"Unexpected household IDs")
files=["protocol.json","household_metrics.csv","validation_summary.csv"]+[h+"/"+f for h in ids for f in ("validation.csv","training.json","metrics.csv")]
hashes={n:hashlib.sha256((source/n).read_bytes()).hexdigest() for n in files}
def read(n):
    return pd.read_csv(source/n,float_precision="round_trip")
dates=pd.date_range("2013-07-20",periods=82)
models=["hist","cat_ensemble","lstm_B_ensemble","ridge","seasonal_naive_168h"]
families=["cat","lstm_B"]
seeds={k:[k+"_"+str(s) for s in (17,29,43)] for k in families}
names=models+seeds["cat"]+seeds["lstm_B"]
rows=[]; days=[]; per=[]; meta=[]
for house in ids:
    f=read(house+"/validation.csv")
    per.append(read(house+"/metrics.csv"))
    tr=json.loads((source/house/"training.json").read_text())
    t=pd.to_datetime(f.issue_time)
    target=pd.to_datetime(f.target_time)
    check(t.isin(dates).all() and target.is_unique and target.is_monotonic_increasing,house)
    check((target==t+pd.to_timedelta(f.horizon-1,unit="h")).all() and
          np.array_equal(f.horizon,np.tile(np.arange(1,25),len(f)//24)),house)
    check(len(f)==tr["validation_midnight"]*24 and pd.Timestamp(tr["scaler"]["fit_end"])<dates[0],house)
    meta.append([house,tr["train_midnight"],len(f)//24])
    y=f.y_true.to_numpy()
    check(np.isfinite(f[names+["y_true"]]).all().all() and (y>=0).all(),house)
    for k in families:
        np.testing.assert_allclose(f[k+"_ensemble"],f[seeds[k]].mean(axis=1),rtol=0,atol=1e-10)
    err=f[names].sub(y,axis=0).abs()
    mask=y>=.05
    for k in names:
        e=err[k].to_numpy()
        rows.append(dict(household=house,model=k,mae_kw=e.mean(),rmse_kw=np.sqrt(e@e/len(y)),
          mape_pct=100*np.mean(e[mask]/y[mask]),mape_n=mask.sum(),wape_pct=100*e.sum()/y.sum(),
          n=len(y),negative_predictions=(f[k]<0).sum()))
    for k in families: err[k+"_mean_seed"]=err[seeds[k]].mean(axis=1)
    days.append(err.groupby(t).mean().reindex(dates))
check(sum(i[1] for i in meta)==3603 and sum(i[2] for i in meta)==778,"Count mismatch")
def indexed(d):return d.set_index(["household","model"]).sort_index()
a=indexed(pd.DataFrame(rows))
for other in [read("household_metrics.csv"),pd.concat(per)]:
    b=indexed(other)
    check(b.index.equals(a.index),"Metric identifiers")
    np.testing.assert_allclose(a,b[a.columns],rtol=0,atol=1e-9)
macro=a.groupby(level=1)[["mae_kw","rmse_kw","mape_pct","wape_pct"]].mean()
np.testing.assert_allclose(macro,read("validation_summary.csv").set_index("model").loc[macro.index,macro.columns],rtol=0,atol=1e-9)
table=a.mae_kw.unstack()[models].copy()
table["winner"]=table.idxmin(axis=1)
for k in families:table[k+"_seed_sd"]=a.mae_kw.unstack()[seeds[k]].std(axis=1)
print(table.to_string())
print(a.groupby(level=1)[["mape_n","negative_predictions"]].sum())
print(table.iloc[:,-2:].mean())
print(macro)
pairs=[("cat_ensemble","lstm_B_ensemble"),("hist","lstm_B_ensemble"),("cat_ensemble","hist"),("cat_mean_seed","lstm_B_mean_seed")]
delta=np.array([[(d[u]-d[v]).to_numpy() for u,v in pairs] for d in days])
byhome=np.nanmean(delta,axis=2)
result=[]
for length in (7,3,14):
    rng=np.random.default_rng(20261223)
    draws=[]
    for _ in range(100):
        # Resample ten households and the same circular calendar blocks for every household.
        hh=rng.integers(10,size=(100,10))
        starts=rng.integers(82,size=(100,(81+length)//length))
        ix=(starts[:,:,None]+np.arange(length)).reshape(100,-1)[:,:82]%82
        samples=delta[hh[:,:,None,None],np.arange(len(pairs))[None,None,:,None],ix[:,None,None,:]]
        draws.append(np.nanmean(samples,axis=3).mean(axis=1))
    lo,hi=np.quantile(np.vstack(draws),[.025,.975],axis=0)
    for j,(u,v) in enumerate(pairs):
        result.append(dict(first=u,second=v,block_days=length,first_wins=int((byhome[:,j]<0).sum()),
          ties=int((byhome[:,j]==0).sum()),difference_kw=byhome[:,j].mean(),low95_kw=lo[j],high95_kw=hi[j]))
ci=pd.DataFrame(result)
print(ci.to_string(index=False))
out=Path("reports/london_verification");out.mkdir(parents=True,exist_ok=True)
for name,data in [("households",table),("metrics",a),("macro",macro),("intervals",ci)]:
    data.to_csv(out/(name+".csv"),index=name!="intervals")
(out/"verification.json").write_text(json.dumps(dict(input_files_sha256=hashes,
    status="passed",checks="dates, horizons, counts, ensemble means, saved metrics and macro averages",
    period=[str(dates[0].date()),str(dates[-1].date())],households=ids,replicates=10000,seed=20261223,
    method="Paired circular calendar block percentile intervals with household resampling, equal household weights. Exploratory, unadjusted. 7 days primary, 3 and 14 sensitivity. MAPE excludes actual below 0.05 kW.",
    numpy=np.__version__,pandas=pd.__version__),indent=2))
print("PASS: verified 33 input files, 10 households and 18,672 validation targets per model. Results in",out)
