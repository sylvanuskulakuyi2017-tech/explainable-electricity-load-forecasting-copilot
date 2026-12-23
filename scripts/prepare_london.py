"""Step 5C.2. Run from the repository root. No fitting, no UCI data."""
from pathlib import Path
from datetime import datetime
import json, random, hashlib
import numpy as np
import pandas as pd

SOURCE=Path("reports/london_audit/20261223_190425_268087")
IDS="MAC001035 MAC001695 MAC001775 MAC002129 MAC002406 MAC003053 MAC003948 MAC004983 MAC004987 MAC005348".split()
GRID=pd.date_range("2012-07-01",periods=26352,freq="30min")
def check(ok,reason):
    if not ok: raise ValueError(reason)

def main():
    a=json.loads((SOURCE/"audit.json").read_text())
    check(a["eligible_list_matches"] and a["original_counts_match"] and a["selected"]==IDS and a["seed"]==17,"Unexpected audit")
    coverage=pd.read_csv(SOURCE/"coverage.csv").set_index("lclid")
    pool=sorted(coverage.index[coverage.coverage>=.98])
    check(len(pool)==3289 and sorted(random.Random(17).sample(pool,10))==IDS,"Selection mismatch")
    source=SOURCE/"selected_half_hourly.csv.gz"
    data=pd.read_csv(source,index_col="timestamp",parse_dates=["timestamp"]).astype(float)
    check(data.index.equals(GRID) and list(data.columns)==IDS,"Wrong columns or timestamp grid")
    check((data.isna()|(np.isfinite(data)&(data>=0))).all().all(),"Invalid kWh")
    # Pair as recorded. Interval start/end convention remains unconfirmed.
    x=data.to_numpy().reshape(-1,2,10)
    hourly=pd.DataFrame(x.sum(axis=1),index=GRID[::2],columns=IDS)
    cross=data.resample("h").sum(min_count=2)
    np.testing.assert_allclose(hourly,cross,rtol=0,atol=1e-10,equal_nan=True)
    np.testing.assert_allclose(hourly.notna().mean(),coverage.loc[IDS,"coverage"],rtol=0,atol=1e-10)
    labels=np.repeat(["train","val","test"],[384,82,83])
    days=hourly.index[::24]
    checks=[]
    examples=[]
    for name in IDS:
        load=hourly[name]
        history=load.ffill(limit=2).to_numpy()
        values=load.to_numpy()
        for day,split in zip(days,labels):
            i=load.index.get_loc(day)
            past=i>=168 and np.isfinite(history[i-168:i]).all()
            future=np.isfinite(values[i:i+24]).all()
            checks.append((name,day,split,bool(past),bool(future),bool(past and future)))
        for kind,mask in [("complete",load.notna()),("missing",load.isna())]:
            if mask.any():
                t=load.index[mask][0]
                examples.append((name,kind,t,data.at[t,name],data.at[t+pd.Timedelta(minutes=30),name],load.at[t]))
    issues=pd.DataFrame(checks,columns=["household","issue_time","split","history_ok","targets_ok","eligible"])
    counts=issues.groupby(["household","split"]).eligible.sum().unstack()[["train","val","test"]]
    counts["missing_hours"]=hourly.isna().sum()
    out=Path("reports/london_preparation")/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    hourly.to_csv(out/"hourly_kw.csv.gz",index_label="timestamp")
    issues.to_csv(out/"issues.csv",index=False)
    counts.to_csv(out/"summary.csv")
    pd.DataFrame(examples,columns=["household","case","timestamp","first_kwh","second_kwh","load_kw"]).to_csv(out/"hand_check.csv",index=False)
    meta=dict(source=str(source),sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
              label_policy="Pair :00 and :30 as recorded, label by :00. No timezone shift.",
              aggregation="Sum two kWh readings divided by one hour. Both required. Zeros retained.",
              history="168 hours, causal forward fill up to two hours for input eligibility only",
              targets="24 observed hours. No target filling.",days=dict(train=384,val=82,test=83),
              hours_per_household=len(hourly),selected=IDS)
    (out/"preparation.json").write_text(json.dumps(meta,indent=2)+"\n")
    print("Output",out)
    print("Eligible midnight forecasts and missing hours")
    print(counts.to_string())
    check((counts[["train","val","test"]]>0).all().all(),"Empty split. Review summary.")
    print("PASS: selection, grid, coverage and hourly aggregation verified. No models trained.")
if __name__=="__main__":
    main()
