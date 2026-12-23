"""Step 5C pilot. Run from elec-copilot. No training, no UCI files."""
from pathlib import Path
from collections import Counter
from datetime import datetime
import hashlib, json, random, re, zipfile
import numpy as np
import pandas as pd

ZIP=Path("data/external/london/raw/Partitioned LCL Data.zip")
START=pd.Timestamp("2012-07-01")
END=pd.Timestamp("2014-01-01")
N=(END-START).days*48
SEED=17
COUNT=10

def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda:f.read(2**20),b""):
            h.update(part)
    return h.hexdigest()

def column(s):
    s=re.sub("[^a-z0-9]","",s.lower())
    if s.startswith("kwh") or s.startswith("energy"): return "energy"
    if s.startswith("stdortou") or s=="tariff": return "tariff"
    return s

def batches(z,files,selected=None):
    for i,member in enumerate(files,1):
        if i==1 or i%10==0 or i==len(files):
            print("Scanning" if selected is None else "Collecting",i,"of",len(files),flush=True)
        with z.open(member) as f:
            for d in pd.read_csv(f,dtype=str,keep_default_na=False,encoding="utf-8-sig",chunksize=100000):
                d.columns=[column(k) for k in d.columns]
                if not {"lclid","tariff","datetime","energy"} <= set(d.columns):
                    raise ValueError(f"Unexpected header in {member.filename}: {list(d.columns)}")
                d["lclid"]=d.lclid.str.strip()
                if selected is not None:
                    d=d[d.lclid.isin(selected)]
                    if d.empty: continue
                yield d

def parse(d):
    ts=pd.to_datetime(d.datetime.str.strip(),format="ISO8601",errors="coerce")
    if ts.isna().any():
        ts=ts.fillna(pd.to_datetime(d.datetime[ts.isna()],format="mixed",dayfirst=True,errors="coerce"))
    good=(ts>=START)&(ts<END)&(ts==ts.dt.floor("30min"))&d.lclid.ne("")
    val=pd.to_numeric(d.energy[good],errors="coerce").to_numpy(dtype=float)
    slots=((ts[good]-START)//pd.Timedelta(minutes=30)).to_numpy(dtype=int)
    return pd.DataFrame(dict(id=d.lclid[good].to_numpy(),slot=slots,value=val,
                             tariff=d.tariff[good].str.strip().str.lower().to_numpy())),int(ts.isna().sum()),int(((ts>=START)&(ts<END)&~good).sum())

def main():
    out=Path("reports/london_audit")/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    print("Output",out,flush=True)
    checksum=digest(ZIP)
    print("SHA-256",checksum,flush=True)
    totals=Counter()
    tariffs=Counter()
    state={}
    mixed=set()
    with zipfile.ZipFile(ZIP) as z:
        files=sorted([m for m in z.infolist() if m.filename.lower().endswith(".csv")
                      and "__MACOSX" not in m.filename and not Path(m.filename).name.startswith("._")],
                     key=lambda m:m.filename)
        print("CSV members",len(files),flush=True)
        if len(files)!=168 or len({m.filename for m in files})!=168:
            raise ValueError("Expected 168 distinct CSV members. Check partitioned download.")
        for raw in batches(z,files):
            d,bad,off=parse(raw)
            totals.update(rows=len(raw),unparsed_dates=bad,off_grid_or_blank_id=off,
                          window_rows=len(d),invalid_energy=int((~np.isfinite(d.value)).sum()),
                          negative=int((d.value<0).sum()),zeros=int((d.value==0).sum()))
            tariffs.update(d.tariff.value_counts().to_dict())
            for name,g in d.groupby("id",sort=False):
                if not g.tariff.eq("std").all():
                    mixed.add(name)
                    continue
                if name not in state: state[name]=np.zeros(N,dtype=np.uint8)
                a=state[name]
                # 0 absent, 1 valid, 2 invalid, 3 duplicate. Never average repeated timestamps.
                idx,first,num=np.unique(g.slot.to_numpy(),return_index=True,return_counts=True)
                v=g.value.to_numpy()[first]
                duplicate=(num>1)|(a[idx]!=0)
                a[idx]=np.where(duplicate,3,np.where(np.isfinite(v)&(v>=0),1,2))
        records=[]
        for name,a in sorted(state.items()):
            if name in mixed: continue
            complete=(a.reshape(-1,2)==1).all(1)
            records.append(dict(lclid=name,coverage=float(complete.mean()),missing_slots=int((a==0).sum()),
                                duplicate_slots=int((a==3).sum()),invalid_slots=int((a==2).sum()),
                                eligible=bool(complete.mean()>=.98)))
        pd.DataFrame(records).to_csv(out/"coverage.csv",index=False)
        pool=[r["lclid"] for r in records if r["eligible"]]
        info=dict(sha256=checksum,csv_files=len(files),counts=dict(totals),tariff_rows=dict(tariffs),
                  start=str(START),end_exclusive=str(END),eligible=len(pool),seed=SEED,
                  rule="Std throughout observed window, at least 98% complete hours. Retain zero, exclude negative, duplicate or missing slots.",
                  timestamp_policy="As recorded, timezone naive. No interval start/end shift applied.")
        def save():
            (out/"audit.json").write_text(json.dumps(info,indent=2,default=int)+"\n")
        save()
        print("Eligible",len(pool),"tariffs",tariffs,flush=True)
        if totals["unparsed_dates"] or totals["off_grid_or_blank_id"] or len(pool)<COUNT:
            raise ValueError("Review audit.json before selection. Invalid dates/slots or too few eligible households.")
        chosen=sorted(random.Random(SEED).sample(pool,COUNT))
        data={name:np.full(N,np.nan) for name in chosen}
        for raw in batches(z,files,chosen):
            d,_,_=parse(raw)
            for name,g in d.groupby("id"):
                idx=g.slot.to_numpy()
                ok=state[name][idx]==1
                data[name][idx[ok]]=g.value.to_numpy()[ok]
    # Preserve raw timestamp labels until the interval convention is confirmed.
    path=out/"selected_half_hourly.csv.gz"
    pd.DataFrame(data,index=pd.date_range(START,periods=N,freq="30min")).to_csv(path,index_label="timestamp")
    info.update(selected=chosen,selected_rows_per_household=N)
    save()
    print("PASS: 168 CSV members read, CRC checked. Selected",len(chosen),"households.")
    print("Review",out/"audit.json")

if __name__=="__main__":
    main()
