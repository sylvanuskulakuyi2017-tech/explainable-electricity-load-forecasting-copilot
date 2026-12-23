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
PRIOR=Path("reports/london_audit/20261223_185625_674254")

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
                d.attrs["member"]=member.filename
                yield d

def parse(d,exceptions=None):
    ts=pd.to_datetime(d.datetime.str.strip(),format="ISO8601",errors="coerce")
    if ts.isna().any():
        ts=ts.fillna(pd.to_datetime(d.datetime[ts.isna()],format="mixed",dayfirst=True,errors="coerce"))
    window=(ts>=START)&(ts<END)
    grid=ts.eq(ts.dt.floor("30min"))
    blank=d.lclid.eq("")
    good=window & grid & ~blank
    reject=window & ~good
    if exceptions is not None and reject.any():
        sample=d.loc[reject].copy()
        sample["source"]=d.attrs["member"]
        sample["record"]=sample.index+2
        sample["off_grid"]=~grid[reject]
        sample["blank_id"]=blank[reject]
        exceptions.append(sample)
    val=pd.to_numeric(d.energy[good],errors="coerce").to_numpy(dtype=float)
    slots=((ts[good]-START)//pd.Timedelta(minutes=30)).to_numpy(dtype=int)
    return pd.DataFrame(dict(id=d.lclid[good].to_numpy(),slot=slots,value=val,
                             tariff=d.tariff[good].str.strip().str.lower().to_numpy())),int(ts.isna().sum()),int(((ts>=START)&(ts<END)&~good).sum())

def main():
    out=Path("reports/london_audit")/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    print("Output",out,flush=True)
    previous=json.loads((PRIOR/"audit.json").read_text())
    reference=pd.read_csv(PRIOR/"coverage.csv",dtype={"lclid":str})
    original=sorted(reference.loc[reference.eligible.astype(str).str.lower()=="true","lclid"])
    exceptions=[]
    checksum=digest(ZIP)
    if checksum!=previous["sha256"]:
        raise ValueError("ZIP differs from initial scan")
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
            d,bad,off=parse(raw,exceptions)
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
        rejected=pd.concat(exceptions,ignore_index=True) if exceptions else pd.DataFrame(
            columns=["lclid","datetime","off_grid","blank_id"])
        rejected.to_csv(out/"excluded_rows.csv",index=False)
        off=rejected.off_grid.astype(bool)
        blank=rejected.blank_id.astype(bool)
        summary=dict(off_grid_only=int((off & ~blank).sum()),blank_id_only=int((blank & ~off).sum()),
                     both=int((off & blank).sum()),excluded_total=len(rejected),
                     most_common_excluded_timestamps=rejected.datetime.value_counts().head(5).to_dict(),
                     affected_known_ids=int(rejected.loc[~blank,"lclid"].nunique()))
        info.update(exclusions=summary,eligible_list_matches=(pool==original),
                    original_counts_match=(dict(totals)==previous["counts"]),
                    treatment="Exclude off-grid or unidentified records before aggregation. Never round or shift. Preserve raw ZIP.")
        print("Exclusions",summary,"Eligible list unchanged:",pool==original,flush=True)
        def save():
            (out/"audit.json").write_text(json.dumps(info,indent=2,default=int)+"\n")
        save()
        print("Eligible",len(pool),"tariffs",tariffs,flush=True)
        if (totals["unparsed_dates"] or len(pool)<COUNT or pool!=original
                or not info["original_counts_match"] or len(rejected)!=totals["off_grid_or_blank_id"]
                or dict(tariffs)!=previous["tariff_rows"]):
            raise ValueError("Review audit.json. Counts, exclusion records or eligible IDs failed verification.")
        chosen=sorted(random.Random(SEED).sample(pool,COUNT))
        data={name:np.full(N,np.nan) for name in chosen}
        for raw in batches(z,files,chosen):
            d,_,_=parse(raw)
            for name,g in d.groupby("id"):
                idx=g.slot.to_numpy()
                ok=state[name][idx]==1
                data[name][idx[ok]]=g.value.to_numpy()[ok]
    for name in chosen:
        if not np.array_equal(np.isfinite(data[name]),state[name]==1):
            raise ValueError("Collected slots disagree with audited slots for "+name)
    # Preserve raw timestamp labels until the interval convention is confirmed.
    path=out/"selected_half_hourly.csv.gz"
    pd.DataFrame(data,index=pd.date_range(START,periods=N,freq="30min")).to_csv(path,index_label="timestamp")
    info.update(selected=chosen,selected_rows_per_household=N)
    save()
    print("PASS: 168 CSV members read, CRC checked. Selected",len(chosen),"households.")
    print("Review",out/"audit.json")

if __name__=="__main__":
    main()
