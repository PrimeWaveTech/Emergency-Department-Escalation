"""Existing uncertainty-based escalation baseline for a synthetic research case."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path.cwd()
if not (ROOT / "input 2.csv").is_file() and "__file__" in globals():
    ROOT = Path(__file__).resolve().parent
data = pd.read_csv(ROOT / "input 2.csv", parse_dates=["date"])
data = data.sort_values(["date", "encounter_id"]).reset_index(drop=True)
assert data.encounter_id.is_unique
assert data[["light", "heavy"]].ge(0).all().all()
assert data[["light", "heavy"]].le(1).all().all()
assert data.y.isin([0, 1]).all()
assert data.group.isin(["full", "partial"]).all()
assert data.cohort.isin(["development", "validation", "test"]).all()
dev = data[data.cohort.eq("development")].copy()
val = data[data.cohort.eq("validation")].copy()
assert len(dev) == 1200 and len(val) == 1000
assert dev.date.max() + pd.Timedelta(days=1) < val.date.min()


def uncertainty(d):
    """Existing policy: ask the secondary model for the 20% closest to 0.5."""
    ix = (d.light-.5).abs().nsmallest(len(d)//5).index
    return d.index.isin(ix)


def predict(d, route):
    """Retrospective replay: substitute secondary predictions only when routed."""
    return pd.Series(np.where(route, d.heavy, d.light) >= .5, index=d.index)


def counts(d, route):
    p = predict(d, route)
    miss = d.y.eq(1) & ~p
    result = dict(requests=int(sum(route)), missed=int(miss.sum()),
                  false_alerts=int((d.y.eq(0) & p).sum()))
    result.update(miss.groupby(d.group).sum())
    return result


print("Validation: existing reference policies")
print(pd.DataFrame({
    "base": counts(val, np.zeros(len(val), bool)),
    "uncertain": counts(val, uncertainty(val))
}).T)

b=(data.light*4).astype(int).clip(upper=3).rename("band")
l = dev.light.ge(.5).astype(int)
dev["gain"] = (l -dev.heavy.ge(.5))*(1-6*dev.y)
g=dev.gain.groupby(b).mean()
m =dev.gain.groupby([dev.group,b]).agg(["size","mean"])
print(g,m)

m["mean"].unstack(0).plot.bar()
plt.axhline(0)
plt.ylabel("Gain")
plt.show()

a=m["mean"].where(m["size"]>=40)

def run(d,keys):
    p=b.loc[d.index].map(g)
    q=pd.Series(list(zip(d.group,b.loc[d.index])),index =d.index).map(a).fillna(p)
    masks={"base":np.zeros(len(d),bool),"uncertain":uncertainty(d)}
    for k,s in[("pool",p),("group",q)]:
        masks[k]=d.index.isin(s[s>0].nlargest(len(d)//5).index)
    r=pd.DataFrame({k:counts(d,masks[k]) for k in keys}).T
    r["cost"]=5*r.missed+r.false_alerts
    x=r[["full","partial"]]
    r["ok"]=x.le(x.loc["base"]).all(axis=1)&r.requests.le(len(d)//5)
    return r

r= run(val,["base","uncertain","pool","group"])
w=r[r.ok].sort_values(["cost","requests"]).index[0]
r["selected"]= r.index==w
print(r,w)

t= data[data.cohort=="test"]
assert len(t)==1000 and val.date.max()+pd.Timedelta(days=1)<t.date.min()
z=run(t,["base",w])
z["selected"]=z.index==w
print(z)
pd.concat({"validation":r,"test":z},names=["cohort","policy"]).to_csv(ROOT/"final output 2.csv")

#Test improved from 922 to 653
#False alerts increased from 102 to 123