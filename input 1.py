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
