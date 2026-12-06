"""Stage 25E forecast evaluation metrics. Uses only resolved, explicitly recorded outcomes."""
from __future__ import annotations
from math import log
from collections import defaultdict


def forecast_performance(records: list[dict], *, min_sample: int = 30) -> dict:
    resolved=[]
    for row in records:
        try:
            p=float(row["probability"]); y=float(row["outcome"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (0 <= p <= 1 and y in (0.0, 1.0)):
            continue
        resolved.append({**row, "probability":p, "outcome":y})
    n=len(resolved)
    if not n:
        return {"sample_size":0,"sample_status":"insufficient_data","brier_score":None,"log_loss":None,
            "accuracy_at_50":None,"calibration_bins":[],"category_breakdown":[],"confidence_breakdown":[],
            "method":"Resolved binary forecasts only; no unresolved or proxy outcomes included."}
    eps=1e-12
    brier=sum((r["probability"]-r["outcome"])**2 for r in resolved)/n
    ll=-sum(r["outcome"]*log(max(eps,r["probability"]))+(1-r["outcome"])*log(max(eps,1-r["probability"])) for r in resolved)/n
    bins=[]
    for i in range(5):
        lo=i*.2; hi=(i+1)*.2
        members=[r for r in resolved if (lo <= r["probability"] < hi) or (i==4 and r["probability"]==1)]
        bins.append({"range":f"{int(lo*100)}–{int(hi*100)}%","count":len(members),
            "mean_forecast":round(sum(x["probability"] for x in members)/len(members),4) if members else None,
            "observed_frequency":round(sum(x["outcome"] for x in members)/len(members),4) if members else None})
    categories=defaultdict(list); confidence=defaultdict(list)
    for r in resolved:
        categories[str(r.get("category") or "unspecified")].append(r)
        confidence[str(r.get("confidence") or "unspecified")].append(r)
    def summary(groups):
        out=[]
        for key,items in sorted(groups.items()):
            out.append({"group":key,"count":len(items),"brier_score":round(sum((x["probability"]-x["outcome"])**2 for x in items)/len(items),6),
                "mean_probability":round(sum(x["probability"] for x in items)/len(items),4),
                "observed_frequency":round(sum(x["outcome"] for x in items)/len(items),4)})
        return out
    return {"sample_size":n,"sample_status":"usable_for_descriptive_review" if n>=min_sample else "insufficient_for_reliable_calibration",
        "minimum_recommended_sample":min_sample,"brier_score":round(brier,6),"log_loss":round(ll,6),
        "accuracy_at_50":round(sum((r["probability"]>=.5)==bool(r["outcome"]) for r in resolved)/n,4),
        "calibration_bins":bins,"category_breakdown":summary(categories),"confidence_breakdown":summary(confidence),
        "limitations":["Descriptive scores are not proof of future predictive skill.","Calibration bins are noisy at small sample sizes.",
            "Only approved forecasts with an explicitly recorded binary resolution are included.",
            "No confidence intervals, dependence adjustment, or time-decay weighting is applied."],
        "method":"Brier score and binary log loss; five equal-width probability bins; 50% threshold accuracy."}
