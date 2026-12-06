"""Stage 16E: leakage-resistant, market-deduplicated out-of-sample validation.

Calibration is diagnostic only. It never mutates forecasts or authorizes execution.
"""
from __future__ import annotations
from math import exp, log, isfinite
from typing import Any

EPS = 1e-6

def _clip(p: float) -> float:
    return max(EPS, min(1.0 - EPS, float(p)))

def _logit(p: float) -> float:
    p = _clip(p)
    return log(p / (1.0 - p))

def _sigmoid(x: float) -> float:
    if x >= 0:
        z = exp(-min(x, 40.0)); return 1.0 / (1.0 + z)
    z = exp(max(x, -40.0)); return z / (1.0 + z)

def _metrics(rows: list[dict[str, Any]], key: str) -> dict:
    if not rows: return {"n": 0, "brier": None, "log_loss": None, "ece": None, "accuracy": None}
    brier = loss = correct = 0.0
    bins = [{"n": 0, "p": 0.0, "y": 0.0} for _ in range(10)]
    for row in rows:
        p = _clip(row[key]); y = int(row["outcome"])
        brier += (p-y)**2
        loss -= y*log(p) + (1-y)*log(1-p)
        correct += int((p >= .5) == bool(y))
        b = min(9, int(p*10)); bins[b]["n"] += 1; bins[b]["p"] += p; bins[b]["y"] += y
    ece = 0.0
    for b in bins:
        if b["n"]:
            ece += b["n"]/len(rows) * abs(b["p"]/b["n"] - b["y"]/b["n"])
    return {"n": len(rows), "brier": brier/len(rows), "log_loss": loss/len(rows),
            "ece": ece, "accuracy": correct/len(rows),
            "reliability_bins": [{"range": f"{i/10:.1f}-{(i+1)/10:.1f}", "n": b["n"],
                                  "mean_probability": b["p"]/b["n"] if b["n"] else None,
                                  "observed_frequency": b["y"]/b["n"] if b["n"] else None}
                                 for i,b in enumerate(bins) if b["n"]]}

def _fit_platt(train: list[dict[str, Any]], x_key: str = "ensemble") -> dict | None:
    # Newton fit of y ~ sigmoid(a*logit(p)+b), train cohort only.
    if len(train) < 100 or len({int(r['outcome']) for r in train}) < 2:
        return None
    if min(sum(int(r['outcome']) == c for r in train) for c in (0,1)) < 20:
        return None
    a, b = 1.0, 0.0
    for _ in range(80):
        g0=g1=h00=h01=h11=0.0
        for row in train:
            x = _logit(row[x_key]); y = int(row['outcome']); q = _sigmoid(a*x+b)
            w = max(1e-8, q*(1-q)); d = q-y
            g0 += d*x; g1 += d
            h00 += w*x*x; h01 += w*x; h11 += w
        # tiny ridge stabilizes nearly separable cohorts
        h00 += 1e-5; h11 += 1e-5
        det = h00*h11-h01*h01
        if abs(det) < 1e-12: return None
        da = (h11*g0-h01*g1)/det; db = (-h01*g0+h00*g1)/det
        a -= da; b -= db
        if not isfinite(a) or not isfinite(b): return None
        if max(abs(da), abs(db)) < 1e-7: break
    return {"slope": a, "intercept": b, "input": "logit(ensemble)", "fit": "train_only_newton_logistic"}

def build_validation_report(records: list[dict[str, Any]], min_total: int = 100) -> dict:
    """Records must already be verified and one-per-market, ordered by forecast time."""
    clean = []
    seen = set()
    for r in sorted(records, key=lambda x: x["created_at"]):
        mid = str(r.get("market_id") or "")
        if not mid or mid in seen: continue
        try:
            y=int(r["outcome"]); p=_clip(r["ensemble"]); prior=_clip(r["prior"])
        except (TypeError, ValueError, KeyError): continue
        if y not in (0,1): continue
        seen.add(mid); clean.append({"market_id":mid,"created_at":r["created_at"],"outcome":y,
                                     "ensemble":p,"prior":prior})
    n=len(clean)
    report={"stage":"16E","cohort_n":n,"unique_markets":len(seen),"split":"chronological 70/30 by market forecast timestamp",
            "metrics":{},"calibration":None,"status":"insufficient_sample",
            "governance":{"verified_settlements_only":True,"one_forecast_per_market":True,
              "post_resolution_forecasts_excluded":True,"calibration_fit_on_train_only":True,
              "calibration_is_diagnostic_only":True,"live_execution_uses_calibrated_output":False}}
    if n < min_total: return report
    split=max(1,min(n-1,int(n*.70)))
    train,test=clean[:split],clean[split:]
    report["train_n"]=len(train); report["test_n"]=len(test)
    test_metrics={"ensemble":_metrics(test,"ensemble"),"market_prior":_metrics(test,"prior")}
    params=_fit_platt(train)
    if params:
        a,b=params["slope"],params["intercept"]
        calibrated=[{**r,"calibrated":_sigmoid(a*_logit(r['ensemble'])+b)} for r in test]
        test_metrics["platt_calibrated_train_fit"]=_metrics(calibrated,"calibrated")
        report["calibration"]={**params,"trained_n":len(train),"test_n":len(test)}
    report["metrics"]=test_metrics
    raw=test_metrics["ensemble"]["brier"]; prior=test_metrics["market_prior"]["brier"]
    report["brier_skill_vs_market_prior"]=(1-raw/prior) if prior and raw is not None else None
    report["status"]="evaluated" if len(test)>=20 else "small_test_cohort"
    report["interpretation"]="Retrospective out-of-sample diagnostics; not evidence of profitability or causal edge. Calibration is not applied to forecasts or orders."
    return report
