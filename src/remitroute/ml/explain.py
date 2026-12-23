"""Explain the hop models with SHAP values.

LightGBM computes exact TreeSHAP contributions itself (`pred_contrib=True`), so no extra
dependency is needed. Contributions are in the model's output space: log1p(minutes) for
the delivery-time models, log-odds for the failure model. For delivery time a
contribution c means "this feature multiplies (1 + minutes) by about e^c".

    python -m remitroute.ml.explain --data data/sim --report reports

writes reports/shap_report.md (global importance on held-out hops, and how live operator
health matters most when an operator is down). `explain_hops` gives per-hop reasons for
the API.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .features import build_features
from .predictor import HopPredictor
from .train_eta import split

FRIENDLY = {
    "planned_p50_log": "advertised typical time", "planned_p90_log": "advertised slow-case time",
    "op_fail_rate_1h": "operator failures, last hour", "op_fail_rate_24h": "operator failures, last day",
    "op_slow_ratio_1h": "operator slowness, last hour", "op_slow_ratio_24h": "operator slowness, last day",
    "op_n_1h": "operator traffic, last hour", "op_n_24h": "operator traffic, last day",
    "minutes_to_cutoff": "time left before cut-off", "local_hour": "local time of day",
    "local_weekday": "day of week", "is_weekend": "weekend", "pre_holiday": "day before a holiday",
    "amount_usd_log": "amount", "kind": "rail", "operator": "operator", "src_country": "from country",
    "dst_country": "to country", "prior_success": "advertised success rate", "always_open": "24x7 rail",
    "hop": "position in route",
}


def contributions(model, X: pd.DataFrame) -> pd.DataFrame:
    c = model.predict(X, pred_contrib=True)
    return pd.DataFrame(c[:, :-1], columns=model.feature_name(), index=X.index).assign(_base=c[:, -1])


def explain_hops(pred: HopPredictor, X: pd.DataFrame, top: int = 3) -> list[list[dict]]:
    """Top reasons per hop for the P90 delay and the failure probability."""
    X = X[pred.features]
    cq = contributions(pred.q90, X).drop(columns="_base")
    cf = contributions(pred.fail, X).drop(columns="_base")
    out = []
    for i in range(len(X)):
        reasons = []
        for name, c, unit in (("delay", cq.iloc[i], "x_time"), ("failure", cf.iloc[i], "x_odds")):
            for f in c.abs().sort_values(ascending=False).index[:top]:
                reasons.append(dict(target=name, feature=f, label=FRIENDLY.get(f, f),
                                    value=_jsonable(X.iloc[i][f]), effect=round(float(np.exp(c[f])), 3), unit=unit))
        out.append(reasons)
    return out


def _jsonable(v):
    if isinstance(v, (np.floating, float)):
        return None if np.isnan(v) else round(float(v), 4)
    if isinstance(v, (np.integer, np.bool_)):
        return v.item()
    return str(v)


def run(data: Path, report: Path, sample: int = 20_000, seed: int = 0) -> dict:
    hops = pd.read_parquet(data / "hops.parquet")
    X = build_features(hops)
    df = hops.loc[X.index]
    _, _, te = (m.to_numpy() for m in split(df))
    pred = HopPredictor()
    Xt, dt = X[te][pred.features], df[te]
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(Xt), min(sample, len(Xt)), replace=False))
    out = {}
    for name, model in (("q90", pred.q90), ("fail", pred.fail)):
        c = contributions(model, Xt.iloc[idx]).drop(columns="_base")
        imp = c.abs().mean().sort_values(ascending=False)
        out[name] = {k: round(float(v), 4) for k, v in imp.items()}
    # outage slice: all held-out hops during hidden outages (analysis only; models never see the flag)
    m = dt.hidden_outage.to_numpy()
    if m.any():
        for name, model in (("q90", pred.q90), ("fail", pred.fail)):
            c_out = contributions(model, Xt[m]).drop(columns="_base")
            out[f"{name}_outage"] = {k: round(float(v), 4) for k, v in c_out.abs().mean().sort_values(ascending=False).items()}
            health = [k for k in c_out.columns if k.startswith("op_")]
            out[f"{name}_health_share_normal"] = float(
                contributions(model, Xt.iloc[idx]).drop(columns="_base")[health].abs().sum(axis=1).mean()
                / contributions(model, Xt.iloc[idx]).drop(columns="_base").abs().sum(axis=1).mean())
            out[f"{name}_health_share_outage"] = float(c_out[health].abs().sum(axis=1).mean() / c_out.abs().sum(axis=1).mean())
    report.mkdir(parents=True, exist_ok=True)
    (report / "shap.json").write_text(json.dumps(out, indent=1))
    (report / "shap_report.md").write_text(render(out, int(m.sum()), len(idx)))
    return out


def render(s: dict, n_out: int, n: int) -> str:
    lines = ["# What drives the hop models (SHAP)", "",
             f"Mean absolute TreeSHAP contribution on {n:,} held-out hops, plus all {n_out} held-out hops "
             "that ran during a hidden outage. Delay model: log1p(minutes), P90. Failure model: log-odds.", ""]
    for name, title in (("q90", "P90 delivery time"), ("fail", "Hop failure")):
        lines += [f"## {title}", "", "| feature | meaning | normal hops | during outages |", "|---|---|---|---|"]
        normal, outage = s[name], s.get(f"{name}_outage", {})
        for k in list(normal)[:10]:
            lines.append(f"| `{k}` | {FRIENDLY.get(k, k)} | {normal[k]:.3f} | {outage.get(k, float('nan')):.3f} |")
        if f"{name}_health_share_normal" in s:
            lines += ["", f"Share of the explanation from live operator-health features: "
                          f"{s[f'{name}_health_share_normal']:.0%} on normal hops, "
                          f"{s[f'{name}_health_share_outage']:.0%} during outages."]
        lines.append("")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/sim")
    p.add_argument("--report", default="reports")
    a = p.parse_args(argv)
    run(Path(a.data), Path(a.report))
    print((Path(a.report) / "shap_report.md").read_text())


if __name__ == "__main__":
    main()
