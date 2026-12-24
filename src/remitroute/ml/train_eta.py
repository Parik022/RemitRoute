"""Train hop-level delivery-time (P50 / P90) and success models; calibrate P90 with CQR.

    python -m remitroute.ml.train_eta --data data/sim --out models --report reports

Time-based split on hop start: train on the first 8 months, calibrate on the next 2,
test on the last 2. Nothing from the future leaks into features (see features.py).

Baselines are the static priors the router uses today (configured p50 / p90 per edge and
the configured success probability). Conformal step: one-sided conformalized quantile
regression (Romano et al., 2019) on the P90 model, both global and per edge kind
(Mondrian), so the promise "arrives within X with 90% probability" holds on new data.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from .features import build_features

ALPHA = 0.9
PARAMS = dict(learning_rate=0.05, num_leaves=63, min_data_in_leaf=100, feature_fraction=0.9,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=0)
ROUNDS = 400


def pinball(y, q, a):
    d = y - q
    return float(np.mean(np.maximum(a * d, (a - 1) * d)))


def split(df: pd.DataFrame):
    start = df["start"]
    t0 = start.min().normalize()
    train_end = t0 + pd.DateOffset(months=8)
    cal_end = train_end + pd.DateOffset(months=2)
    return (start < train_end), (start >= train_end) & (start < cal_end), (start >= cal_end)


def fit_quantile(X, y, a, Xv=None, yv=None):
    p = dict(PARAMS, objective="quantile", alpha=a)
    return lgb.train(p, lgb.Dataset(X, y), ROUNDS)


def conformal_offset(scores: np.ndarray, a: float = ALPHA) -> float:
    n = len(scores)
    k = min(math.ceil((n + 1) * a), n)
    return float(np.sort(scores)[k - 1])


def run(data: Path, out: Path, report: Path) -> dict:
    hops = pd.read_parquet(data / "hops.parquet")
    X = build_features(hops)
    df = hops.loc[X.index]
    y = np.log1p(df.latency_min.to_numpy())
    fail = (~df.success).astype(int).to_numpy()
    tr, ca, te = (m.to_numpy() for m in split(df))
    health = [c for c in X.columns if c.startswith("op_")]

    models = {
        "q50": fit_quantile(X[tr], y[tr], 0.5),
        "q90": fit_quantile(X[tr], y[tr], ALPHA),
        "q90_no_health": fit_quantile(X[tr].drop(columns=health), y[tr], ALPHA),
        "q50_no_health": fit_quantile(X[tr].drop(columns=health), y[tr], 0.5),
        "fail": lgb.train(dict(PARAMS, objective="binary"), lgb.Dataset(X[tr], fail[tr]), ROUNDS),
    }

    def pred(name, mask):
        m = models[name]
        cols = m.feature_name()
        return m.predict(X[mask][cols])

    # --- conformal calibration of P90 (on log scale) -------------------------------
    q90_cal = pred("q90", ca)
    global_off = conformal_offset(y[ca] - q90_cal)
    kinds_cal = df.kind.to_numpy()[ca]
    per_kind = {}
    for k in np.unique(kinds_cal):
        m = kinds_cal == k
        per_kind[k] = conformal_offset((y[ca] - q90_cal)[m]) if m.sum() >= 50 else global_off

    # --- evaluation on the test months ----------------------------------------------
    yt = y[te]
    lat_t = df.latency_min.to_numpy()[te]
    kinds_t = df.kind.to_numpy()[te]
    outage_t = df.hidden_outage.to_numpy()[te]  # evaluation only
    base50 = np.log1p(df.planned_p50_min.to_numpy()[te])
    base90 = np.log1p(df.planned_p90_min.to_numpy()[te])
    q50 = pred("q50", te)
    q90 = pred("q90", te)
    q90_g = q90 + global_off
    q90_m = q90 + np.array([per_kind.get(k, global_off) for k in kinds_t])
    q50_nh, q90_nh = pred("q50_no_health", te), pred("q90_no_health", te)

    def p90_block(q):
        return dict(coverage=float(np.mean(yt <= q)),
                    coverage_in_outage=float(np.mean(yt[outage_t] <= q[outage_t])),
                    pinball=pinball(yt, q, ALPHA),
                    median_promise_min=float(np.median(np.expm1(q))))

    def p50_block(q):
        err = np.abs(np.expm1(q) - lat_t)
        return dict(mae_min=float(err.mean()), median_abs_err_min=float(np.median(err)),
                    mae_in_outage_min=float(err[outage_t].mean()), pinball_log=pinball(yt, q, 0.5))

    from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score  # only training installs it

    pf_t = pred("fail", te)
    prior_fail = 1 - df.prior_success.to_numpy()[te]
    ft = fail[te]

    def cls_block(p):
        return dict(auc=float(roc_auc_score(ft, p)), log_loss=float(log_loss(ft, np.clip(p, 1e-6, 1 - 1e-6))),
                    brier=float(brier_score_loss(ft, p)),
                    mean_pred_in_outage=float(p[outage_t].mean()),
                    actual_fail_in_outage=float(ft[outage_t].mean()))

    # Lane-level calibration: does the P90 hold on each (rail, from, to) lane, not just on
    # average? Static priors are right on average and wrong lane by lane.
    lanes = (df.kind + "|" + df.src_country + "|" + df.dst_country).to_numpy()[te]
    lane_cov = {}
    for name, q in (("static_prior", base90), ("lightgbm_cqr_global", q90_g),
                    ("lightgbm_cqr_mondrian", q90_m), ("lightgbm_no_health", q90_nh)):
        errs, n_l = [], 0
        for ln in np.unique(lanes):
            m = lanes == ln
            if m.sum() >= 100:
                errs.append(abs(np.mean(yt[m] <= q[m]) - ALPHA))
                n_l += 1
        errs = np.array(errs)
        lane_cov[name] = dict(lanes=n_l, mean_abs_gap=float(errs.mean()),
                              share_lanes_off_by_5pts=float(np.mean(errs > 0.05)))

    worst_kind = {}
    for k in np.unique(kinds_t):
        m = kinds_t == k
        if m.sum() >= 200:
            worst_kind[k] = dict(n=int(m.sum()), cqr_global=float(np.mean(yt[m] <= q90_g[m])),
                                 cqr_mondrian=float(np.mean(yt[m] <= q90_m[m])))

    imp = models["q90"].feature_importance("gain")
    importance = dict(sorted(zip(models["q90"].feature_name(), (imp / imp.sum()).round(4).tolist()),
                             key=lambda kv: -kv[1])[:10])

    metrics = dict(
        rows=dict(train=int(tr.sum()), calibration=int(ca.sum()), test=int(te.sum()),
                  test_outage_hops=int(outage_t.sum())),
        p50=dict(static_prior=p50_block(base50), lightgbm_no_health=p50_block(q50_nh), lightgbm=p50_block(q50)),
        p90=dict(static_prior=p90_block(base90), lightgbm_no_health=p90_block(q90_nh), lightgbm_raw=p90_block(q90),
                 lightgbm_cqr_global=p90_block(q90_g), lightgbm_cqr_mondrian=p90_block(q90_m)),
        failure=dict(static_prior=cls_block(prior_fail), lightgbm=cls_block(pf_t)),
        p90_lane_calibration=lane_cov,
        p90_coverage_by_kind=worst_kind,
        conformal=dict(global_offset_log=global_off, per_kind_offset_log=per_kind),
        q90_top_features=importance,
    )
    out.mkdir(parents=True, exist_ok=True)
    for name, m in models.items():
        m.save_model(str(out / f"hop_{name}.txt"))
    (out / "conformal.json").write_text(json.dumps(metrics["conformal"], indent=1))
    report.mkdir(parents=True, exist_ok=True)
    (report / "eta_metrics.json").write_text(json.dumps(metrics, indent=1))
    (report / "eta_report.md").write_text(render(metrics))
    return metrics


def render(m: dict) -> str:
    r = m["rows"]
    lines = ["# Hop delivery-time and success models", "",
             f"Time-based split on hop start: train {r['train']:,} hops (8 months), calibration "
             f"{r['calibration']:,} (2 months), test {r['test']:,} (last 2 months, "
             f"{r['test_outage_hops']:,} during hidden outages).", "",
             "## P50 (typical delivery time)", "",
             "| model | MAE (min) | median abs err (min) | MAE during outages (min) |", "|---|---|---|---|"]
    for k, v in m["p50"].items():
        lines.append(f"| {k} | {v['mae_min']:.1f} | {v['median_abs_err_min']:.2f} | {v['mae_in_outage_min']:.1f} |")
    lines += ["", "## P90 promise (target coverage 90%)", "",
              "| model | coverage | coverage during outages | pinball (log) | median promise (min) |",
              "|---|---|---|---|---|"]
    for k, v in m["p90"].items():
        lines.append(f"| {k} | {v['coverage']:.1%} | {v['coverage_in_outage']:.1%} | {v['pinball']:.4f} | "
                     f"{v['median_promise_min']:.1f} |")
    lines += ["", "## P90 calibration lane by lane (rail, from-country, to-country; lanes with 100+ test hops)", "",
              "| model | lanes | mean gap from 90% | lanes off by more than 5 points |", "|---|---|---|---|"]
    for k, v in m["p90_lane_calibration"].items():
        lines.append(f"| {k} | {v['lanes']} | {v['mean_abs_gap']:.1%} | {v['share_lanes_off_by_5pts']:.0%} |")
    lines += ["", "## Hop failure", "", "| model | AUC | log loss | Brier | mean predicted fail in outages | actual |",
              "|---|---|---|---|---|---|"]
    for k, v in m["failure"].items():
        lines.append(f"| {k} | {v['auc']:.3f} | {v['log_loss']:.4f} | {v['brier']:.4f} | "
                     f"{v['mean_pred_in_outage']:.1%} | {v['actual_fail_in_outage']:.1%} |")
    lines += ["", "## P90 coverage by edge kind (test)", "", "| kind | hops | CQR global | CQR per kind |",
              "|---|---|---|---|"]
    for k, v in sorted(m["p90_coverage_by_kind"].items(), key=lambda kv: kv[1]["cqr_global"]):
        lines.append(f"| {k} | {v['n']:,} | {v['cqr_global']:.1%} | {v['cqr_mondrian']:.1%} |")
    lines += ["", "## Top P90 features (gain share)", ""]
    lines += [f"- {k}: {v:.1%}" for k, v in m["q90_top_features"].items()]
    return "\n".join(lines) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/sim")
    p.add_argument("--out", default="models")
    p.add_argument("--report", default="reports")
    a = p.parse_args(argv)
    m = run(Path(a.data), Path(a.out), Path(a.report))
    print(render(m))


if __name__ == "__main__":
    main()
