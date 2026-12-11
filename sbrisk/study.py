"""End-to-end study -> results/study.json

Part A (real NFL data): price games with Elo and a Bayesian dynamic team-strength model, compare with
the closing market, check calibration, and backtest betting against the closing spread.
Part B (simulated bettors on real games): Bayesian profiling from ROI vs CLV, and limit policies.
Training: seasons <= 2016 (pricing), bettor calibration population on 2010-2015 games.
Test: 2017-2025 for pricing, 2016-2025 bettor population for profiling and limits.
"""
from __future__ import annotations

import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from .bettors import PAY, simulate_bettors
from .data import load_games
from .limits import flags, replay, roi_rule_flags
from .pricing import elo_run, fit_elo, fit_kalman, kalman_run
from .profiling import bettor_means, fit_mixture, p_sharp, pooled_within_sd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
TRAIN, TEST = range(2002, 2017), range(2017, 2026)


def logloss(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def calib_bins(p, y, bins=10):
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    b = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    rows = [{"p_mean": float(p[b == i].mean()), "y_rate": float(y[b == i].mean()), "n": int((b == i).sum())} for i in range(bins)]
    ece = float(sum(r["n"] * abs(r["p_mean"] - r["y_rate"]) for r in rows) / len(p))
    return rows, ece


def boot_ci(x, reps=2000, seed=0):
    rng = np.random.default_rng(seed)
    m = [rng.choice(x, len(x)).mean() for _ in range(reps)]
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def pricing_study(g):
    prm = fit_kalman(g, TRAIN)
    k = kalman_run(g, prm)
    ek, eh = fit_elo(g, TRAIN)
    e = elo_run(g, ek, eh)
    g = g.assign(p_kalman=k.p_home, mu_kalman=k.mu, sd_kalman=k.sd, hfa_kalman=k.hfa, p_elo=e.p_home)
    has = g.market_p_home.notna() & (g.margin != 0)
    tr, te = has & g.season.isin(TRAIN) & (g.season >= 2007), has & g.season.isin(TEST)
    # stacking: does the model add anything to the market?
    X = lambda d: np.column_stack([logit(np.clip(d.market_p_home, 1e-4, 1 - 1e-4)), logit(np.clip(d.p_kalman, 1e-4, 1 - 1e-4))])
    stack = LogisticRegression(C=1e6).fit(X(g[tr]), (g.margin[tr] > 0))
    g.loc[te, "p_stack"] = stack.predict_proba(X(g[te]))[:, 1]
    y = (g.margin[te] > 0).values.astype(float)
    out = {"params": {k_: float(v) for k_, v in prm.__dict__.items()}, "elo_params": {"k": ek, "hfa": eh},
           "test_games": int(te.sum()), "test_seasons": [min(TEST), max(TEST)],
           "market_overround_median": float(g.market_overround[te].median()),
           "stack_coefficients": {"market": float(stack.coef_[0][0]), "model": float(stack.coef_[0][1])}}
    for name, col in (("coin_flip", None), ("elo", "p_elo"), ("bayes_strength", "p_kalman"), ("market_close", "market_p_home"), ("stack_market_model", "p_stack")):
        p = np.full(len(y), 0.5) if col is None else g.loc[te, col].values
        rows, ece = calib_bins(p, y) if col else ([], None)
        out[name] = {"log_loss": logloss(p, y), "brier": float(np.mean((p - y) ** 2)),
                     "accuracy": float(np.mean((p > 0.5) == y)), "ece": ece, "calibration": rows}
    # margin accuracy vs the closing spread
    tm = g.season.isin(TEST) & g.spread_line.notna()
    out["margin_rmse"] = {"bayes_strength": float(np.sqrt(np.mean((g.margin[tm] - g.mu_kalman[tm]) ** 2))),
                          "closing_spread": float(np.sqrt(np.mean((g.margin[tm] - g.spread_line[tm]) ** 2)))}
    out["hfa_by_season"] = {int(s): float(v) for s, v in g.groupby("season").hfa_kalman.mean().loc[2007:2025].items()}
    # betting the model against the closing spread at -110
    bt = {}
    for t in (1, 2, 3, 4):
        d = g[tm]
        edge = d.mu_kalman - d.spread_line
        sel = edge.abs() >= t
        side = np.sign(edge[sel])
        cover = side * (d.margin[sel] - d.spread_line[sel])
        r = np.where(cover > 0, PAY, np.where(cover < 0, -1.0, 0.0))
        bt[f"edge>={t}"] = {"bets": int(sel.sum()), "win_rate_ex_push": float((cover > 0).sum() / max((cover != 0).sum(), 1)),
                            "roi": float(r.mean()), "roi_95ci": boot_ci(r)}
    out["ats_backtest"] = bt
    out["breakeven_win_rate"] = 110 / 210
    return out, g


def bettor_study(g):
    gg = g[g.spread_line.notna()]
    cal, te = gg[gg.season.between(2010, 2015)], gg[gg.season.between(2016, 2025)]
    Bc, bc = simulate_bettors(cal, 4000, seed=100)
    Bt, bt = simulate_bettors(te, 6000, seed=0)
    by_type = bt.merge(Bt[["bettor", "type"]], on="bettor").groupby("type").agg(
        bettors=("bettor", "nunique"), bets=("result", "size"), roi=("result", "mean"), clv=("clv", "mean"),
        expected_roi=("true_ev", "mean"))
    out = {"calibration_population": {"games": int(len(cal)), "bettors": int(len(Bc)), "bets": int(len(bc))},
           "test_population": {"games": int(len(te)), "bettors": int(len(Bt)), "bets": int(len(bt))},
           "by_type": json.loads(by_type.to_json(orient="index"))}
    models = {}
    for col in ("clv", "result"):
        s = pooled_within_sd(bc, col)
        mm = bettor_means(bc, col)
        mm = mm[mm.n >= 5]
        models[col] = fit_mixture(mm.m.values, mm.n.values, s)
    out["mixture_fit"] = {c: {"summary": m["summary"], "rhat": m["rhat"], "per_bet_sd": m["s"]} for c, m in models.items()}
    sh, ch = Bt.set_index("bettor").sharp, Bt.set_index("bettor").chaser
    curve = []
    for k in (10, 25, 50, 100, 200):
        for col, label in (("clv", "CLV"), ("result", "ROI")):
            mm = bettor_means(bt, col, k)
            mm = mm[mm.n >= k]
            p = p_sharp(models[col], mm.m.values, mm.n.values)
            yv, cv = sh.loc[mm.bettor].values, ch.loc[mm.bettor].values
            thr = np.quantile(p[~yv], 0.99)
            curve.append({"bets": k, "signal": label, "bettors": int(len(mm)), "sharps": int(yv.sum()),
                          "auc": float(roc_auc_score(yv, p)), "recall_at_1pct_false_flags": float((p[yv] > thr).mean()),
                          "sharps_p_over_0_9": float((p[yv] >= 0.9).mean()),
                          "recreational_p_over_0_9": float((p[~yv & ~cv] >= 0.9).mean()),
                          "chasers_p_over_0_9": float((p[cv] >= 0.9).mean())})
    out["detection_curve"] = curve
    F = flags(bt, {"clv_bayes": ("clv", models["clv"]), "roi_bayes": ("res", models["result"])})
    pol = {"no_limits": replay(bt, Bt, None), "roi_rule_10pct_30bets": replay(bt, Bt, roi_rule_flags(bt)),
           "roi_bayes": replay(bt, Bt, F["roi_bayes"]), "clv_bayes": replay(bt, Bt, F["clv_bayes"]),
           "oracle": replay(bt, Bt, None, oracle=True)}
    base, orc = pol["no_limits"]["book_expected_profit"], pol["oracle"]["book_expected_profit"]
    for v in pol.values():
        v["share_of_oracle_expected_gain"] = (v["book_expected_profit"] - base) / (orc - base)
    out["limit_policies"] = pol
    with open(RES / "bettor_models.pkl", "wb") as f:
        pickle.dump(models, f)
    return out, Bt, bt


def main():
    t0 = time.time()
    RES.mkdir(exist_ok=True)
    g = load_games()
    a, gp = pricing_study(g)
    print(f"[{time.time()-t0:.0f}s] pricing: model {a['bayes_strength']['log_loss']:.4f} market {a['market_close']['log_loss']:.4f}", flush=True)
    b, Bt, bt = bettor_study(g)
    print(f"[{time.time()-t0:.0f}s] bettors done", flush=True)
    (RES / "study.json").write_text(json.dumps({"pricing": a, "bettors": b}, indent=2, default=float))
    gp[["game_id", "season", "week", "gameday", "home_team", "away_team", "margin", "spread_line", "market_p_home",
        "p_kalman", "mu_kalman", "sd_kalman", "hfa_kalman", "p_elo", "p_stack"]].to_csv(RES / "game_predictions.csv", index=False)
    print(f"[{time.time()-t0:.0f}s] done")


if __name__ == "__main__":
    main()
