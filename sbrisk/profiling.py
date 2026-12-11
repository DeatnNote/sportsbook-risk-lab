"""Bayesian customer profiling: probability that a bettor is sharp, from ROI or from CLV.

Population model (fitted in PyMC on a separate calibration population of bettors on 2010-2015 games):
    bettor mean signal  m_i ~ pi * N(mu_sharp, tau_s^2 + s^2/n_i) + (1 - pi) * N(mu_rec, tau_r^2 + s^2/n_i)
where s is the per-bet spread of the signal and n_i the bettor's number of bets. Shrinkage is built in:
with few bets the s^2/n_i term dominates and the posterior stays near the prior share of sharps.
For a new bettor, P(sharp | m, n) is averaged over the posterior draws of the population parameters.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pymc as pm
from scipy.stats import norm


def bettor_means(bets: pd.DataFrame, col: str, k: int | None = None) -> pd.DataFrame:
    b = bets if k is None else bets[bets.n_prior < k]
    return b.groupby("bettor")[col].agg(m="mean", n="size").reset_index()


def fit_mixture(m: np.ndarray, n: np.ndarray, s: float, seed: int = 0, draws: int = 600) -> dict:
    with pm.Model():
        pi = pm.Beta("pi", 1, 9)
        mu_r = pm.Normal("mu_r", 0, 1)
        delta = pm.HalfNormal("delta", 2)
        mu_s = pm.Deterministic("mu_s", mu_r + delta)
        tau_r = pm.HalfNormal("tau_r", 0.5)
        tau_s = pm.HalfNormal("tau_s", 0.5)
        se2 = s ** 2 / n
        sig = pm.math.stack([pm.math.sqrt(tau_r ** 2 + se2), pm.math.sqrt(tau_s ** 2 + se2)], axis=1)
        pm.NormalMixture("obs", w=pm.math.stack([1 - pi, pi]), mu=pm.math.stack([mu_r, mu_s]), sigma=sig, observed=m)
        idata = pm.sample(draws, tune=600, chains=2, random_seed=seed, progressbar=False, target_accept=0.9)
    post = idata.posterior
    d = {k: post[k].values.reshape(-1) for k in ("pi", "mu_r", "mu_s", "tau_r", "tau_s")}
    d["s"] = s
    summ = {k: {"mean": float(v.mean()), "q05": float(np.quantile(v, 0.05)), "q95": float(np.quantile(v, 0.95))}
            for k, v in d.items() if k != "s"}
    rhat = {}
    for k in ("pi", "mu_r", "mu_s", "tau_r", "tau_s"):
        ch = post[k].values  # (chain, draw)
        w = ch.var(axis=1, ddof=1).mean()
        b = ch.shape[1] * ch.mean(axis=1).var(ddof=1)
        var_hat = (ch.shape[1] - 1) / ch.shape[1] * w + b / ch.shape[1]
        rhat[k] = float(np.sqrt(var_hat / w))  # Gelman-Rubin R-hat (non-split)
    return {"draws": d, "s": s, "summary": summ, "rhat": rhat}


def p_sharp(model: dict, m: np.ndarray, n: np.ndarray, n_draws: int = 300) -> np.ndarray:
    d = model["draws"]
    idx = np.linspace(0, len(d["pi"]) - 1, n_draws).astype(int)
    m = np.asarray(m, float)[:, None]
    se2 = (model["s"] ** 2 / np.asarray(n, float))[:, None]
    pi, mr, ms, tr, ts = (d[k][idx][None, :] for k in ("pi", "mu_r", "mu_s", "tau_r", "tau_s"))
    ls = np.log(pi) + norm.logpdf(m, ms, np.sqrt(ts ** 2 + se2))
    lr = np.log(1 - pi) + norm.logpdf(m, mr, np.sqrt(tr ** 2 + se2))
    return (1 / (1 + np.exp(lr - ls))).mean(1)


def pooled_within_sd(bets: pd.DataFrame, col: str) -> float:
    g = bets.groupby("bettor")[col]
    dev = bets[col] - g.transform("mean")
    dof = len(bets) - g.ngroups
    return float(np.sqrt((dev ** 2).sum() / dof))
