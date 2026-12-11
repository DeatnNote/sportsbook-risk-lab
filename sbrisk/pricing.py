"""Pricing models for NFL games, each predicting games strictly before they are played.

  elo     538-style Elo with home-field advantage, margin-of-victory multiplier and season regression
  kalman  Bayesian dynamic team-strength model: every team's strength (points above average) and the
          league's home-field advantage follow random walks; each game's margin is
              margin = hfa * (not neutral) + s_home - s_away + noise
          Because everything is Gaussian, the posterior after each game is exact (Kalman filter), and every
          forecast comes with its own uncertainty, which feeds the win probability:
              P(home win) = Phi( mean / sqrt(var_strengths + noise^2) )
          Hyper-parameters (noise, week-to-week and between-season drift, season regression, prior spread)
          are chosen by maximising the predictive likelihood on training seasons (empirical Bayes).
  market  the closing moneyline with the bookmaker margin removed

All games on the same day are priced before any of that day's results are used.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm


def _team_index(games):
    teams = sorted(set(games.home_team) | set(games.away_team))
    return {t: i for i, t in enumerate(teams)}


@dataclass
class KalmanParams:
    sigma: float = 13.5        # game-level noise (points)
    q_week: float = 0.3        # strength variance added per week
    rho: float = 0.7           # between-season regression of strengths
    q_season: float = 4.0      # extra variance at a new season
    p0: float = 25.0           # prior variance of strengths
    h0: float = 2.5            # prior home-field advantage
    q_hfa: float = 0.005       # weekly drift variance of home-field advantage

    def to_vec(self):
        return np.log([self.sigma, self.q_week, self.rho / (1 - self.rho), self.q_season, self.p0, self.q_hfa])

    @staticmethod
    def from_vec(v, h0):
        e = np.exp(v)
        return KalmanParams(e[0], e[1], e[2] / (1 + e[2]), e[3], e[4], h0, e[5])


def _arrays(games):
    idx = _team_index(games)
    day = pd.factorize(games.gameday)[0]
    return (len(idx), games.home_team.map(idx).values, games.away_team.map(idx).values,
            games.neutral.values.astype(float), games.margin.values.astype(float), day,
            games.season.values, games.week.values)


def kalman_run(games: pd.DataFrame, prm: KalmanParams, arrays=None) -> pd.DataFrame:
    n, hi, ai, neu, y, day, season, week = arrays or _arrays(games)
    N = len(y)
    x = np.zeros(n + 1); x[n] = prm.h0
    P = np.eye(n + 1) * prm.p0; P[n, n] = 4.0
    mu = np.zeros(N); var = np.zeros(N); hfa = np.zeros(N)
    s2 = prm.sigma ** 2
    i = 0
    prev_season, prev_week = None, None
    diag = np.arange(n)
    while i < N:
        j = i
        while j < N and day[j] == day[i]:
            j += 1
        s, w = season[i], week[i]
        if prev_season is not None and s != prev_season:  # new season: regress toward 0, widen
            x[:n] *= prm.rho
            P[:n, :n] = prm.rho ** 2 * P[:n, :n]
            P[diag, diag] += prm.q_season
            P[:n, n] *= prm.rho; P[n, :n] *= prm.rho
        elif prev_week is not None and w != prev_week:
            P[diag, diag] += prm.q_week
            P[n, n] += prm.q_hfa
        prev_season, prev_week = s, w
        for k in range(i, j):  # price the whole day first
            h, a, c = hi[k], ai[k], 1.0 - neu[k]
            mu[k] = x[h] - x[a] + c * x[n]
            hP_ = P[h] - P[a] + c * P[n]
            var[k] = hP_[h] - hP_[a] + c * hP_[n] + s2
            hfa[k] = x[n]
        for k in range(i, j):  # then learn from its results
            h, a, c = hi[k], ai[k], 1.0 - neu[k]
            PH = P[:, h] - P[:, a] + c * P[:, n]
            S = PH[h] - PH[a] + c * PH[n] + s2
            K = PH / S
            x = x + K * (y[k] - (x[h] - x[a] + c * x[n]))
            P = P - np.outer(K, PH)
        i = j
    out = pd.DataFrame({"mu": mu, "sd": np.sqrt(var), "hfa": hfa}, index=games.index)
    out["p_home"] = norm.cdf(out.mu / out.sd)
    return out


def fit_kalman(games: pd.DataFrame, fit_seasons, start=KalmanParams()) -> KalmanParams:
    games = games[games.season <= max(fit_seasons)]
    mask = games.season.isin(fit_seasons).values
    arr = _arrays(games)

    def nll(v):
        prm = KalmanParams.from_vec(v, start.h0)
        o = kalman_run(games, prm, arr)
        z = (games.margin.values - o.mu.values) / o.sd.values
        return float(np.sum((0.5 * z ** 2 + np.log(o.sd.values))[mask]))

    res = minimize(nll, start.to_vec(), method="Nelder-Mead", options={"maxiter": 250, "xatol": 1e-3, "fatol": 0.5})
    return KalmanParams.from_vec(res.x, start.h0)


def elo_run(games: pd.DataFrame, k: float = 20.0, hfa: float = 48.0, regress: float = 1 / 3) -> pd.DataFrame:
    idx = _team_index(games)
    R = np.full(len(idx), 1505.0)
    p = np.zeros(len(games)); diff = np.zeros(len(games))
    season = None
    for day, g in games.groupby("gameday", sort=True):
        s = int(g.season.iloc[0])
        if season is not None and s != season:
            R = R + regress * (1505.0 - R)
        season = s
        ups = []
        for i, r in zip(g.index, g.itertuples()):
            d = R[idx[r.home_team]] - R[idx[r.away_team]] + hfa * (1 - r.neutral)
            diff[i] = d
            p[i] = 1 / (1 + 10 ** (-d / 400))
            ups.append((idx[r.home_team], idx[r.away_team], d, p[i], r.margin))
        for h, a, d, ph, m in ups:
            outcome = 1.0 if m > 0 else 0.0 if m < 0 else 0.5
            win_d = d if m > 0 else -d
            mult = np.log(abs(m) + 1) * 2.2 / (win_d * 0.001 + 2.2)
            delta = k * mult * (outcome - ph)
            R[h] += delta; R[a] -= delta
    return pd.DataFrame({"p_home": p, "elo_diff": diff}, index=games.index)


def fit_elo(games, fit_seasons):
    mask = games.season.isin(fit_seasons).values & (games.margin.values != 0)
    y = (games.margin.values > 0)[mask]
    best = None
    for k in (10, 15, 20, 25, 30):
        for h in (30, 40, 50, 60, 70):
            p = np.clip(elo_run(games, k, h).p_home.values[mask], 1e-6, 1 - 1e-6)
            ll = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
            if best is None or ll < best[0]:
                best = (ll, k, h)
    return best[1], best[2]
