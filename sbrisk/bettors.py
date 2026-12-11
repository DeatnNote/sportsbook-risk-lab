"""Simulated bettors on real NFL games: who is sharp, how fast can we tell, and what do limits do?

Every bet is on a real game, settled against the real final margin and the real closing spread.
Only the bettors and the opening line are simulated:

  opening line   closing spread + Normal(0, 1.5) points, rounded to the half point (openers are less
                 accurate than closers)
  recreational   ~93% of bettors; pick sides with a favourite bias, bet at a random time between open and
                 close, small stakes. Expected return about -4.5% (the -110 vig).
  steam chaser   ~5%; recreational stakes, but follow line moves late: they bet the side the line is moving
                 toward after most of the move has happened. Small positive CLV, still losing money — the
                 natural false-positive trap for CLV-based profiling.
  sharp          ~2%; see a noisy version of where the line will close (skill varies a lot), bet before most
                 of the move when the opener looks off. Positive expected return.

Two signals per bettor:
  ROI   profit per unit staked — what the book ultimately cares about, but very noisy
  CLV   closing-line value: points between the line taken and the closing line, in the bettor's favour —
        no outcome noise, so it separates sharps far sooner
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

PAY = 100 / 110  # win at -110


def opening_lines(games: pd.DataFrame, seed: int, sd: float = 1.5) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.round((games.spread_line.values + rng.normal(0, sd, len(games))) * 2) / 2


def simulate_bettors(games: pd.DataFrame, n_bettors: int = 5000, sharp_share: float = 0.02, chaser_share: float = 0.05,
                     seed: int = 0, active_weeks: int = 40) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (bettors, bets). Games must have spread_line (closing, + = home favoured) and margin.
    Each bettor is active for `active_weeks` consecutive NFL weeks (about two seasons) starting at a random week."""
    rng = np.random.default_rng(seed)
    g = games.reset_index(drop=True)
    C = g.spread_line.values.astype(float)
    O = opening_lines(g, seed + 1)
    M = g.margin.values.astype(float)
    weeks = pd.factorize(g.season.astype(str) + "-" + g.week.astype(str).str.zfill(2))[0]
    n_weeks = weeks.max() + 1
    games_in_week = [np.flatnonzero(weeks == w) for w in range(n_weeks)]

    r = rng.random(n_bettors)
    sharp = r < sharp_share
    chaser = (r >= sharp_share) & (r < sharp_share + chaser_share)
    bettors = pd.DataFrame({"bettor": np.arange(n_bettors), "sharp": sharp, "chaser": chaser,
                            "type": np.where(sharp, "sharp", np.where(chaser, "steam_chaser", "recreational")),
                            "skill_noise": np.where(sharp, rng.uniform(0.6, 2.0, n_bettors), np.nan),
                            "rate": np.where(sharp, np.nan, rng.gamma(1.5, 1.3, n_bettors)),
                            "start_week": rng.integers(0, max(1, n_weeks - active_weeks), n_bettors),
                            "stake_median": np.where(sharp, rng.lognormal(np.log(100), 0.5, n_bettors),
                                                     rng.lognormal(np.log(25), 0.7, n_bettors))})
    rows = []
    for b in bettors.itertuples():
        for w in range(b.start_week, min(n_weeks, b.start_week + active_weeks)):
            gi = games_in_week[w]
            if b.sharp:
                S = C[gi] + rng.normal(0, b.skill_noise, len(gi))  # read on where the line will close
                edge = S - O[gi]
                keep = np.abs(edge) >= 1.5
                pick, sides = gi[keep], np.sign(edge[keep])
                u = rng.uniform(0, 0.6, len(pick))
            else:
                k = min(rng.poisson(b.rate), len(gi))
                if k == 0:
                    continue
                pick = rng.choice(gi, k, replace=False)
                if b.chaser:  # follow the move, late
                    mv = np.sign(C[pick] - O[pick])
                    sides = np.where(mv != 0, mv, rng.choice([-1.0, 1.0], k))
                    u = rng.uniform(0.6, 1.0, k)
                else:
                    fav_home = C[pick] > 0
                    take_fav = rng.random(k) < 0.62
                    sides = np.where(take_fav == fav_home, 1.0, -1.0)
                    u = rng.uniform(0, 1, k)
            if len(pick) == 0:
                continue
            L = np.round((O[pick] + u * (C[pick] - O[pick])) * 2) / 2
            stake = rng.lognormal(np.log(b.stake_median), 0.3, len(pick))
            for j, gidx in enumerate(pick):
                rows.append((b.bettor, w, gidx, sides[j], L[j], stake[j]))
    bets = pd.DataFrame(rows, columns=["bettor", "week", "game", "side", "line", "desired_stake"])
    c, m = C[bets.game.values], M[bets.game.values]
    s, L = bets.side.values, bets.line.values
    cover = s * (m - L)  # >0 win, <0 loss, 0 push
    bets["result"] = np.where(cover > 0, PAY, np.where(cover < 0, -1.0, 0.0))  # per unit staked
    bets["clv"] = s * (c - L)
    bets["true_ev"] = norm.cdf(s * (c - L) / 13.0) * (1 + PAY) - 1  # expected return if the close is fair
    bets = bets.sort_values(["week", "bettor", "game"]).reset_index(drop=True)
    bets["n_prior"] = bets.groupby("bettor").cumcount()
    return bettors, bets
