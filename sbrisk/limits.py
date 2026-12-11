"""Betting-limit policies replayed week by week over the test seasons.

Each week, every bettor's P(sharp) is computed from bets in *previous* weeks only. Once a policy flags
a bettor, their maximum stake is capped (default $50) for the rest of the replay. Bets themselves
(sides, lines, outcomes) do not change — only how much is accepted — so all policies face exactly the
same bettors and games.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .profiling import p_sharp


def prior_week_stats(bets: pd.DataFrame) -> pd.DataFrame:
    wk = bets.groupby(["bettor", "week"]).agg(clv=("clv", "sum"), res=("result", "sum"), n=("clv", "size")).reset_index()
    wk = wk.sort_values(["bettor", "week"])
    for c in ("clv", "res", "n"):
        wk[f"cum_{c}"] = wk.groupby("bettor")[c].cumsum() - wk[c]  # strictly before this week
    return wk


def flags(bets: pd.DataFrame, models: dict, threshold: float = 0.9, min_bets: int = 10) -> dict:
    wk = prior_week_stats(bets)
    out = {}
    n = wk.cum_n.values
    ok = n >= min_bets
    for name, (col, model) in models.items():
        p = np.zeros(len(wk))
        m = np.where(n > 0, wk[f"cum_{col}"].values / np.maximum(n, 1), 0.0)
        p[ok] = p_sharp(model, m[ok], n[ok])
        f = pd.Series(p >= threshold, index=wk.index).groupby(wk.bettor).cummax()
        out[name] = wk.assign(flag=f.values)[["bettor", "week", "flag"]]
    return out


def roi_rule_flags(bets: pd.DataFrame, roi: float = 0.10, min_bets: int = 30) -> pd.DataFrame:
    """Common heuristic: limit anyone with ROI above 10% after at least 30 bets."""
    wk = prior_week_stats(bets)
    f = (wk.cum_n >= min_bets) & (wk.cum_res / wk.cum_n.clip(lower=1) > roi)
    return wk.assign(flag=f.groupby(wk.bettor).cummax().values)[["bettor", "week", "flag"]]


def replay(bets: pd.DataFrame, bettors: pd.DataFrame, flag_table: pd.DataFrame | None, cap: float = 50.0,
           oracle: bool = False) -> dict:
    b = bets.merge(bettors[["bettor", "sharp", "chaser"]], on="bettor")
    if oracle:
        b["flag"] = b.sharp
    elif flag_table is None:
        b["flag"] = False
    else:
        b = b.merge(flag_table, on=["bettor", "week"], how="left")
        b["flag"] = b.flag.fillna(False).astype(bool)
    b["stake"] = np.where(b.flag, np.minimum(b.desired_stake, cap), b.desired_stake)
    b["pnl"] = b.stake * b.result  # bettor's P&L; the book's is the negative
    b["exp_pnl"] = b.stake * b.true_ev  # expected P&L if the closing line is fair
    flagged = b.groupby("bettor").flag.any()
    first = b[b.flag].groupby("bettor").n_prior.min()
    sh = bettors.set_index("bettor").sharp
    ch = bettors.set_index("bettor").chaser
    rec_ids = sh.index[~sh]; sharp_ids = sh.index[sh]; chaser_ids = ch.index[ch]
    return {"book_profit": float(-b.pnl.sum()), "book_expected_profit": float(-b.exp_pnl.sum()), "handle": float(b.stake.sum()),
            "book_margin": float(-b.pnl.sum() / b.stake.sum()),
            "sharp_profit": float(b.pnl[b.sharp].sum()), "rec_handle": float(b.stake[~b.sharp].sum()),
            "sharps_flagged": float(flagged.reindex(sharp_ids, fill_value=False).mean()),
            "recs_flagged": float(flagged.reindex(rec_ids, fill_value=False).mean()),
            "recs_flagged_count": int(flagged.reindex(rec_ids, fill_value=False).sum()),
            "chasers_flagged": float(flagged.reindex(chaser_ids, fill_value=False).mean()),
            "sharp_handle_share_unlimited": float(b.desired_stake[b.sharp].sum() / b.desired_stake.sum()),
            "median_bets_before_sharp_flagged": float(first.reindex(sharp_ids).median()) if len(first.reindex(sharp_ids).dropna()) else None}
