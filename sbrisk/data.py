"""Real NFL games with closing lines (nflverse `games.csv`)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "games.csv"
RELOCATED = {"OAK": "LV", "SD": "LAC", "STL": "LA"}  # one id per franchise


def american_to_prob(ml) -> np.ndarray:
    ml = np.asarray(ml, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(ml < 0, -ml / (-ml + 100.0), 100.0 / (ml + 100.0))


def load_games() -> pd.DataFrame:
    g = pd.read_csv(RAW)
    g = g[g.home_score.notna() & g.away_score.notna()].copy()
    for c in ("home_team", "away_team"):
        g[c] = g[c].replace(RELOCATED)
    g["gameday"] = pd.to_datetime(g.gameday)
    g["neutral"] = (g.location == "Neutral").astype(int)
    g["margin"] = g.home_score - g.away_score  # = nflverse `result`
    ph, pa = american_to_prob(g.home_moneyline), american_to_prob(g.away_moneyline)
    g["market_p_raw_home"] = ph
    g["market_overround"] = ph + pa - 1
    g["market_p_home"] = ph / (ph + pa)  # vig removed proportionally
    g = g.sort_values(["gameday", "game_id"]).reset_index(drop=True)
    return g
