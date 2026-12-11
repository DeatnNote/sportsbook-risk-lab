import numpy as np
import pandas as pd
import pytest

from sbrisk.bettors import PAY, simulate_bettors
from sbrisk.data import american_to_prob, load_games
from sbrisk.limits import flags, prior_week_stats, replay
from sbrisk.pricing import KalmanParams, elo_run, kalman_run
from sbrisk.profiling import p_sharp


@pytest.fixture(scope="module")
def games():
    return load_games()


def test_moneyline_conversion():
    assert american_to_prob([-200])[0] == pytest.approx(2 / 3)
    assert american_to_prob([150])[0] == pytest.approx(0.4)


def test_real_data_loaded(games):
    assert len(games) > 7000
    assert games.margin.equals(games.home_score - games.away_score)
    m = games.market_p_home.dropna()
    assert ((m > 0) & (m < 1)).all()
    assert set(games.home_team) == set(games.away_team) and len(set(games.home_team)) == 32


def _league(n_days=300, seed=0):
    rng = np.random.default_rng(seed)
    teams = [f"T{i}" for i in range(8)]
    s = rng.normal(0, 5, 8)
    rows = []
    for d in range(n_days):
        h, a = rng.choice(8, 2, replace=False)
        rows.append({"gameday": pd.Timestamp("2020-01-01") + pd.Timedelta(days=d), "season": 2020, "week": d // 7,
                     "home_team": teams[h], "away_team": teams[a], "neutral": 0,
                     "margin": 2.0 + s[h] - s[a] + rng.normal(0, 10)})
    return pd.DataFrame(rows), dict(zip(teams, s))


def test_kalman_recovers_team_order():
    g, s = _league()
    o = kalman_run(g, KalmanParams(sigma=10, q_week=0.01, p0=25, h0=0))
    late = g.index >= 200
    true_diff = g.home_team.map(s) - g.away_team.map(s)
    assert np.corrcoef(o.mu[late], true_diff[late])[0, 1] > 0.9
    assert o.hfa.iloc[-1] == pytest.approx(2.0, abs=1.0)


def test_kalman_does_not_peek(games):
    g = games[games.season.between(2018, 2019)].reset_index(drop=True)
    base = kalman_run(g, KalmanParams())
    day = g.gameday.unique()[40]
    g2 = g.copy()
    g2.loc[g2.gameday >= day, "margin"] += 30  # change that day's and later results
    o2 = kalman_run(g2, KalmanParams())
    up_to = g.gameday <= day  # predictions for that day and earlier must not move
    np.testing.assert_allclose(base.mu[up_to], o2.mu[up_to])
    assert not np.allclose(base.mu[~up_to], o2.mu[~up_to])


def test_elo_home_advantage_neutral():
    g, _ = _league(50)
    e = elo_run(g, hfa=0.0)
    assert e.p_home.iloc[0] == pytest.approx(0.5)


@pytest.fixture(scope="module")
def sim(games):
    g = games[games.season.between(2018, 2019) & games.spread_line.notna()]
    return simulate_bettors(g, 800, seed=3, active_weeks=30)


def test_settlement_and_clv(sim, games):
    B, b = sim
    assert set(np.unique(b.result)) <= {PAY, -1.0, 0.0}
    by = b.merge(B[["bettor", "type"]], on="bettor").groupby("type").clv.mean()
    assert by["sharp"] > 0.5 > abs(by["recreational"])


def test_p_sharp_shrinks_and_orders():
    rng = np.random.default_rng(0)
    model = {"s": 0.9, "draws": {"pi": np.full(50, 0.02), "mu_r": np.zeros(50), "mu_s": np.ones(50),
                                 "tau_r": np.full(50, 0.05), "tau_s": np.full(50, 0.2)}}
    p_few = p_sharp(model, np.array([1.0]), np.array([1]))[0]
    p_many = p_sharp(model, np.array([1.0]), np.array([100]))[0]
    assert p_few < 0.2 < 0.99 < p_many  # one good bet proves little; 100 prove a lot
    p = p_sharp(model, np.array([-0.5, 0.0, 0.5, 1.0]), np.full(4, 50))
    assert np.all(np.diff(p) > 0)


def test_flags_use_only_previous_weeks(sim):
    B, b = sim
    wk = prior_week_stats(b)
    first = wk.groupby("bettor").head(1)
    assert (first.cum_n == 0).all()
    model = {"s": 0.9, "draws": {"pi": np.full(10, 0.02), "mu_r": np.zeros(10), "mu_s": np.ones(10),
                                 "tau_r": np.full(10, 0.05), "tau_s": np.full(10, 0.2)}}
    f = flags(b, {"clv": ("clv", model)})["clv"]
    assert not f.groupby("bettor").head(1).flag.any()  # nobody can be flagged before betting


def test_oracle_beats_no_limits_in_expectation(sim):
    B, b = sim
    none, orc = replay(b, B, None), replay(b, B, None, oracle=True)
    assert orc["book_expected_profit"] >= none["book_expected_profit"]
    assert orc["recs_flagged_count"] == 0
