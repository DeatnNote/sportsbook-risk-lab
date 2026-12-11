# Sportsbook Risk Lab — Pricing Accuracy, Customer Profiling & Betting Limits

Three sportsbook risk problems, each scored against something that can be checked:

1. **Pricing accuracy** — a Bayesian team-strength model and Elo price **real NFL games**, compared with
   the **real closing market** on calibration, log loss and a betting backtest.
2. **Customer profiling** — how quickly a *sharp* bettor can be told apart from a recreational one, using
   Bayesian models of return on investment (ROI) vs. closing-line value (CLV).
3. **Betting limits** — limit policies replayed over ten seasons, measuring the book's expected profit
   against how many recreational customers get limited by mistake.

**What is real and what is simulated**
- **Real:** every NFL game 1999–2025 from [nflverse](https://github.com/nflverse/nfldata) — scores,
  closing spreads and closing moneylines (moneylines from 2007).
- **Simulated:** the bettors and the opening line. Bets are placed on the real games and settled against the
  real final scores and real closing spreads; opening lines are the closing line plus noise (openers are less
  accurate). Because the bettors are simulated, each one's true type is known, which is what makes the
  profiling and limit results measurable. Not FanDuel data.

![dashboard](results/dashboard.png)

## 1. Pricing accuracy (real games; trained ≤ 2016, tested 2017–2025, 2,485 games)

The Bayesian model treats each team's strength and the league's home-field advantage as quantities that
drift week to week and regress between seasons. Because everything is Gaussian, the posterior after each
game is exact (a Kalman filter), and each forecast carries its own uncertainty. Its six hyper-parameters
are set by maximising predictive likelihood on 2002–2016. All games on a day are priced before any of that
day's results are used (tested).

| Model | Log loss | Brier | Calibration error (ECE) |
|---|---|---|---|
| Coin flip | 0.693 | 0.250 | — |
| Elo (K = 20, home +60) | 0.637 | 0.223 | 0.035 |
| Bayesian team strength | 0.636 | 0.223 | 0.041 |
| **Closing market (vig removed)** | **0.607** | **0.210** | **0.015** |
| Market + model stacked | 0.608 | 0.210 | 0.013 |

![calibration](results/calibration.png)

- **The closing line is far better than either model**, because it prices injuries, quarterback changes and
  weather that results-only models never see. Stacking the model on top of the market added nothing out of
  sample (market weight 0.90, model 0.19).
- **Margin error:** 13.2 points for the model vs 12.8 for the closing spread.
- **The model over-favoured home teams** (average home-win probability 56.5% vs. an actual 54.6%; the
  market said 55.4%). It estimated home-field advantage falling from 2.6 points to 2.2 after 2019, but the
  drift is slow by design.
- **Betting the model against the closing spread loses money:** −4.4% ROI on 1,810 bets where it disagreed
  by at least a point (95% CI −9.0% to +0.1%), and no edge threshold produced a reliable profit. A
  sportsbook should use the closing line as the benchmark for its own prices, not a model like this.

## 2. Customer profiling (simulated bettors on real 2016–2025 games)

6,000 bettors, each active for about two seasons: 93% recreational, 5% **steam chasers** (follow line moves
late — slightly positive CLV but still losing), 2% **sharp**.

| Type | Bettors | Bets | Realised ROI | Expected ROI | Mean CLV (points) |
|---|---|---|---|---|---|
| Recreational | 5,570 | 415,726 | −5.4% | −4.5% | 0.00 |
| Steam chaser | 292 | 21,375 | −2.4% | −3.3% | +0.21 |
| Sharp | 125 | 29,456 | +5.0% | +1.6% | +1.06 |

A **Bayesian mixture model** (PyMC) was fitted on a separate population of 4,000 bettors on 2010–2015
games: each bettor's average signal comes from either a recreational or a sharp distribution, with
measurement error that shrinks as bets accumulate. It recovered a 2.2% sharp share and a +1.11-point sharp
CLV from CLV (true values 2% and about +1.06); from ROI the sharp share was poorly identified (8.6%).

| Bets observed | Sharps caught at 1% false flags — from CLV | — from ROI |
|---|---|---|
| 10 | **85%** | 4% |
| 25 | **98%** | 4% |
| 50 | 100% | 10% |
| 200 | 100% | 34% |

![detection](results/detection.png)

ROI is what a book ultimately cares about, but one NFL bet's outcome is nearly a coin flip; CLV carries
the same information without the outcome noise. No steam chaser reached a 90% sharp probability from CLV.

## 3. Betting limits (same bettors, replayed week by week)

Each week, every bettor's P(sharp) is updated using only earlier weeks; once a policy flags someone, their
stake is capped at $50. Sharps would otherwise be 20% of handle.

| Policy | Book expected profit | Share of oracle gain | Sharps limited | Recreational customers limited | Bets before a sharp is limited (median) |
|---|---|---|---|---|---|
| No limits | $610.0K | — | 0% | 0 | — |
| ROI > 10% after 30 bets (common heuristic) | $611.7K | 5% | 73% | **1,242 (21%)** | 36 |
| Bayesian, from ROI (P > 0.9) | $610.0K | 0% | 1% | 0 | 245 |
| **Bayesian, from CLV (P > 0.9)** | **$643.4K** | **94%** | **100%** | **9 (0.2%)** | **15** |
| Oracle (true sharps limited from day one) | $645.7K | 100% | 100% | 0 | 0 |

![policies](results/policies.png)

The ROI heuristic mostly catches **lucky recreational customers** — limiting 1,242 people who were
expected to lose money — and barely changes expected profit. Expected profit is used for the comparison
because realised profit over a few hundred games swings with luck (realised: $560K with no limits, $672K
with CLV limits, $690K for the oracle).

## Layout
```
sbrisk/
  data.py       nflverse games, moneyline -> vig-free probability
  pricing.py    Elo and Bayesian dynamic team-strength model (Kalman filter) + empirical-Bayes fitting
  bettors.py    simulated recreational / steam-chaser / sharp bettors on real games
  profiling.py  PyMC mixture model; P(sharp) from ROI or CLV
  limits.py     week-by-week limit policies and replay
  study.py      end-to-end study -> results/study.json, results/game_predictions.csv
  report.py     figures and results/dashboard.html (self-contained, opens offline)
tests/          no-peeking tests for pricing and flags, settlement, shrinkage, a synthetic league
```

## Run
```bash
pip install -r requirements.txt
python -m sbrisk.study     # ~3 min
python -m sbrisk.report
pytest -q
```

## Limits
- Bettors and opening lines are simulated; real sharp CLV is smaller and real customers mix behaviours,
  so real detection is slower than shown here. The ordering of methods is the transferable result.
- Pricing uses only results; it has no injury, quarterback, weather or player data.
- Only point spreads are bet in the simulation; no totals, props, parlays or live betting.
- The mixture model's ROI version converged less cleanly (largest R-hat 1.05 vs 1.00 for CLV).
