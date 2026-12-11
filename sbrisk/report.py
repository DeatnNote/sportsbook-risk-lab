"""Figures (results/*.png) and an interactive dashboard (results/dashboard.html)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
INK, MUTED, A, B, C, D = "#1c1c1a", "#62625c", "#2f6fdb", "#c2412d", "#1f8a4c", "#b7791f"
POLICY_LABEL = {"no_limits": "No limits", "roi_rule_10pct_30bets": "ROI > 10% after 30 bets",
                "roi_bayes": "Bayesian, from ROI", "clv_bayes": "Bayesian, from CLV", "oracle": "Oracle (true sharps)"}


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED)


def main():
    s = json.loads((RES / "study.json").read_text())
    pr, bt = s["pricing"], s["bettors"]

    # calibration
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.plot([0.15, 0.9], [0.15, 0.9], color=MUTED, lw=1, ls="--")
    for key, lab, col in (("market_close", "Closing market", A), ("bayes_strength", "Bayesian strength model", B), ("elo", "Elo", D)):
        cal = pd.DataFrame(pr[key]["calibration"])
        ax.plot(cal.p_mean, cal.y_rate, "o-", color=col, label=f"{lab} (log loss {pr[key]['log_loss']:.3f})", ms=4)
    ax.set_xlabel("Predicted home-win probability"); ax.set_ylabel("Actual home-win rate")
    ax.set_title(f"Calibration, {pr['test_games']:,} real NFL games 2017–2025", loc="left", fontsize=10.5, color=INK)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left"); style(ax)
    fig.tight_layout(); fig.savefig(RES / "calibration.png", dpi=150); plt.close(fig)

    # detection curve
    cur = pd.DataFrame(bt["detection_curve"])
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    for sig, col in (("CLV", A), ("ROI", B)):
        c = cur[cur.signal == sig]
        ax.plot(c.bets, c.recall_at_1pct_false_flags, "o-", color=col, label=f"From {sig}")
        for x, y in zip(c.bets, c.recall_at_1pct_false_flags):
            ax.text(x, y + 0.03, f"{y:.0%}", ha="center", fontsize=8, color=INK)
    ax.set_xscale("log"); ax.set_xticks(cur.bets.unique(), [str(x) for x in cur.bets.unique()])
    ax.set_ylim(0, 1.1); ax.set_xlabel("Bets observed per bettor"); ax.set_ylabel("Sharps caught at 1% false flags")
    ax.set_title("How fast sharp bettors can be identified", loc="left", fontsize=10.5, color=INK)
    ax.legend(frameon=False, loc="center right"); style(ax)
    fig.tight_layout(); fig.savefig(RES / "detection.png", dpi=150); plt.close(fig)

    # policies
    pol = bt["limit_policies"]
    keys = list(POLICY_LABEL)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    axes[0].barh([POLICY_LABEL[k] for k in keys], [pol[k]["book_expected_profit"] / 1e3 for k in keys], color=[MUTED, B, D, A, C])
    axes[0].set_xlabel("Book expected profit ($K)"); axes[0].invert_yaxis()
    axes[0].set_xlim(min(pol[k]["book_expected_profit"] for k in keys) / 1e3 * 0.95, max(pol[k]["book_expected_profit"] for k in keys) / 1e3 * 1.01)
    axes[1].barh([POLICY_LABEL[k] for k in keys], [pol[k]["recs_flagged_count"] for k in keys], color=[MUTED, B, D, A, C])
    axes[1].set_xlabel("Recreational customers limited"); axes[1].invert_yaxis(); axes[1].set_yticklabels([])
    for i, k in enumerate(keys):
        axes[1].text(pol[k]["recs_flagged_count"] + 10, i, f"{pol[k]['recs_flagged_count']:,}", va="center", fontsize=8, color=INK)
    for ax in axes:
        style(ax)
    fig.suptitle("Limit policies replayed on 10 seasons of real games (simulated bettors)", x=0.01, ha="left", fontsize=10.5, color=INK)
    fig.tight_layout(); fig.savefig(RES / "policies.png", dpi=150); plt.close(fig)

    # dashboard
    games = pd.read_csv(RES / "game_predictions.csv")
    d = make_subplots(rows=2, cols=2, subplot_titles=("Calibration (2017–2025)", "Home-field advantage: model vs average margin",
                                                     "Sharps caught at 1% false flags", "Limit policies: expected profit vs customers limited"))
    d.add_shape(type="line", x0=0.15, y0=0.15, x1=0.9, y1=0.9, line=dict(dash="dash", color="#999"), row=1, col=1)
    for key, lab, col in (("market_close", "Closing market", A), ("bayes_strength", "Bayesian model", B), ("elo", "Elo", D)):
        cal = pd.DataFrame(pr[key]["calibration"])
        d.add_trace(go.Scatter(x=cal.p_mean, y=cal.y_rate, mode="lines+markers", name=lab, line=dict(color=col)), 1, 1)
    hs = games[games.season.between(2007, 2025)].groupby("season").agg(hfa=("hfa_kalman", "mean"), margin=("margin", "mean")).reset_index()
    d.add_trace(go.Scatter(x=hs.season, y=hs.hfa, name="Model HFA (points)", line=dict(color=B)), 1, 2)
    d.add_trace(go.Bar(x=hs.season, y=hs.margin, name="Average home margin", marker_color="#c9c9c2", opacity=0.6), 1, 2)
    for sig, col in (("CLV", A), ("ROI", B)):
        c = cur[cur.signal == sig]
        d.add_trace(go.Scatter(x=c.bets, y=c.recall_at_1pct_false_flags, mode="lines+markers", name=f"From {sig}", line=dict(color=col)), 2, 1)
    for k, col in zip(keys, [MUTED, B, D, A, C]):
        d.add_trace(go.Scatter(x=[pol[k]["recs_flagged_count"]], y=[pol[k]["book_expected_profit"]], mode="markers",
                               marker=dict(size=12, color=col), name=POLICY_LABEL[k],
                               hovertemplate=f"{POLICY_LABEL[k]}<br>limited recreational: %{{x}}<br>expected profit: $%{{y:,.0f}}<extra></extra>"), 2, 2)
    d.update_xaxes(type="log", title_text="bets observed", row=2, col=1)
    d.update_xaxes(title_text="predicted home-win probability", row=1, col=1)
    d.update_yaxes(title_text="actual home-win rate", row=1, col=1)
    d.update_xaxes(title_text="recreational customers limited", range=[-60, 1400], row=2, col=2)
    d.update_yaxes(title_text="book expected profit ($)", row=2, col=2)
    d.update_layout(height=820, template="plotly_white", title="Sportsbook Risk Lab — real NFL lines, simulated bettors", showlegend=True)
    d.write_html(RES / "dashboard.html", include_plotlyjs=True)  # self-contained, works offline
    print("report written")


if __name__ == "__main__":
    main()
