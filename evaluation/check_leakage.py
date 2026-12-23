"""How much does the season-average leak inflate accuracy?

Compares team averages built from every game (what the first version of
simple_nfl_predictor.py did) with averages built from training games only
(what it does now), over 200 random splits.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

CSV = Path(__file__).resolve().parent.parent / "nfl_games.csv"
FEATURES = ["home_for", "home_against", "home_win_rate", "away_for", "away_against"]


def add_features(games, history):
    """Attach team averages computed from `history` to each row of `games`."""
    home = history.groupby("home_team").agg(
        home_for=("home_score", "mean"), home_against=("away_score", "mean"),
        home_win_rate=("home_won", "mean"))
    away = history.groupby("away_team").agg(
        away_for=("away_score", "mean"), away_against=("home_score", "mean"))
    out = games.join(home, on="home_team").join(away, on="away_team")
    return out


games = pd.read_csv(CSV)
games = games[(games["season"] == 2025) & games["home_score"].notna()].copy()
games["home_won"] = (games["home_score"] > games["away_score"]).astype(int)

leaky, clean, home = [], [], []
for seed in range(200):
    train, test = train_test_split(games, test_size=0.2, random_state=seed)
    for history, scores in ((games, leaky), (train, clean)):
        tr, te = add_features(train, history), add_features(test, history)
        te = te.fillna(tr[FEATURES].mean())
        model = LogisticRegression(max_iter=5000).fit(tr[FEATURES], tr["home_won"])
        scores.append(model.score(te[FEATURES], te["home_won"]))
    home.append(test["home_won"].mean())

print(f"{len(games)} games, 200 random splits")
for name, s in (("Averages from all games (leaky)", leaky),
                ("Averages from training games only", clean),
                ("Always pick the home team", home)):
    print(f"{name:36s} {np.mean(s):.1%}  (sd {np.std(s):.1%})")
