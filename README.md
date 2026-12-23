# NFL Game Predictor

**My first machine learning project, and the one that taught me what data leakage is.**

![Accuracy with and without the leak, compared with picking the home team](assets/leakage.png)

Give it two teams and it estimates each one's chance of winning, using logistic regression on 2025 scores.

## Results

| Method | Test accuracy |
|---|---|
| First version: team averages from all games | 71% |
| Fixed version: team averages from training games only | **61%** |
| Always pick the home team | 53% |

These are averages over 200 random splits of 285 games. The script uses one split of 57 games, where the fixed version gets 59.6% and always picking the home team gets 56.1%.

**What went wrong:** the first version calculated each team's average score from the whole season, including the games it was later tested on, so the model got a peek at the answers. The script now splits the games first. `evaluation/check_leakage.py` reproduces the comparison.

## How it works

For each game the model sees five numbers: the home team's points scored, points allowed and win rate at home, and the away team's points scored and allowed on the road.

## Limitations

- Random splits mix early and late games. A better test would only predict future weeks.
- It ignores injuries, quarterbacks and rest days.
- One season is a small sample.

## Run it

```bash
git clone https://github.com/sankalp-nagineni/nfl_prediction_maker.git
cd nfl_prediction_maker
pip install pandas scikit-learn
python simple_nfl_predictor.py
python evaluation/check_leakage.py
```

To try another matchup, add a line like `predict_winner('BUF', 'MIA')` to the end of the script. The home team goes first.
