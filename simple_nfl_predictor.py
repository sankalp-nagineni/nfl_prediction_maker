"""
Simple NFL Win Predictor - Beginner Version
Uses basic stats to predict which team will win
"""

from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

# Step 1: Load the games data
print("Loading NFL games data...")
games = pd.read_csv(Path(__file__).resolve().parent / 'nfl_games.csv')

# Filter to only 2025 season for most current predictions
games = games[games['season'] == 2025]
print("Using season: 2025 only")

# Step 2: Keep finished games and label the winner

# Filter to only games with scores (remove future games)
games = games[games['home_score'].notna()].copy()
games['home_won'] = (games['home_score'] > games['away_score']).astype(int)
print(f"Total games: {len(games)}")

# Step 3: Split first, so test games never affect the team averages
train_games, test_games = train_test_split(games, test_size=0.2, random_state=42)

# Step 4: Calculate each team's average performance from training games only
# Group by home team to get home stats
home_stats = train_games.groupby('home_team').agg({
    'home_score': 'mean',
    'away_score': 'mean', 
    'home_won': 'mean'
}).rename(columns={
    'home_score': 'avg_home_points_for',
    'away_score': 'avg_home_points_against',
    'home_won': 'home_win_rate'
})

# Group by away team to get away stats
away_stats = train_games.groupby('away_team').agg({
    'away_score': 'mean',
    'home_score': 'mean'
}).rename(columns={
    'away_score': 'avg_away_points_for',
    'home_score': 'avg_away_points_against'
})

# Combine stats
team_stats = home_stats.join(away_stats)
print(f"\nTeam stats calculated for {len(team_stats)} teams")
print(team_stats.head())

# Step 5: Turn games into features and labels
def make_features(home, away):
    """Home team's offense, defense and win rate, plus the away team's offense and defense."""
    return {
        'home_avg_points': team_stats.loc[home, 'avg_home_points_for'],
        'home_avg_allowed': team_stats.loc[home, 'avg_home_points_against'],
        'away_avg_points': team_stats.loc[away, 'avg_away_points_for'],
        'away_avg_allowed': team_stats.loc[away, 'avg_away_points_against'],
        'home_win_rate': team_stats.loc[home, 'home_win_rate'],
    }

def build_dataset(some_games):
    X = pd.DataFrame([make_features(g['home_team'], g['away_team'])
                      for _, g in some_games.iterrows()])
    return X, some_games['home_won'].reset_index(drop=True)

X_train, y_train = build_dataset(train_games)
X_test, y_test = build_dataset(test_games)

# Step 6: Train the model
model = LogisticRegression(max_iter=5000)
model.fit(X_train, y_train)

# Step 7: Check accuracy
accuracy = model.score(X_test, y_test)
print(f"\nTest accuracy: {accuracy:.1%} on {len(test_games)} games")
print(f"Always picking the home team: {y_test.mean():.1%}")

# Step 8: Show feature importance
print("\n Feature Importance:")
for feature, coef in zip(X_train.columns, model.coef_[0]):
    print(f"  {feature}: {coef:.3f}")


# Team abbreviations for reference
TEAMS = ['ARI', 'ATL', 'BAL', 'BUF', 'CAR', 'CHI', 'CIN', 'CLE', 
         'DAL', 'DEN', 'DET', 'GB', 'HOU', 'IND', 'JAX', 'KC',
         'LA', 'LAC', 'LV', 'MIA', 'MIN', 'NE', 'NO', 'NYG', 
         'NYJ', 'PHI', 'PIT', 'SEA', 'SF', 'TB', 'TEN', 'WAS']

# Step 9: Make a prediction
def predict_winner(home_team, away_team):
    """Predict who wins: home or away team"""
    home_team = home_team.upper()
    away_team = away_team.upper()
    

    features = pd.DataFrame([make_features(home_team, away_team)])

    prob = model.predict_proba(features)[0]
    home_prob = prob[1]
    away_prob = prob[0]
    
    print(f"\n {away_team} @ {home_team}")
    print(f"   {home_team}: {home_prob:.0%} chance to win")
    print(f"   {away_team}: {away_prob:.0%} chance to win")
    
    if home_prob > away_prob:
        print(f"   Predicted Winner: {home_team}")
    else:
        print(f"   Predicted Winner: {away_team}")

predict_winner('KC', 'SF')
predict_winner('PHI', 'DAL')
predict_winner('BUF', 'MIA')
predict_winner('NE', 'SEA')
predict_winner('BUF', 'NE')
