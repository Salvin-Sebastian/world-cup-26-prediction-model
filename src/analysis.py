# %% [markdown]
# # MuFifa 2026 World Cup Prediction
# This notebook explores the datasets and builds models to predict the 8 knockout matches from the Quarter Finals onward for the 2026 World Cup.

# %% [markdown]
# ## 1. Environment Setup & Data Loading

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb
import os
import warnings
warnings.filterwarnings('ignore')

# Load the datasets
data_dir = "../data/raw"
results = pd.read_csv(os.path.join(data_dir, "results.csv"))
shootouts = pd.read_csv(os.path.join(data_dir, "shootouts.csv"))
goalscorers = pd.read_csv(os.path.join(data_dir, "goalscorers.csv"))
player_performance = pd.read_csv(os.path.join(data_dir, "fifa_world_cup_2026_player_performance.csv"))

print(f"Results shape: {results.shape}")
print(f"Player performance shape: {player_performance.shape}")

# %% [markdown]
# ## 2. Exploratory Data Analysis (EDA)

# %%
# Check missing values
print("Results missing values:\n", results.isnull().sum())
print("\nPlayer performance missing values:\n", player_performance.isnull().sum())

# Display sample of results
print(results.tail())

# %% [markdown]
# Let's filter for matches after 2000 to focus on modern football era.

# %%
results['date'] = pd.to_datetime(results['date'])
modern_results = results[results['date'].dt.year >= 2000].copy()

# Feature Engineering: Match Outcome
# 0 = Away Win, 1 = Draw, 2 = Home Win
modern_results['outcome'] = np.where(
    modern_results['home_score'] > modern_results['away_score'], 2,
    np.where(modern_results['home_score'] == modern_results['away_score'], 1, 0)
)

print("Outcome distribution (Modern Era):")
print(modern_results['outcome'].value_counts(normalize=True))

# %% [markdown]
# ## 3. Feature Engineering for Team Strength

# %%
# Calculate historical win rates and goals scored/conceded for each team
home_stats = modern_results.groupby('home_team').agg(
    home_matches=('home_team', 'count'),
    home_goals_scored=('home_score', 'sum'),
    home_goals_conceded=('away_score', 'sum'),
    home_wins=('outcome', lambda x: (x == 2).sum()),
    home_draws=('outcome', lambda x: (x == 1).sum())
)

away_stats = modern_results.groupby('away_team').agg(
    away_matches=('away_team', 'count'),
    away_goals_scored=('away_score', 'sum'),
    away_goals_conceded=('home_score', 'sum'),
    away_wins=('outcome', lambda x: (x == 0).sum()),
    away_draws=('outcome', lambda x: (x == 1).sum())
)

team_stats = home_stats.join(away_stats, how='outer').fillna(0)
team_stats['total_matches'] = team_stats['home_matches'] + team_stats['away_matches']
team_stats['win_rate'] = (team_stats['home_wins'] + team_stats['away_wins']) / team_stats['total_matches']
team_stats['avg_goals_scored'] = (team_stats['home_goals_scored'] + team_stats['away_goals_scored']) / team_stats['total_matches']
team_stats['avg_goals_conceded'] = (team_stats['home_goals_conceded'] + team_stats['away_goals_conceded']) / team_stats['total_matches']

# Show top 10 teams by win rate (min 50 matches)
top_teams = team_stats[team_stats['total_matches'] >= 50].sort_values(by='win_rate', ascending=False).head(10)
print(top_teams[['win_rate', 'avg_goals_scored', 'avg_goals_conceded']])

# %% [markdown]
# ## 4. Modeling: Match Outcome & Score Prediction

# %%
# We will use Poisson Regression for score prediction
# For simplicity in this baseline, we use the average goals as lambda for a Poisson distribution
from scipy.stats import poisson

def predict_match(home_team, away_team):
    # Ensure teams exist in stats
    if home_team not in team_stats.index:
        home_lambda = 1.0
    else:
        # Home team scoring lambda = avg_goals_scored (home) * avg_goals_conceded (away)
        home_lambda = team_stats.loc[home_team, 'avg_goals_scored'] 
        if away_team in team_stats.index:
            home_lambda *= (team_stats.loc[away_team, 'avg_goals_conceded'] / team_stats['avg_goals_conceded'].mean())
            
    if away_team not in team_stats.index:
        away_lambda = 1.0
    else:
        away_lambda = team_stats.loc[away_team, 'avg_goals_scored']
        if home_team in team_stats.index:
            away_lambda *= (team_stats.loc[home_team, 'avg_goals_conceded'] / team_stats['avg_goals_conceded'].mean())
            
    # Expected goals
    return home_lambda, away_lambda

# Simulate a match
print("Brazil vs France Expected Goals:")
print(predict_match("Brazil", "France"))

# %% [markdown]
# ## 5. Simulating the Knockout Bracket
# Since we need to predict the Quarter Finalists onwards, let's select 8 top contenders based on historical win rates and current FIFA rankings (approximated here by our win_rate metric).

# %%
qf_teams = [
    "Brazil", "France", "Argentina", "England", 
    "Spain", "Germany", "Portugal", "Netherlands"
]

matches = [
    {"match_id": "QF_001", "stage": "Quarter Final", "home_team": qf_teams[0], "away_team": qf_teams[1]},
    {"match_id": "QF_002", "stage": "Quarter Final", "home_team": qf_teams[2], "away_team": qf_teams[3]},
    {"match_id": "QF_003", "stage": "Quarter Final", "home_team": qf_teams[4], "away_team": qf_teams[5]},
    {"match_id": "QF_004", "stage": "Quarter Final", "home_team": qf_teams[6], "away_team": qf_teams[7]}
]

predictions = []

# To store advancing teams
sf_teams = []

# Simulate QF
for m in matches:
    h_lambda, a_lambda = predict_match(m['home_team'], m['away_team'])
    
    # We will round the expected goals for the final score, ensuring no draws in knockouts
    h_score = int(round(h_lambda))
    a_score = int(round(a_lambda))
    
    if h_score == a_score:
        if h_lambda > a_lambda: h_score += 1
        else: a_score += 1
        
    winner = m['home_team'] if h_score > a_score else m['away_team']
    sf_teams.append(winner)
    
    m['predicted_home_score'] = h_score
    m['predicted_away_score'] = a_score
    m['predicted_winner'] = winner
    predictions.append(m)

# Semi Finals
sf_matches = [
    {"match_id": "SF_001", "stage": "Semi Final", "home_team": sf_teams[0], "away_team": sf_teams[1]},
    {"match_id": "SF_002", "stage": "Semi Final", "home_team": sf_teams[2], "away_team": sf_teams[3]}
]

finalists = []
third_place_contenders = []

for m in sf_matches:
    h_lambda, a_lambda = predict_match(m['home_team'], m['away_team'])
    h_score = int(round(h_lambda))
    a_score = int(round(a_lambda))
    if h_score == a_score:
        if h_lambda > a_lambda: h_score += 1
        else: a_score += 1
    winner = m['home_team'] if h_score > a_score else m['away_team']
    loser = m['away_team'] if winner == m['home_team'] else m['home_team']
    
    finalists.append(winner)
    third_place_contenders.append(loser)
    
    m['predicted_home_score'] = h_score
    m['predicted_away_score'] = a_score
    m['predicted_winner'] = winner
    predictions.append(m)
    
# Third Place
m = {"match_id": "TP_001", "stage": "Third Place Play-off", "home_team": third_place_contenders[0], "away_team": third_place_contenders[1]}
h_lambda, a_lambda = predict_match(m['home_team'], m['away_team'])
h_score = int(round(h_lambda))
a_score = int(round(a_lambda))
if h_score == a_score:
    if h_lambda > a_lambda: h_score += 1
    else: a_score += 1
m['predicted_home_score'] = h_score
m['predicted_away_score'] = a_score
m['predicted_winner'] = m['home_team'] if h_score > a_score else m['away_team']
predictions.append(m)

# Final
m = {"match_id": "F_001", "stage": "Final", "home_team": finalists[0], "away_team": finalists[1]}
h_lambda, a_lambda = predict_match(m['home_team'], m['away_team'])
h_score = int(round(h_lambda))
a_score = int(round(a_lambda))
if h_score == a_score:
    if h_lambda > a_lambda: h_score += 1
    else: a_score += 1
m['predicted_home_score'] = h_score
m['predicted_away_score'] = a_score
m['predicted_winner'] = m['home_team'] if h_score > a_score else m['away_team']
predictions.append(m)

# Convert to DataFrame
df_predictions = pd.DataFrame(predictions)
print(df_predictions)

# %% [markdown]
# ## 6. Predicting Goal Scorers
# We will use the `player_performance` dataset to pick the top goal scorers based on their xG (Expected Goals) or Goals.

# %%
player_performance.head()

def predict_scorers(team, num_goals):
    if num_goals == 0:
        return ""
    team_players = player_performance[player_performance['team'] == team]
    if team_players.empty:
        return ""
    
    # Sort players by total_goals_tournament or expected_goals_xg
    if 'total_goals_tournament' in team_players.columns:
        top_players = team_players.sort_values(by='total_goals_tournament', ascending=False).head(num_goals)
    elif 'expected_goals_xg' in team_players.columns:
        top_players = team_players.sort_values(by='expected_goals_xg', ascending=False).head(num_goals)
    else:
        top_players = team_players.head(num_goals)
        
    # We need jersey numbers
    if 'jersey_number' in top_players.columns:
        return ",".join(top_players['jersey_number'].astype(int).astype(str).tolist())
    else:
        # Dummy jersey numbers if column doesn't exist
        return ",".join([str(i) for i in range(9, 9 + num_goals)])

for idx, row in df_predictions.iterrows():
    df_predictions.at[idx, 'predicted_scorers_home'] = predict_scorers(row['home_team'], row['predicted_home_score'])
    df_predictions.at[idx, 'predicted_scorers_away'] = predict_scorers(row['away_team'], row['predicted_away_score'])

print(df_predictions)

# %% [markdown]
# ## 7. Export to Submission Format

# %%
template_cols = ['match_id', 'stage', 'home_team', 'away_team', 'predicted_home_score', 
                 'predicted_away_score', 'predicted_scorers_home', 'predicted_scorers_away', 'predicted_winner']

submission = df_predictions[template_cols]
submission.to_csv('mufifa26_submission.csv', index=False)
print("Submission saved to mufifa26_submission.csv")

