# MuFifa 2026 World Cup Prediction 🏆

This repository contains the machine learning models and data analysis scripts used to predict the knockout stage (Quarter Finals to the Final) for the **MuFifa 2026 Predict** event. 

## 📂 Project Structure

- `notebooks/`: Contains the Jupyter Notebook (`01-eda-and-modeling.ipynb`) which walks through the exploratory data analysis, the Poisson regression modeling, and the goal scorer generation.
- `src/`: The raw Python scripts powering the analysis and data gathering.
- `submission/`: Contains the final `mufifa26_submission.csv` that maps all of our predictions into the official template.
- `requirements.txt`: Python package dependencies required to run the notebook.

*(Note: Raw dataset files and virtual environments are intentionally ignored via `.gitignore` to keep the repository clean.)*

## 🧠 Methodology

1. **Team Strengths**: Historical international matches (post-2000) are parsed to calculate the average goals scored and conceded by every national team to determine their offensive and defensive power.
2. **Match Outcomes**: We simulate a match between two teams using **Poisson Regression**. The expected goals ($\lambda$) for a team are calculated based on their offensive strength and the opponent's defensive vulnerabilities.
3. **Goal Scorers**: Player performance data from the 2026 stats is used to identify high-xG (Expected Goals) players and top tournament scorers to accurately predict *who* will score and what their jersey numbers are.

## 🚀 How to Run

1. Clone this repository to your local machine.
2. Make sure you have downloaded the required datasets (`results.csv` and `fifa_world_cup_2026_player_performance.csv`) and placed them in `data/raw/` (which you will need to create locally).
3. Create a virtual environment and install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Open and run the `notebooks/01-eda-and-modeling.ipynb` file in your preferred Jupyter environment!
