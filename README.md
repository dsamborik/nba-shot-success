[README.md](https://github.com/user-attachments/files/35651121/README.md)
# What Makes an NBA Shot Go In?

**DCS 211 Final Project — David Samborik**

Raw field-goal percentage mixes two things: how good a shooter is and how hard their shots are. This project uses 2014–15 NBA player-tracking data to find which shot conditions affect whether a shot goes in, builds a model that predicts each shot's chance of going in, and uses that model to rank players by how much they beat their expected field-goal percentage.

## Data

NBA Shot Logs, 2014–15 regular season (128,069 shots, 21 columns), from Kaggle:
https://www.kaggle.com/datasets/dansbecker/nba-shot-logs

- `shot_logs.csv` — original data
- `shot_logs_clean.csv` — cleaned data (118,167 shots), created by the script

## What the script does

`nba_shots.py` runs the whole project from start to finish:

1. **Explore** — prints the size, column types, missing values, duplicates, make rate, and summary statistics.
2. **Clean** — drops shots with a missing shot clock, impossible touch times (zero or negative), and 2/3-point labels that don't match shot distance; drops columns that would leak the answer (`PTS`, `W`, `FINAL_MARGIN`) and ID columns.
3. **Visualize** — saves charts to the `figures` folder.
4. **Hypothesis tests** (α = 0.05) — Welch's t-test on defender distance, chi-square tests on dribbles and home/away.
5. **Machine learning** — logistic regression and a decision tree with an 80/20 stratified split; the scaler is fit on training data only.
6. **Shooting over expected** — each player's actual FG% minus the FG% the model expected from their shots (players with 300+ shots; predictions come from 5-fold cross-validation).

## Charts

| File | Shows |
| --- | --- |
| `1_distance.png` | Make rate by shot distance |
| `2_defender_heatmap.png` | Make rate by shot distance and defender distance |
| `3_shot_clock.png` | Make rate by time left on the shot clock |
| `4_shot_type.png` | Make rate for 2-pointers vs 3-pointers |
| `5_dribbles.png` | Make rate by dribbles before the shot |
| `6_confusion_logistic_regression.png`, `6_confusion_decision_tree.png` | Model confusion matrices |
| `7_shooting_over_expected.png` | Top 10 and bottom 10 players vs expected FG% |

## How to run

1. Install Python 3 and the libraries:
   ```
   python3 -m pip install -r requirements.txt
   ```
2. Put `shot_logs.csv` in the same folder as `nba_shots.py`.
3. From that folder, run:
   ```
   python3 nba_shots.py
   ```

Results print in the terminal; charts are saved to `figures/` and the cleaned data to `shot_logs_clean.csv`. The first run can take a minute or two while matplotlib builds its font cache.

## Main results

- 45.7% of shots were made (49.1% of 2-pointers, 36.1% of 3-pointers).
- Within every shot-distance range, made shots had more space from the closest defender (p < 0.001). Across all shots combined the difference disappears (p = 0.42), because defenders guard tightest near the rim, where shots go in most.
- Logistic regression: 60.2% accuracy; decision tree: 61.5%; baseline (always guess "miss"): 54.3%.
- Biggest effects: shot distance, then closest-defender distance, then touch time.

*For educational purposes. Results show association, not causation.*
