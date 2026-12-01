# DCS 211 Final Project - NBA Shot Success
# David Samborik
# Data: NBA Shot Logs, 2014-15 season (Kaggle)

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy import stats

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline

FEATURES = ["SHOT_DIST", "CLOSE_DEF_DIST", "SHOT_CLOCK", "DRIBBLES", "TOUCH_TIME",
            "PTS_TYPE", "PERIOD", "SHOT_NUMBER", "HOME"]

def exploreData(df: pd.DataFrame) -> None:
    """Print basic facts about the data."""
    print("Rows and columns:", df.shape)
    print(df.dtypes)
    print("Missing values:")
    print(df.isna().sum())
    print("Duplicate rows:", df.duplicated().sum())

    # FGM is 1 for a make and 0 for a miss, so the average is the make rate
    print("Make rate:", round(df["FGM"].mean() * 100, 1), "%")
    print("Median shot distance:", np.median(df["SHOT_DIST"]), "ft")
    print(df[["SHOT_DIST", "CLOSE_DEF_DIST", "SHOT_CLOCK", "DRIBBLES", "TOUCH_TIME"]].describe())


def cleanData(df: pd.DataFrame) -> pd.DataFrame:
    """Remove bad rows and columns we can't use."""
    # drop shots with no shot clock
    df = df.dropna(subset=["SHOT_CLOCK"])

    # drop impossible touch times (zero or negative)
    df = df[df["TOUCH_TIME"] > 0]

    # drop shots where the 2 or 3 label doesn't match the distance
    # (the 3-point line is 22 to 23.75 ft from the basket)
    df = df[~((df["PTS_TYPE"] == 3) & (df["SHOT_DIST"] < 22))]
    df = df[~((df["PTS_TYPE"] == 2) & (df["SHOT_DIST"] > 23.75))]

    # drop duplicates
    df = df.drop_duplicates()

    # drop columns only known after the shot/game (data leakage) and ID columns
    df = df.drop(columns=["PTS", "W", "FINAL_MARGIN", "SHOT_RESULT", "GAME_ID",
                          "MATCHUP", "CLOSEST_DEFENDER_PLAYER_ID", "player_id"])

    print("Rows after cleaning:", len(df))
    return df


def plotDistance(df: pd.DataFrame) -> None:
    """Chart 1: make rate by shot distance."""
    shots = df[df["SHOT_DIST"] <= 30]
    makeRate = shots.groupby(shots["SHOT_DIST"].round())["FGM"].mean() * 100

    plt.figure()
    plt.plot(makeRate.index, makeRate.values, marker="o")
    plt.title("Make Rate by Shot Distance")
    plt.xlabel("Shot distance (ft)")
    plt.ylabel("Make rate (%)")
    plt.savefig("figures/1_distance.png")
    plt.close()


def plotDefenderHeatmap(df: pd.DataFrame) -> None:
    """Chart 2: make rate by shot distance and defender distance."""
    df = df.copy()
    df["Shot distance"] = pd.cut(df["SHOT_DIST"], bins=[0, 5, 10, 16, 22, 30])
    df["Defender distance"] = pd.cut(df["CLOSE_DEF_DIST"], bins=[0, 2, 4, 6, 100])

    table = df.pivot_table(index="Shot distance", columns="Defender distance",
                           values="FGM", aggfunc="mean", observed=True) * 100

    plt.figure()
    sns.heatmap(table, annot=True, fmt=".0f", cmap="Blues")
    plt.title("Make Rate (%) by Shot Distance and Defender Distance (ft)")
    plt.tight_layout()
    plt.savefig("figures/2_defender_heatmap.png")
    plt.close()


def plotShotClock(df: pd.DataFrame) -> None:
    """Chart 3: make rate by seconds left on the shot clock."""
    makeRate = df.groupby(df["SHOT_CLOCK"].round())["FGM"].mean() * 100

    plt.figure()
    plt.plot(makeRate.index, makeRate.values, marker="o")
    plt.title("Make Rate by Shot Clock")
    plt.xlabel("Seconds left on the shot clock")
    plt.ylabel("Make rate (%)")
    plt.savefig("figures/3_shot_clock.png")
    plt.close()

def plotShotType(df: pd.DataFrame) -> None:
    """Chart 4: make rate for 2-pointers vs 3-pointers."""
    makeRate = df.groupby("PTS_TYPE")["FGM"].mean() * 100

    plt.figure()
    plt.bar(["2-pointers", "3-pointers"], makeRate.values)
    plt.title("Make Rate: 2-Pointers vs 3-Pointers")
    plt.xlabel("Shot type")
    plt.ylabel("Make rate (%)")
    plt.savefig("figures/4_shot_type.png")
    plt.close()


def plotDribbles(df: pd.DataFrame) -> None:
    """Chart 5: make rate by number of dribbles before the shot."""
    df = df.copy()
    df["Dribble group"] = pd.cut(df["DRIBBLES"], bins=[-1, 0, 2, 100],
                                 labels=["0 (catch and shoot)", "1-2", "3+"])
    makeRate = df.groupby("Dribble group", observed=True)["FGM"].mean() * 100

    plt.figure()
    plt.bar(makeRate.index.astype(str), makeRate.values)
    plt.title("Make Rate by Dribbles Before the Shot")
    plt.xlabel("Dribbles")
    plt.ylabel("Make rate (%)")
    plt.savefig("figures/5_dribbles.png")
    plt.close()

def printResult(pValue: float) -> None:
    """Print the p-value and whether we reject the null hypothesis."""
    if pValue < 0.001:
        print("   p-value: less than 0.001")
    else:
        print("   p-value:", round(pValue, 4))

    if pValue < 0.05:
        print("   Result: reject H0")
    else:
        print("   Result: fail to reject H0")


def runHypothesisTests(df: pd.DataFrame) -> None:
    """Run the three hypothesis tests at a 0.05 significance level."""
    print()
    print("===== HYPOTHESIS TESTS (alpha = 0.05) =====")

    # Test 1: Welch's t-test - is defender distance different for made vs missed shots?
    print("Test 1: Defender distance, made vs missed shots (Welch's t-test)")
    made = df[df["FGM"] == 1]["CLOSE_DEF_DIST"]
    missed = df[df["FGM"] == 0]["CLOSE_DEF_DIST"]
    print("   Avg defender distance on makes:", round(made.mean(), 2), "ft")
    print("   Avg defender distance on misses:", round(missed.mean(), 2), "ft")
    tStat, pValue = stats.ttest_ind(made, missed, equal_var=False)
    printResult(pValue)

    # Test 1 again, but inside each shot-distance range
    # (defenders play tight near the rim, where shots go in most, which hides the effect)
    print("Test 1 repeated within each shot-distance range:")
    ranges = [(0, 5), (5, 10), (10, 16), (16, 22), (22, 30)]
    for low, high in ranges:
        shots = df[(df["SHOT_DIST"] > low) & (df["SHOT_DIST"] <= high)]
        made = shots[shots["FGM"] == 1]["CLOSE_DEF_DIST"]
        missed = shots[shots["FGM"] == 0]["CLOSE_DEF_DIST"]
        tStat, pValue = stats.ttest_ind(made, missed, equal_var=False)
        print(" ", low, "to", high, "ft: makes", round(made.mean(), 2),
              "ft vs misses", round(missed.mean(), 2), "ft")
        printResult(pValue)

    # Test 2: chi-square - are dribbles and shot result related?
    print("Test 2: Dribbles (0, 1-2, 3+) vs shot result (chi-square)")
    dribbleGroup = pd.cut(df["DRIBBLES"], bins=[-1, 0, 2, 100], labels=["0", "1-2", "3+"])
    table = pd.crosstab(dribbleGroup, df["FGM"])
    chi2, pValue, dof, expected = stats.chi2_contingency(table)
    printResult(pValue)

    # Test 3: chi-square - do home and away teams shoot differently?
    print("Test 3: Home vs away vs shot result (chi-square)")
    table = pd.crosstab(df["LOCATION"], df["FGM"])
    chi2, pValue, dof, expected = stats.chi2_contingency(table)
    print("   Home make rate:", round(df[df["LOCATION"] == "H"]["FGM"].mean() * 100, 1), "%")
    print("   Away make rate:", round(df[df["LOCATION"] == "A"]["FGM"].mean() * 100, 1), "%")
    printResult(pValue)

def buildModels(df: pd.DataFrame) -> None:
    """Train and test a logistic regression and a decision tree to predict makes."""
    print()
    print("===== MACHINE LEARNING =====")
    df = df.copy()

    # turn LOCATION (H or A) into a number: 1 = home, 0 = away
    df["HOME"] = (df["LOCATION"] == "H").astype(int)

    X = df[FEATURES]      # features (inputs)
    y = df["FGM"]         # target: 1 = made, 0 = missed

    # 80/20 train/test split (stratify keeps the same make rate in both sets)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,
                                                        random_state=42, stratify=y)

    # scale the features - fit the scaler on training data ONLY (no data leakage)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # baseline: always guessing "miss" would be right this often
    print("Baseline accuracy (always guess miss):", round((1 - y_test.mean()) * 100, 1), "%")

    models = {"Logistic Regression": LogisticRegression(max_iter=1000),
              "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=42)}

    for name, model in models.items():
        model.fit(X_train, y_train)          # train on the training set
        predictions = model.predict(X_test)  # predict on the test set

        print()
        print(name)
        print("Accuracy:", round(accuracy_score(y_test, predictions) * 100, 1), "%")
        print(classification_report(y_test, predictions, target_names=["Missed", "Made"]))

        # confusion matrix chart
        matrix = confusion_matrix(y_test, predictions)
        plt.figure()
        sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues",
                    xticklabels=["Missed", "Made"], yticklabels=["Missed", "Made"])
        plt.title("Confusion Matrix: " + name)
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        fileName = name.lower().replace(" ", "_")
        plt.savefig("figures/6_confusion_" + fileName + ".png")
        plt.close()

    # which features matter most? (logistic regression coefficients)
    print("Logistic regression coefficients (bigger = stronger effect):")
    coefficients = models["Logistic Regression"].coef_[0]
    for feature, coef in zip(FEATURES, coefficients):
        print("  ", feature, round(coef, 3))

def shootingOverExpected(df: pd.DataFrame) -> None:
    """Compare each player's actual FG% to the FG% the model expected from their shots."""
    print()
    print("===== SHOOTING OVER EXPECTED =====")
    df = df.copy()
    df["HOME"] = (df["LOCATION"] == "H").astype(int)

    # predict each shot's make chance with a model that never saw that shot
    # (5-fold cross validation, scaler included, so there is no data leakage)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    df["EXPECTED"] = cross_val_predict(model, df[FEATURES], df["FGM"],
                                       cv=5, method="predict_proba")[:, 1]

    # for each player: number of shots, actual FG%, expected FG%
    players = df.groupby("player_name").agg(shots=("FGM", "count"),
                                            actual=("FGM", "mean"),
                                            expected=("EXPECTED", "mean"))
    players = players[players["shots"] >= 300]    # only players with enough shots
    players["over_expected"] = (players["actual"] - players["expected"]) * 100
    players = players.sort_values("over_expected", ascending=False)

    print("Players with 300+ shots:", len(players))
    print("Top 10 (beat their expected FG% by the most):")
    print(players.head(10).round(3))
    print("Bottom 10:")
    print(players.tail(10).round(3))

    # chart: top 10 and bottom 10
    best = players.head(10)
    worst = players.tail(10)
    both = pd.concat([best, worst])
    colors = ["green"] * 10 + ["red"] * 10

    plt.figure(figsize=(8, 7))
    plt.barh(both.index, both["over_expected"], color=colors)
    plt.gca().invert_yaxis()
    plt.title("Shooting Over Expected (Top 10 and Bottom 10, 300+ shots)")
    plt.xlabel("Actual FG% minus expected FG% (percentage points)")
    plt.tight_layout()
    plt.savefig("figures/7_shooting_over_expected.png")
    plt.close()

def main():
    df = pd.read_csv("shot_logs.csv")
    exploreData(df)

    clean = cleanData(df)
    clean.to_csv("shot_logs_clean.csv", index=False)

    os.makedirs("figures", exist_ok=True)
    plotDistance(clean)
    plotDefenderHeatmap(clean)
    plotShotClock(clean)
    plotShotType(clean)
    plotDribbles(clean)
    runHypothesisTests(clean)
    buildModels(clean)
    shootingOverExpected(clean)
    print("Done! Charts are in the figures folder.")


if __name__ == "__main__":
    main()
