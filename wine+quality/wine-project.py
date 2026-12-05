"""this compares two regressors on the UCI White Wine Quality dataset"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Path to winequality-white.csv")
    parser.add_argument("--output", type=Path, default=Path.cwd())
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    wine = pd.read_csv(args.csv, sep=";")
    X = wine.drop(columns="quality")
    y = wine["quality"]

    # identical measurements stay together in the test split and validation fold
    groups = pd.util.hash_pandas_object(X, index=False)
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train, test = next(split.split(X, y, groups=groups))
    X_train, X_test = X.iloc[train], X.iloc[test]
    y_train, y_test = y.iloc[train], y.iloc[test]

    print(f"Dataset: {len(wine):,} rows, {len(wine.columns)} columns")
    print(f"Missing values: {wine.isna().sum().sum()}")
    print(f"Training rows: {len(train):,} | Test rows: {len(test):,}")

    counts = y_train.value_counts().sort_index()
    print("\nTraining quality score counts:")
    print(counts.to_string())
    fig, ax = plt.subplots()
    ax.bar(counts.index, counts.values)
    ax.set(xlabel="Quality score", ylabel="Number of wines",
           title="White wine quality scores in the training set", xticks=counts.index)
    fig.tight_layout()
    fig.savefig(args.output / "quality_distribution.png", dpi=150)
    plt.close(fig)

    models = {
        "Linear regression": LinearRegression(),
        "Random forest": RandomForestRegressor(
            n_estimators=100, min_samples_leaf=2, random_state=42
        ),
    }
    results = []
    for name, model in models.items():
        scores = cross_val_score(
            model, X_train, y_train, groups=groups.iloc[train],
            cv=GroupKFold(n_splits=5), scoring="neg_mean_absolute_error",
        )
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        results.append({
            "Model": name,
            "Training MAE": mean_absolute_error(y_train, model.predict(X_train)),
            "Validation MAE": -scores.mean(),
            "Test MAE": mean_absolute_error(y_test, predictions),
            "Test RMSE": mean_squared_error(y_test, predictions) ** 0.5,
            "Test R²": r2_score(y_test, predictions),
        })

    comparison = pd.DataFrame(results).set_index("Model")
    print("\nModel comparison")
    print(comparison.round(3).to_string())
    comparison.to_csv(args.output / "model_results.csv")

    ax = comparison[["Test MAE", "Test RMSE"]].plot.bar(rot=0)
    ax.set(title="Prediction errors on the held-out test set",
           ylabel="Error in quality score points", xlabel="")
    ax.figure.tight_layout()
    ax.figure.savefig(args.output / "model_comparison.png", dpi=150)
    plt.close(ax.figure)


if __name__ == "__main__":
    main()
