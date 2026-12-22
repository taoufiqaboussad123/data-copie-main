"""Train and compare median-regression models with out-of-fold MAE."""
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.model_selection import KFold

from pathlib import Path
import joblib

from kit.data import TARGET, load_test, load_train


def features(frame):
    x = frame.drop(columns=["id", TARGET], errors="ignore").copy()
    for col in x.select_dtypes(include=["object", "string"]):
        if "date" in col:
            dates = pd.to_datetime(x[col], errors="coerce")
            if dates.notna().any():
                x[col + "_month"] = dates.dt.month
                x[col + "_weekday"] = dates.dt.dayofweek
                x[col] = (dates - pd.Timestamp("2000-01-01")).dt.days
                continue
        x[col] = x[col].astype("category")
    x["missing_count"] = x.isna().sum(axis=1)
    return x


def main():
    train, test = load_train(), load_test()
    x = features(pd.concat([train, test], ignore_index=True))
    y = train[TARGET].to_numpy()
    splits = list(KFold(5, shuffle=True, random_state=42).split(y))
    best_score = float("inf")
    candidates = [(7, 350), (11, 500), (15, 350), (15, 650), (23, 650), (31, 650)]
    for leaves, rounds in candidates:
        oof = np.empty(len(y))
        predictions = []
        for fit, valid in splits:
            model = LGBMRegressor(objective="regression_l1", num_leaves=leaves,
                                  n_estimators=rounds, learning_rate=0.035,
                                  verbosity=-1, n_jobs=4, random_state=42)
            model.fit(x.iloc[fit], y[fit])
            oof[valid] = model.predict(x.iloc[valid])
            predictions.append(model.predict(x.iloc[len(y):]))
        score = np.abs(y - oof).mean()
        print(f"{leaves} leaves, {rounds} rounds: MAE {score:.4f}", flush=True)
        if score < best_score:
            best_score = score
            best_config = (leaves, rounds)

    leaves, rounds = best_config
    final_model = LGBMRegressor(objective="regression_l1", num_leaves=leaves,
                                n_estimators=rounds, learning_rate=0.035,
                                verbosity=-1, n_jobs=4, random_state=42)
    final_model.fit(x.iloc[:len(y)], y)
    model_path = Path("models") / "lgbm_mae.joblib"
    model_path.parent.mkdir(exist_ok=True)
    joblib.dump({"model": final_model, "features": list(x.columns),
                 "categorical_features": list(x.select_dtypes(include="category").columns),
                 "num_leaves": leaves, "n_estimators": rounds,
                 "cv_mae": best_score}, model_path)
    print(f"Best CV MAE: {best_score:.4f}; trained model saved to {model_path}")


if __name__ == "__main__":
    main()
