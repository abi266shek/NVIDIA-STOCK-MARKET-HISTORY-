from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
import numpy as np
import pandas as pd

from config import settings

def train_baseline(feature_frame):
    X = feature_frame.drop(columns=["close", "target_next_close"])
    y = feature_frame["target_next_close"]
    split = int(len(feature_frame) * (1 - settings.TEST_FRACTION))
    if split < 30 or len(feature_frame) - split < 5:
        raise ValueError("Not enough rows to train and evaluate. Download more historical data.")
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestRegressor(
            n_estimators=settings.N_ESTIMATORS, random_state=settings.SEED,
            min_samples_leaf=settings.MIN_SAMPLES_LEAF, n_jobs=-1,
        )
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    metrics = {
        "MAE": float(mean_absolute_error(y_test, pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_test, pred))),
        "R2": float(r2_score(y_test, pred))
    }
    results = pd.DataFrame({"actual_next_close": y_test, "predicted_next_close": pred}, index=y_test.index)
    return model, metrics, results
