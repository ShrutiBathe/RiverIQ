"""
models.py
Machine learning model definitions, training, cross-validation, and evaluation
for Bhima River water quality reconstruction.

Models:
  - Random Forest (RF)
  - Support Vector Regression (SVR)
  - XGBoost (XGB)
  - Artificial Neural Network (ANN)
  - Gaussian Process (GP)
"""

import numpy as np
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler
import xgboost as xgb

# ─── Model Catalogue ─────────────────────────────────────────────────────────
def get_models():
    return {
        'RF': RandomForestRegressor(
            n_estimators=200, max_depth=10, min_samples_split=5,
            random_state=42, n_jobs=-1
        ),
        'SVR': SVR(
            kernel='rbf', C=10, epsilon=0.1, gamma='scale'
        ),
        'XGB': xgb.XGBRegressor(
            n_estimators=200, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            random_state=42, verbosity=0
        ),
        'ANN': MLPRegressor(
            hidden_layer_sizes=(128, 64, 32), activation='relu',
            solver='adam', max_iter=1000, random_state=42,
            early_stopping=True, validation_fraction=0.1, n_iter_no_change=20
        ),
        'GP': GaussianProcessRegressor(
            kernel=ConstantKernel(1.0) * RBF(1.0) + WhiteKernel(0.1),
            n_restarts_optimizer=3, random_state=42
        ),
    }


def evaluate_metrics(y_true, y_pred):
    """Return MAE, RMSE, R² for a prediction array."""
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2   = r2_score(y_true, y_pred)
    return {'MAE': mae, 'RMSE': rmse, 'R2': r2}


def cross_validate_all(X, y, n_splits=5):
    """
    Run K-Fold cross-validation for all models on a single target parameter.

    Returns:
        dict: {model_name: {MAE, RMSE, R2}} averaged over folds
    """
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    models = get_models()
    results = {name: {'MAE': [], 'RMSE': [], 'R2': []} for name in models}

    for train_idx, val_idx in kf.split(X):
        Xtr, Xval = X[train_idx], X[val_idx]
        ytr, yval = y[train_idx], y[val_idx]

        # Scale per fold to prevent data leakage
        sc = MinMaxScaler()
        Xtr_sc  = sc.fit_transform(Xtr)
        Xval_sc = sc.transform(Xval)

        # Skip GP for large datasets (slow)
        models_to_run = {k: v for k, v in models.items()
                         if k != 'GP' or len(Xtr) < 300}

        for name, mdl in models_to_run.items():
            m = type(mdl)(**mdl.get_params())
            m.fit(Xtr_sc, ytr)
            pred = m.predict(Xval_sc)
            metrics = evaluate_metrics(yval, pred)
            for metric, val in metrics.items():
                results[name][metric].append(val)

    # Average over folds
    averaged = {}
    for name, metric_dict in results.items():
        if metric_dict['MAE']:
            averaged[name] = {k: float(np.mean(v)) for k, v in metric_dict.items()}
    return averaged


def train_best_model(X, y, best_model_name):
    """
    Train the best model on the full dataset.

    Returns:
        (fitted_model, fitted_scaler)
    """
    models = get_models()
    mdl = models[best_model_name]
    sc  = MinMaxScaler()
    X_sc = sc.fit_transform(X)
    mdl.fit(X_sc, y)
    return mdl, sc


def predict_missing(model, scaler, X_missing):
    """Predict and clip negative values."""
    X_sc = scaler.transform(X_missing)
    preds = model.predict(X_sc)
    return np.clip(preds, 0, None)


if __name__ == '__main__':
    import sys, os
    sys.path.insert(0, os.path.dirname(__file__))
    from data_loader import load_all, PARAMS
    from preprocessing import add_features

    df = add_features(load_all())
    FEAT_COLS = ['Station_Code', 'Year', 'Month_Num', 'Month_Sin', 'Month_Cos']

    param = 'DO'
    sub = df.dropna(subset=[param])
    X = sub[FEAT_COLS].fillna(sub[FEAT_COLS].median()).values
    y = sub[param].values

    print(f"Cross-validating on {param} (n={len(y)})...")
    cv = cross_validate_all(X, y)
    for name, metrics in cv.items():
        print(f"  {name:4s}  MAE={metrics['MAE']:.3f}  RMSE={metrics['RMSE']:.3f}  R²={metrics['R2']:.3f}")
