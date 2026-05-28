"""
preprocessing.py
Data cleaning, feature engineering, and normalization for Bhima River MPCB dataset.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

PARAMS = ['pH', 'DO', 'BOD', 'COD', 'Nitrate', 'Fecal_Coliform', 'WQI']

# WHO / BIS acceptable limits for water quality parameters
STANDARDS = {
    'pH':            (6.5, 8.5),
    'DO':            (5.0, None),   # min 5 mg/l
    'BOD':           (None, 3.0),   # max 3 mg/l (Class B)
    'COD':           (None, 250.0),
    'Nitrate':       (None, 10.0),  # mg/l (drinking)
    'Fecal_Coliform':(None, 500.0), # MPN/100ml
    'WQI':           (None, 100.0),
}

def clean_value(v):
    """Convert raw cell value to float or NaN."""
    if v is None:
        return np.nan
    sv = str(v).strip()
    if sv in ['nan', 'N.A.', 'BDL', '-', 'N.A', 'na', 'NA', '', 'ND']:
        return np.nan
    try:
        return float(sv)
    except ValueError:
        return np.nan


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add engineered features: cyclical month encoding, station code, lag features."""
    df = df.copy()
    # Cyclical month
    df['Month_Sin'] = np.sin(2 * np.pi * df['Month_Num'] / 12)
    df['Month_Cos'] = np.cos(2 * np.pi * df['Month_Num'] / 12)
    # Season
    df['Season'] = df['Month_Num'].map(
        lambda m: 0 if m in [12,1,2] else 1 if m in [3,4,5] else 2 if m in [6,7,8] else 3
    )
    # Station numeric
    df['Station_Code'] = df['Station'].astype(int) - 1188
    return df


def scale_features(X_train: np.ndarray, X_test: np.ndarray = None):
    """Fit MinMaxScaler on train, optionally transform test set."""
    scaler = MinMaxScaler()
    X_train_sc = scaler.fit_transform(X_train)
    if X_test is not None:
        X_test_sc = scaler.transform(X_test)
        return X_train_sc, X_test_sc, scaler
    return X_train_sc, scaler


def missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Return a summary DataFrame of missing value counts and percentages."""
    total = len(df)
    miss_count = df[PARAMS].isnull().sum()
    miss_pct   = (miss_count / total * 100).round(2)
    return pd.DataFrame({
        'Parameter': PARAMS,
        'Missing Count': miss_count.values,
        'Missing %': miss_pct.values,
        'Available': (total - miss_count).values
    })


def flag_exceedances(df: pd.DataFrame) -> pd.DataFrame:
    """Add boolean flag columns for each parameter exceeding standards."""
    df = df.copy()
    for param, (lo, hi) in STANDARDS.items():
        if param not in df.columns:
            continue
        flag = pd.Series(False, index=df.index)
        if lo is not None:
            flag = flag | (df[param] < lo)
        if hi is not None:
            flag = flag | (df[param] > hi)
        df[f'{param}_exceed'] = flag
    return df


if __name__ == '__main__':
    from data_loader import load_all
    df = load_all()
    df = add_features(df)
    print(missing_summary(df).to_string(index=False))
    df_flagged = flag_exceedances(df)
    exceed_cols = [c for c in df_flagged.columns if c.endswith('_exceed')]
    print("\nExceedance counts:")
    print(df_flagged[exceed_cols].sum())
