"""
wqi_calculator.py
Water Quality Index (WQI) calculation using weighted arithmetic method.
Based on Bureau of Indian Standards (BIS) / WHO standards.

WQI = Σ(Wi × qi) / Σ(Wi)
where:
  Wi = relative weight of ith parameter
  qi = quality rating of ith parameter = 100 × (Vi - Vio) / (Si - Vio)
"""

import numpy as np
import pandas as pd

# BIS/WHO Standards for each parameter
STANDARDS = {
    'pH':            {'ideal': 7.0,  'permissible': 8.5,  'weight': 0.22},
    'DO':            {'ideal': 14.6, 'permissible': 5.0,  'weight': 0.19},
    'BOD':           {'ideal': 0.0,  'permissible': 5.0,  'weight': 0.17},
    'COD':           {'ideal': 0.0,  'permissible': 250.0,'weight': 0.11},
    'Nitrate':       {'ideal': 0.0,  'permissible': 45.0, 'weight': 0.15},
    'Fecal_Coliform':{'ideal': 0.0,  'permissible': 500.0,'weight': 0.16},
}

WQI_CATEGORIES = [
    (0,   25,  'Excellent',    '#1B5E20'),
    (25,  50,  'Good',         '#4CAF50'),
    (50,  75,  'Poor',         '#FFC107'),
    (75,  100, 'Very Poor',    '#FF5722'),
    (100, 999, 'Unsuitable',   '#B71C1C'),
]


def compute_wqi(row: pd.Series) -> float:
    """
    Compute WQI for a single row.
    Returns float WQI or NaN if insufficient data.
    """
    sum_wi_qi = 0.0
    sum_wi    = 0.0

    for param, info in STANDARDS.items():
        val = row.get(param, np.nan)
        if pd.isna(val):
            continue
        vi  = float(val)
        vio = info['ideal']
        si  = info['permissible']
        wi  = info['weight']

        if si == vio:
            continue
        qi = 100.0 * (vi - vio) / (si - vio)
        qi = max(0.0, qi)  # floor at 0

        sum_wi_qi += wi * qi
        sum_wi    += wi

    if sum_wi == 0:
        return np.nan
    return round(sum_wi_qi / sum_wi, 2)


def categorise_wqi(wqi_val: float) -> tuple:
    """Return (category_label, color_hex) for a WQI value."""
    if pd.isna(wqi_val):
        return ('Unknown', '#9E9E9E')
    for lo, hi, label, color in WQI_CATEGORIES:
        if lo <= wqi_val < hi:
            return (label, color)
    return ('Unsuitable', '#B71C1C')


def compute_wqi_column(df: pd.DataFrame) -> pd.Series:
    """Compute WQI for every row in a DataFrame."""
    return df.apply(compute_wqi, axis=1)


if __name__ == '__main__':
    import sys, os
    sys.path.insert(0, os.path.dirname(__file__))
    from data_loader import load_all
    df = load_all()
    df['WQI_calc'] = compute_wqi_column(df)
    print("WQI distribution:")
    print(df['WQI_calc'].describe())
    df['WQI_category'] = df['WQI_calc'].apply(lambda v: categorise_wqi(v)[0])
    print(df['WQI_category'].value_counts())
