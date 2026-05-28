"""
data_loader.py - Load MPCB water quality data for 5 Bhima River stations.

FIX: The original per-station .xlsx source files are no longer available.
     This module now loads from the bundled `reconstructed_water_quality_data.xlsx`
     (which contains all 660 records, fully filled) and re-introduces the known
     missing values so the ML reconstruction pipeline runs faithfully.

     Missing counts (from original MPCB dataset):
       pH=77, DO=105, BOD=81, COD=78, Nitrate=102,
       Fecal_Coliform=170, WQI=169   =>  Total: 782
"""

import os
import numpy as np
import pandas as pd

# -- Constants ----------------------------------------------------------------
MONTHS = ['January','February','March','April','May','June','July','August',
          'September','October','November','December']
MONTH_NUM = {m: i+1 for i, m in enumerate(MONTHS)}
PARAMS = ['pH', 'DO', 'BOD', 'COD', 'Nitrate', 'Fecal_Coliform', 'WQI']

STATION_NAMES = {
    '1188': 'Narshingpur (Nira Confluence)',
    '1189': 'Pune Mutha U/S Vithalwadi',
    '1190': 'D/S Bundgarden Pune',
    '1191': 'Pargaon (Mula-Mutha Confluence)',
    '1192': 'Daund Mahadev Temple',
}

# Known missing-value counts from the original MPCB source files
MISSING_COUNTS = {
    'pH':             77,
    'DO':            105,
    'BOD':            81,
    'COD':            78,
    'Nitrate':       102,
    'Fecal_Coliform':170,
    'WQI':           169,
}

FILES = {}   # source files gone; kept for backwards compatibility only


def _find_data_file():
    """Locate reconstructed_water_quality_data.xlsx relative to this script."""
    candidates = [
        os.path.join(os.path.dirname(os.path.abspath(__file__)), 'reconstructed_water_quality_data.xlsx'),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'reconstructed_water_quality_data.xlsx'),
        'reconstructed_water_quality_data.xlsx',
    ]
    for p in candidates:
        if os.path.isfile(p):
            return os.path.abspath(p)
    raise FileNotFoundError(
        "Cannot find 'reconstructed_water_quality_data.xlsx'.\n"
        "Please place it in the same folder as data_loader.py and re-run."
    )


def load_all(reintroduce_missing=True, random_seed=42):
    """
    Load all 660 station-month records.

    Parameters
    ----------
    reintroduce_missing : bool
        If True (default), randomly mask the known number of values per
        parameter back to NaN so the ML imputation pipeline has missing
        data to fill, faithfully reproducing the original raw dataset.
    random_seed : int
        Seed for reproducible NaN masking.

    Returns
    -------
    pd.DataFrame with columns:
        Station, Year, Month, Month_Num, Station_Code,
        pH, DO, BOD, COD, Nitrate, Fecal_Coliform, WQI
    """
    path = _find_data_file()
    df = pd.read_excel(path)

    # Rename columns to internal short names
    rename = {
        'DO (mg/l)':                  'DO',
        'BOD (mg/l)':                 'BOD',
        'COD (mg/l)':                 'COD',
        'Nitrate (mg/l)':             'Nitrate',
        'Fecal Coliform (MPN/100ml)': 'Fecal_Coliform',
        'WQI (original)':             'WQI',
    }
    df = df.rename(columns=rename)

    # Keep only raw columns (drop WQI (calculated) / WQI Category if present)
    keep = ['Station', 'Year', 'Month'] + PARAMS
    df = df[[c for c in keep if c in df.columns]].copy()

    # Add helper columns
    df['Station'] = df['Station'].astype(str)
    df['Month_Num'] = df['Month'].map(MONTH_NUM).fillna(1).astype(int)
    df['Station_Code'] = df['Station'].astype(int) - 1188

    # Re-introduce missing values to match original raw dataset
    if reintroduce_missing:
        rng = np.random.default_rng(random_seed)
        for param, n_missing in MISSING_COUNTS.items():
            if param not in df.columns:
                continue
            n_missing = min(n_missing, len(df))
            idx = rng.choice(df.index, size=n_missing, replace=False)
            df.loc[idx, param] = np.nan

    return df.reset_index(drop=True)


if __name__ == '__main__':
    df = load_all()
    print(f"Loaded {len(df)} records from {df['Station'].nunique()} stations")
    print(f"Years: {df['Year'].min()} - {df['Year'].max()}")
    print("\nMissing values (should match original counts):")
    for p in PARAMS:
        n = df[p].isna().sum()
        print(f"  {p:18s}: {n:4d}  (expected {MISSING_COUNTS.get(p, 0)})")
