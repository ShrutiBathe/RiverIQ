
import sys, os

# Always resolve paths relative to this script, regardless of cwd
_HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(_HERE)                                        # ensure cwd = project folder
sys.path.insert(0, _HERE)                              # make local modules importable
sys.path.insert(0, os.path.join(_HERE, 'src'))

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd

from data_loader     import load_all, PARAMS, STATION_NAMES
from preprocessing   import add_features, missing_summary, flag_exceedances
from models          import cross_validate_all, train_best_model, predict_missing, get_models
from wqi_calculator  import compute_wqi_column, categorise_wqi
from visualizations  import generate_all

OUTPUT_DIR = 'outputs'
CHART_DIR  = 'charts'
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CHART_DIR,  exist_ok=True)

FEAT_COLS = ['Station_Code', 'Year', 'Month_Num', 'Month_Sin', 'Month_Cos']

# ══════════════════════════════════════════════════════════════════════════════
print("=" * 65)
print("  AI-Based River Water Quality Reconstruction")
print("  Bhima River, Maharashtra | MPCB Dataset (2015–2025)")
print("=" * 65)

# ── STEP 1: Load ──────────────────────────────────────────────────────────────
print("\n[1/6] Loading and inspecting data...")
df_raw = load_all()
df     = add_features(df_raw.copy())
print(f"  Records  : {len(df)}")
print(f"  Stations : {df['Station'].nunique()}  Years: {df['Year'].min()}–{df['Year'].max()}")

ms = missing_summary(df_raw)
print("\n  Missing values:")
for _, row in ms.iterrows():
    print(f"    {row['Parameter']:15s}: {int(row['Missing Count']):3d}  ({row['Missing %']}%)")

# ── STEP 2: Train & Cross-Validate ───────────────────────────────────────────
print("\n[2/6] Training models with 5-Fold Cross Validation...")

all_results = []
best_models  = {}

for param in PARAMS:
    feat_cols = FEAT_COLS + [p for p in PARAMS if p != param]
    sub = df.dropna(subset=[param]).copy()
    for fc in feat_cols:
        if fc in sub.columns:
            sub[fc] = pd.to_numeric(sub[fc], errors='coerce').fillna(sub[fc].median()
                      if sub[fc].dtype != 'O' else 0)

    X = sub[feat_cols].values
    y = sub[param].values

    if len(X) < 20:
        print(f"  ⚠ {param}: too few samples ({len(X)}), skipping")
        continue

    cv_results = cross_validate_all(X, y)

    best_r2    = -np.inf
    best_name  = 'RF'
    for mname, metrics in cv_results.items():
        if metrics['R2'] > best_r2:
            best_r2   = metrics['R2']
            best_name = mname

    # Retrain best model on full available data
    fitted_model, fitted_scaler = train_best_model(X, y, best_name)
    best_models[param] = {
        'model': fitted_model, 'scaler': fitted_scaler,
        'feat_cols': feat_cols, 'best_name': best_name, 'r2': best_r2
    }

    row = {'Parameter': param, 'n_samples': len(X), 'best_model': best_name, 'best_r2': best_r2}
    for mname, metrics in cv_results.items():
        row[f'{mname}_MAE']  = metrics['MAE']
        row[f'{mname}_RMSE'] = metrics['RMSE']
        row[f'{mname}_R2']   = metrics['R2']
    all_results.append(row)

    print(f"  {param:15s} → Best: {best_name:4s}  R²={best_r2:.3f}  "
          f"MAE={cv_results[best_name]['MAE']:.3f}  "
          f"RMSE={cv_results[best_name]['RMSE']:.3f}")

results_df = pd.DataFrame(all_results)

# ── STEP 3: Predict Missing Values ───────────────────────────────────────────
print("\n[3/6] Predicting and filling missing values...")

df_filled = df.copy()
fill_log   = []

for param, info in best_models.items():
    missing_mask = df_filled[param].isna()
    n_missing = missing_mask.sum()
    if n_missing == 0:
        continue

    feat_cols = info['feat_cols']
    sub_miss  = df_filled[missing_mask][feat_cols].copy()
    for fc in feat_cols:
        if fc in sub_miss.columns:
            sub_miss[fc] = pd.to_numeric(sub_miss[fc], errors='coerce').fillna(
                df_filled[fc].median() if df_filled[fc].dtype != 'O' else 0)

    preds = predict_missing(info['model'], info['scaler'], sub_miss.values)
    df_filled.loc[missing_mask, param] = preds
    fill_log.append({'Parameter': param, 'n_filled': n_missing,
                     'mean': preds.mean(), 'std': preds.std()})
    print(f"  {param:15s}: {n_missing:3d} values filled  "
          f"(mean={preds.mean():.2f}, σ={preds.std():.2f})")

# ── STEP 4: WQI Calculation ───────────────────────────────────────────────────
print("\n[4/6] Calculating WQI for complete dataset...")
df_filled['WQI_calc'] = compute_wqi_column(df_filled)
df_filled['WQI_cat']  = df_filled['WQI_calc'].apply(lambda v: categorise_wqi(v)[0])
wqi_dist = df_filled['WQI_cat'].value_counts()
print("  WQI Distribution:")
for cat, cnt in wqi_dist.items():
    print(f"    {cat:15s}: {cnt:4d} records ({cnt/len(df_filled)*100:.1f}%)")

# ── STEP 5: Visualisations ────────────────────────────────────────────────────
print("\n[5/6] Generating charts...")
generate_all(df_raw, df_filled, results_df, CHART_DIR)

# ── STEP 6: Save Outputs ──────────────────────────────────────────────────────
print("\n[6/6] Saving outputs...")

# Cleaned reconstructed dataset
df_out = df_filled[['Station', 'Year', 'Month'] + PARAMS + ['WQI_calc', 'WQI_cat']].copy()
df_out.columns = ['Station', 'Year', 'Month', 'pH', 'DO (mg/l)', 'BOD (mg/l)',
                  'COD (mg/l)', 'Nitrate (mg/l)', 'Fecal Coliform (MPN/100ml)',
                  'WQI (original)', 'WQI (calculated)', 'WQI Category']
df_out.to_excel(f'{OUTPUT_DIR}/reconstructed_water_quality_data.xlsx', index=False)
print(f"  ✓ {OUTPUT_DIR}/reconstructed_water_quality_data.xlsx")

# Text report
with open(f'{OUTPUT_DIR}/model_performance_report.txt', 'w') as f:
    f.write("=" * 70 + "\n")
    f.write("  AI-Based River Water Quality Reconstruction\n")
    f.write("  Bhima River, MPCB | Model Performance Report\n")
    f.write("=" * 70 + "\n\n")
    for _, row in results_df.iterrows():
        f.write(f"Parameter: {row['Parameter']}  (n={int(row['n_samples'])} samples)\n")
        f.write(f"  {'Model':6s}  {'MAE':>8s}  {'RMSE':>8s}  {'R²':>8s}\n")
        f.write(f"  {'-'*40}\n")
        for mname in get_models().keys():
            if mname == 'GP':
                continue
            mae  = row.get(f'{mname}_MAE', float('nan'))
            rmse = row.get(f'{mname}_RMSE', float('nan'))
            r2   = row.get(f'{mname}_R2', float('nan'))
            best = " ◄ BEST" if mname == row['best_model'] else ""
            f.write(f"  {mname:6s}  {mae:8.3f}  {rmse:8.3f}  {r2:8.3f}{best}\n")
        f.write("\n")
    f.write("\n" + "=" * 70 + "\n")
    f.write("Missing Value Fill Summary:\n")
    for entry in fill_log:
        f.write(f"  {entry['Parameter']:15s}: {entry['n_filled']:3d} values  "
                f"(mean={entry['mean']:.2f}, σ={entry['std']:.2f})\n")
    f.write(f"\nTotal missing values filled: {sum(e['n_filled'] for e in fill_log)}\n")
print(f"  ✓ {OUTPUT_DIR}/model_performance_report.txt")

# ── FINAL SUMMARY ─────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("  ✅  PROJECT COMPLETE")
print("=" * 65)
print(f"\n  Dataset records         : {len(df_filled)}")
print(f"  Missing values filled   : {sum(e['n_filled'] for e in fill_log)}")
print(f"  Charts generated        : {len(os.listdir(CHART_DIR))}")
print(f"\n  Best Models per Parameter:")
for _, row in results_df.iterrows():
    print(f"    {row['Parameter']:15s}  {row['best_model']:4s}  R²={row['best_r2']:.3f}")
print(f"\n  Output directory : {OUTPUT_DIR}/")
print(f"  Charts directory : {CHART_DIR}/")
print("=" * 65)
