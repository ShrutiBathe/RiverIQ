"""
visualizations.py
All charts and plots for the Bhima River Water Quality project.
Generates publication-quality figures using Matplotlib / Seaborn / Plotly.
"""

import os
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import seaborn as sns

# ─── Style ───────────────────────────────────────────────────────────────────
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'grid.alpha': 0.25,
    'axes.titlesize': 11,
    'axes.titleweight': 'bold',
})

PARAM_COLORS = {
    'pH': '#3F51B5', 'DO': '#009688', 'BOD': '#FF5722',
    'COD': '#795548', 'Nitrate': '#607D8B', 'Fecal_Coliform': '#E91E63', 'WQI': '#00BCD4'
}
MODEL_COLORS = {
    'RF': '#2196F3', 'SVR': '#4CAF50', 'XGB': '#FF9800', 'ANN': '#9C27B0', 'GP': '#F44336'
}
PARAMS = ['pH', 'DO', 'BOD', 'COD', 'Nitrate', 'Fecal_Coliform', 'WQI']
STATION_NAMES = {
    '1188': 'Narshingpur',
    '1189': 'Pune Vithalwadi',
    '1190': 'Bundgarden',
    '1191': 'Pargaon',
    '1192': 'Daund',
}


def save(fig, path, dpi=150):
    fig.savefig(path, dpi=dpi, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  ✓ {os.path.basename(path)}")


# ─── 1. Missing Data Heatmap ─────────────────────────────────────────────────
def plot_missing_heatmap(df_raw, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Missing Data Analysis – Bhima River MPCB Dataset (2015–2025)",
                 fontsize=13, fontweight='bold', y=1.01)

    miss_pct = (df_raw[PARAMS].isnull().sum() / len(df_raw) * 100).round(1)
    ax = axes[0]
    bars = ax.barh(PARAMS, miss_pct.values,
                   color=[PARAM_COLORS[p] for p in PARAMS], edgecolor='white', height=0.6)
    ax.set_xlabel('Missing Values (%)')
    ax.set_title('Overall Missing Data by Parameter')
    for bar, val in zip(bars, miss_pct.values):
        ax.text(bar.get_width() + 0.4, bar.get_y() + bar.get_height()/2,
                f'{val}%', va='center', fontsize=9)
    ax.set_xlim(0, 40)

    miss_by_st = df_raw.groupby('Station')[PARAMS].apply(
        lambda x: x.isnull().mean() * 100).T
    miss_by_st.columns = [STATION_NAMES.get(s, s) for s in miss_by_st.columns]
    sns.heatmap(miss_by_st, ax=axes[1], annot=True, fmt='.0f',
                cmap='YlOrRd', linewidths=0.5, cbar_kws={'label': 'Missing %'})
    axes[1].set_title('Missing Data % by Station & Parameter')
    axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=30, ha='right', fontsize=9)

    plt.tight_layout()
    save(fig, os.path.join(out_dir, '1_missing_data_heatmap.png'))


# ─── 2. Model Comparison ─────────────────────────────────────────────────────
def plot_model_comparison(results_df, out_dir):
    params_plot = results_df['Parameter'].tolist()
    x = np.arange(len(params_plot))
    w = 0.2
    model_names = [m for m in MODEL_COLORS if m != 'GP']

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle("Model Performance Comparison – 5-Fold Cross Validation",
                 fontsize=13, fontweight='bold')

    for ax, metric, title in zip(axes,
                                  ['MAE', 'RMSE', 'R2'],
                                  ['Mean Absolute Error (MAE ↓)',
                                   'Root Mean Squared Error (RMSE ↓)',
                                   'R² Score (↑ better)']):
        for i, mname in enumerate(model_names):
            col = f'{mname}_{metric}'
            if col not in results_df.columns:
                continue
            vals = results_df[col].fillna(0).values
            ax.bar(x + (i - len(model_names)/2 + 0.5) * w, vals, w,
                   label=mname, color=MODEL_COLORS[mname], alpha=0.88, edgecolor='white')
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(params_plot, rotation=30, ha='right', fontsize=8)
        ax.legend(fontsize=8)
        if metric == 'R2':
            ax.axhline(0.8, color='red', linestyle='--', alpha=0.5, linewidth=1.2)
            ax.set_ylim(-0.1, 1.15)
            ax.text(len(params_plot)-0.5, 0.82, 'R²=0.8', color='red', fontsize=8)

    plt.tight_layout()
    save(fig, os.path.join(out_dir, '2_model_comparison.png'))


# ─── 3. Before vs After Reconstruction ───────────────────────────────────────
def plot_before_after(df_raw, df_filled, out_dir):
    fig = plt.figure(figsize=(20, 10))
    fig.suptitle("Before vs After Missing Value Reconstruction – Station 1188 (Narshingpur)",
                 fontsize=13, fontweight='bold')
    gs = gridspec.GridSpec(2, 4, figure=fig, hspace=0.45, wspace=0.35)

    for idx, param in enumerate(PARAMS):
        ax = fig.add_subplot(gs[idx // 4, idx % 4])
        sub_b = df_raw[df_raw['Station']=='1188'].sort_values(['Year','Month_Num'])
        sub_a = df_filled[df_filled['Station']=='1188'].sort_values(['Year','Month_Num'])
        t = np.arange(len(sub_b))

        ax.plot(t, sub_a[param].values, color=PARAM_COLORS[param], alpha=0.55,
                linewidth=1.3, label='Reconstructed', zorder=1)
        known = sub_b[param].notna().values
        ax.scatter(t[known], sub_b.loc[sub_b[param].notna(), param].values,
                   color='#212121', s=9, zorder=3, label='Original')
        ax.scatter(t[~known], sub_a.loc[sub_b[param].isna(), param].values,
                   color='#F44336', s=14, marker='^', zorder=4, label='Predicted')
        ax.set_title(param, fontweight='bold', color=PARAM_COLORS[param])
        ax.set_xlabel('Month index', fontsize=7)
        ax.legend(fontsize=6, loc='upper left')

    # Hide last subplot
    fig.add_subplot(gs[1, 3]).set_visible(False)
    save(fig, os.path.join(out_dir, '3_before_after_reconstruction.png'))


# ─── 4. Annual Trends by Station ─────────────────────────────────────────────
def plot_annual_trends(df_filled, out_dir):
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()
    fig.suptitle("Annual Water Quality Trends by Station (Reconstructed Dataset)",
                 fontsize=13, fontweight='bold')

    for idx, sid in enumerate(sorted(df_filled['Station'].unique())):
        ax = axes[idx]
        sub = df_filled[df_filled['Station']==sid].groupby('Year')[
            ['pH','DO','BOD','WQI']].mean()
        for col in sub.columns:
            ax.plot(sub.index, sub[col], marker='o', markersize=4,
                    label=col, color=PARAM_COLORS[col], linewidth=1.8)
        ax.set_title(f"Station {sid} – {STATION_NAMES.get(sid,'')}",
                     fontsize=9, fontweight='bold')
        ax.set_xlabel('Year')
        ax.legend(fontsize=7)
        ax.set_xticks(sub.index)
        ax.set_xticklabels(sub.index, rotation=45, fontsize=7)

    axes[-1].set_visible(False)
    plt.tight_layout()
    save(fig, os.path.join(out_dir, '4_annual_trends_by_station.png'))


# ─── 5. Best Model Summary ───────────────────────────────────────────────────
def plot_best_model_summary(results_df, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Best Model per Parameter – Summary", fontsize=13, fontweight='bold')

    # Bar chart R²
    ax = axes[0]
    params_l = results_df['Parameter'].tolist()
    r2_l     = results_df['best_r2'].tolist()
    best_l   = results_df['best_model'].tolist()
    colors   = [MODEL_COLORS[m] for m in best_l]
    bars = ax.bar(params_l, r2_l, color=colors, edgecolor='white', linewidth=1.2)
    for bar, model_name, r2v in zip(bars, best_l, r2_l):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{model_name}\n{r2v:.3f}', ha='center', fontsize=8.5, fontweight='bold')
    ax.set_ylim(0, 1.18)
    ax.set_ylabel('R² Score')
    ax.set_title('Best R² per Parameter')
    ax.axhline(0.8, color='red', linestyle='--', alpha=0.5, linewidth=1.2, label='R²=0.8')
    patches = [mpatches.Patch(color=c, label=n) for n, c in MODEL_COLORS.items() if n != 'GP']
    ax.legend(handles=patches, fontsize=8)
    ax.set_xticklabels(params_l, rotation=20, ha='right')

    # Pie: model wins
    from collections import Counter
    wins = Counter(best_l)
    ax2 = axes[1]
    wedge_colors = [MODEL_COLORS[m] for m in wins.keys()]
    ax2.pie(wins.values(), labels=wins.keys(), colors=wedge_colors,
            autopct='%1.0f%%', startangle=90,
            wedgeprops={'edgecolor':'white', 'linewidth':2})
    ax2.set_title('Model Win Distribution')

    plt.tight_layout()
    save(fig, os.path.join(out_dir, '5_best_model_summary.png'))


# ─── 6. Correlation Heatmap ──────────────────────────────────────────────────
def plot_correlation_heatmap(df_filled, out_dir):
    fig, ax = plt.subplots(figsize=(9, 7))
    corr = df_filled[PARAMS].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, ax=ax, annot=True, fmt='.2f', cmap='coolwarm',
                mask=mask, linewidths=0.5, cbar_kws={'shrink': 0.8},
                annot_kws={'size': 9})
    ax.set_title("Parameter Correlation Matrix – Reconstructed Dataset",
                 fontweight='bold', fontsize=12, pad=12)
    plt.tight_layout()
    save(fig, os.path.join(out_dir, '6_correlation_heatmap.png'))


# ─── 7. Seasonal Box Plots ───────────────────────────────────────────────────
def plot_seasonal_boxplots(df_filled, out_dir):
    season_map = {1:'Winter',2:'Winter',3:'Summer',4:'Summer',5:'Summer',
                  6:'Monsoon',7:'Monsoon',8:'Monsoon',9:'Post-Monsoon',
                  10:'Post-Monsoon',11:'Post-Monsoon',12:'Winter'}
    df = df_filled.copy()
    df['Season'] = df['Month_Num'].map(season_map)
    season_order = ['Winter', 'Summer', 'Monsoon', 'Post-Monsoon']
    season_colors = ['#5C6BC0', '#EF5350', '#26A69A', '#FFA726']

    fig, axes = plt.subplots(2, 4, figsize=(20, 9))
    axes = axes.flatten()
    fig.suptitle("Seasonal Distribution of Water Quality Parameters",
                 fontsize=13, fontweight='bold')

    for idx, param in enumerate(PARAMS):
        ax = axes[idx]
        data = [df[df['Season']==s][param].dropna().values for s in season_order]
        bp = ax.boxplot(data, patch_artist=True, notch=False,
                        medianprops={'color':'black','linewidth':2})
        for patch, color in zip(bp['boxes'], season_colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        ax.set_xticklabels(season_order, rotation=20, ha='right', fontsize=8)
        ax.set_title(param, fontweight='bold', color=PARAM_COLORS[param])

    axes[-1].set_visible(False)
    plt.tight_layout()
    save(fig, os.path.join(out_dir, '7_seasonal_boxplots.png'))


# ─── 8. Station Comparison Radar ─────────────────────────────────────────────
def plot_station_radar(df_filled, out_dir):
    from matplotlib.patches import FancyArrowPatch

    params_radar = ['pH', 'DO', 'BOD', 'COD', 'Nitrate', 'WQI']
    N = len(params_radar)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(9, 9), subplot_kw={'polar': True})
    fig.suptitle("Station Comparison – Normalised Parameter Averages",
                 fontsize=13, fontweight='bold', y=1.01)

    station_colors = ['#E53935','#8E24AA','#1E88E5','#43A047','#FB8C00']
    for (sid, color) in zip(sorted(df_filled['Station'].unique()), station_colors):
        sub = df_filled[df_filled['Station']==sid][params_radar].mean()
        # Normalise to 0-1 range using dataset global min/max
        gmm = df_filled[params_radar].agg(['min','max'])
        norm = [(sub[p] - gmm.loc['min', p]) /
                max(gmm.loc['max', p] - gmm.loc['min', p], 1e-9)
                for p in params_radar]
        norm += norm[:1]
        ax.plot(angles, norm, color=color, linewidth=2, label=f'{sid} {STATION_NAMES.get(sid,"")}')
        ax.fill(angles, norm, color=color, alpha=0.1)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(params_radar, fontsize=10)
    ax.set_ylim(0, 1)
    ax.legend(loc='upper right', bbox_to_anchor=(1.35, 1.15), fontsize=9)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(['25%','50%','75%','100%'], fontsize=7)
    ax.grid(color='grey', alpha=0.3)

    save(fig, os.path.join(out_dir, '8_station_radar.png'))


# ─── 9. WQI Classification Timeline ─────────────────────────────────────────
def plot_wqi_timeline(df_filled, out_dir):
    WQI_BANDS = [(0, 25, '#1B5E20', 'Excellent'),
                 (25, 50, '#4CAF50', 'Good'),
                 (50, 75, '#FFC107', 'Poor'),
                 (75, 100, '#FF5722', 'Very Poor'),
                 (100, 200, '#B71C1C', 'Unsuitable')]

    fig, axes = plt.subplots(5, 1, figsize=(14, 16), sharex=False)
    fig.suptitle("WQI Timeline by Station with Quality Classification",
                 fontsize=13, fontweight='bold')

    for idx, sid in enumerate(sorted(df_filled['Station'].unique())):
        ax = axes[idx]
        sub = df_filled[df_filled['Station']==sid].sort_values(['Year','Month_Num']).reset_index(drop=True)
        t = np.arange(len(sub))
        wqi = sub['WQI'].values

        # Colour each segment
        for lo, hi, color, label in WQI_BANDS:
            mask = (wqi >= lo) & (wqi < hi)
            ax.fill_between(t, 0, wqi, where=mask, color=color, alpha=0.4, step='mid')

        ax.plot(t, wqi, color='#37474F', linewidth=1.2, zorder=5)
        ax.set_ylabel('WQI')
        ax.set_title(f"Station {sid} – {STATION_NAMES.get(sid,'')}", fontsize=9)
        ax.set_ylim(0, max(wqi[~np.isnan(wqi)].max() * 1.1, 110))

        # X-axis: year labels
        year_ticks = []
        year_labels = []
        for yr in sub['Year'].unique():
            idx_yr = sub[sub['Year']==yr].index
            if len(idx_yr):
                year_ticks.append(idx_yr[0])
                year_labels.append(str(yr))
        ax.set_xticks(year_ticks)
        ax.set_xticklabels(year_labels, fontsize=8)

    # Legend
    handles = [mpatches.Patch(color=c, alpha=0.6, label=l)
               for _, _, c, l in WQI_BANDS]
    fig.legend(handles=handles, loc='lower center', ncol=5,
               bbox_to_anchor=(0.5, -0.01), fontsize=9)
    plt.tight_layout()
    save(fig, os.path.join(out_dir, '9_wqi_timeline.png'))


def generate_all(df_raw, df_filled, results_df, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    print("\nGenerating all visualizations...")
    plot_missing_heatmap(df_raw, out_dir)
    plot_model_comparison(results_df, out_dir)
    plot_before_after(df_raw, df_filled, out_dir)
    plot_annual_trends(df_filled, out_dir)
    plot_best_model_summary(results_df, out_dir)
    plot_correlation_heatmap(df_filled, out_dir)
    plot_seasonal_boxplots(df_filled, out_dir)
    plot_station_radar(df_filled, out_dir)
    plot_wqi_timeline(df_filled, out_dir)
    print(f"All charts saved to: {out_dir}")
