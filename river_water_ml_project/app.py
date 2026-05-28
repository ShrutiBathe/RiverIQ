"""
app.py  –  Streamlit Dashboard
AI-Based River Water Quality Reconstruction
Bhima River, Maharashtra | MPCB Dataset

Run:  streamlit run app.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

from data_loader    import load_all, PARAMS, STATION_NAMES
from preprocessing  import add_features, missing_summary, flag_exceedances
from wqi_calculator import compute_wqi_column, categorise_wqi, WQI_CATEGORIES

# ─── Page Config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Bhima River Water Quality",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded"
)

PARAM_COLORS = {
    'pH':'#3F51B5','DO':'#009688','BOD':'#FF5722',
    'COD':'#795548','Nitrate':'#607D8B','Fecal_Coliform':'#E91E63','WQI':'#00BCD4'
}
MONTH_ORDER = ['January','February','March','April','May','June',
               'July','August','September','October','November','December']

# ─── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #0D47A1 0%, #1565C0 50%, #0277BD 100%);
        padding: 2rem 2rem 1rem 2rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
        color: white;
    }
    .metric-card {
        background: white;
        border-left: 4px solid #1565C0;
        padding: 1rem 1.2rem;
        border-radius: 8px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
    }
    .wqi-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 20px;
        font-weight: bold;
        font-size: 14px;
    }
    section[data-testid="stSidebar"] {
        background: #0D47A1;
    }
    section[data-testid="stSidebar"] * {
        color: white !important;
    }
</style>
""", unsafe_allow_html=True)

# ─── Load Data ────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    try:
        df = pd.read_excel('outputs/reconstructed_water_quality_data.xlsx')
        df.columns = ['Station','Year','Month','pH','DO','BOD','COD',
                      'Nitrate','Fecal_Coliform','WQI_orig','WQI_calc','WQI_cat']
    except FileNotFoundError:
        st.warning("Reconstructed dataset not found. Run main.py first.")
        df = add_features(load_all())
        df['WQI_calc'] = compute_wqi_column(df)
        df['WQI_cat']  = df['WQI_calc'].apply(lambda v: categorise_wqi(v)[0])
    df['Month_Num'] = df['Month'].map(
        {m: i+1 for i, m in enumerate(MONTH_ORDER)}).fillna(0).astype(int)
    return df

@st.cache_data
def load_raw():
    return load_all()

df      = load_data()
df_raw  = load_raw()
STATIONS = sorted(df['Station'].unique().tolist())

# ─── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 💧 Bhima River WQ")
    st.markdown("---")
    page = st.radio("Navigate", [
        "🏠 Overview",
        "📊 Missing Data Analysis",
        "🤖 Model Performance",
        "🔄 Reconstruction",
        "📈 Trend Analysis",
        "🌊 WQI Analysis",
        "📋 Data Explorer",
    ])
    st.markdown("---")
    sel_stations = st.multiselect("Stations", STATIONS,
                                   default=STATIONS,
                                   format_func=lambda s: f"{s} – {STATION_NAMES.get(str(s),'')}")
    sel_years = st.slider("Year Range",
                           int(df['Year'].min()), int(df['Year'].max()),
                           (int(df['Year'].min()), int(df['Year'].max())))
    st.markdown("---")
    st.markdown("**MPCB | Bhima River**")
    st.markdown("5 stations · 2015–2025")
    st.markdown("4 ML models · 7 parameters")

# Filter
df_f = df[(df['Station'].isin(sel_stations)) &
           (df['Year'] >= sel_years[0]) &
           (df['Year'] <= sel_years[1])]

# ─── Page: Overview ──────────────────────────────────────────────────────────
if page == "🏠 Overview":
    st.markdown("""
    <div class="main-header">
        <h1 style="margin:0;font-size:2rem;">💧 Bhima River Water Quality Dashboard</h1>
        <p style="margin:0.5rem 0 0 0;opacity:0.9;">
            AI-Based Reconstruction · Maharashtra Pollution Control Board · 2015–2025
        </p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4, c5 = st.columns(5)
    total_records = len(df_f)
    total_missing = df_raw[PARAMS].isnull().sum().sum()
    pct_excellent = (df_f['WQI_cat']=='Excellent').sum() / max(len(df_f),1) * 100
    avg_wqi = df_f['WQI_calc'].mean()
    avg_do  = df_f['DO'].mean()

    for col, label, value, suffix in zip(
        [c1, c2, c3, c4, c5],
        ["Records", "Missing Filled", "Avg WQI", "Avg DO (mg/l)", "Excellent Quality"],
        [total_records, 782, f"{avg_wqi:.1f}", f"{avg_do:.1f}", f"{pct_excellent:.1f}"],
        ["", "", "", " mg/l", "%"]
    ):
        col.metric(label, f"{value}{suffix}")

    st.markdown("---")
    cl, cr = st.columns(2)

    with cl:
        st.subheader("WQI Category Distribution")
        cat_counts = df_f['WQI_cat'].value_counts().reset_index()
        cat_counts.columns = ['Category', 'Count']
        cat_color_map = {label: color for _, _, color, label in WQI_CATEGORIES}
        fig = px.pie(cat_counts, names='Category', values='Count',
                     color='Category',
                     color_discrete_map=cat_color_map,
                     hole=0.45)
        fig.update_layout(height=340, margin=dict(t=10,b=10))
        st.plotly_chart(fig, use_container_width=True)

    with cr:
        st.subheader("Annual Average WQI by Station")
        pivot = df_f.groupby(['Year','Station'])['WQI_calc'].mean().reset_index()
        fig = px.line(pivot, x='Year', y='WQI_calc', color='Station',
                      markers=True, labels={'WQI_calc':'WQI'})
        fig.update_layout(height=340, margin=dict(t=10,b=10))
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Study Area – Bhima River Monitoring Stations")
    station_coords = {
        '1188': (17.935, 74.598, 'Narshingpur'),
        '1189': (18.523, 73.856, 'Pune Vithalwadi'),
        '1190': (18.523, 73.872, 'Bundgarden'),
        '1191': (18.480, 73.920, 'Pargaon'),
        '1192': (18.465, 74.580, 'Daund'),
    }
    map_df = pd.DataFrame([
        {'Station': k, 'lat': v[0], 'lon': v[1], 'Name': v[2],
         'Avg WQI': round(df_f[df_f['Station']==k]['WQI_calc'].mean(), 1)}
        for k, v in station_coords.items()
        if k in [str(s) for s in sel_stations]
    ])
    if not map_df.empty:
        fig = px.scatter_mapbox(map_df, lat='lat', lon='lon',
                                 text='Name', size='Avg WQI',
                                 color='Avg WQI', zoom=8,
                                 mapbox_style='open-street-map',
                                 hover_data={'Station':True,'Avg WQI':True})
        fig.update_layout(height=380, margin=dict(t=0,b=0))
        st.plotly_chart(fig, use_container_width=True)

# ─── Page: Missing Data Analysis ─────────────────────────────────────────────
elif page == "📊 Missing Data Analysis":
    st.title("📊 Missing Data Analysis")

    st.subheader("Missing Value Summary")
    ms = missing_summary(df_raw)
    st.dataframe(ms.style.background_gradient(subset=['Missing %'], cmap='YlOrRd'),
                 use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        fig = px.bar(ms, x='Missing %', y='Parameter', orientation='h',
                     color='Parameter', color_discrete_map=PARAM_COLORS,
                     title='Overall Missing % per Parameter')
        fig.update_layout(showlegend=False, height=380)
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        miss_by_st = df_raw.groupby('Station')[PARAMS].apply(
            lambda x: x.isnull().mean() * 100).round(1)
        fig = px.imshow(miss_by_st, color_continuous_scale='YlOrRd',
                        title='Missing % Heatmap by Station & Parameter',
                        labels={'color':'Missing %'})
        fig.update_layout(height=380)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Missing Pattern – Monthly View")
    miss_monthly = df_raw.groupby(['Year','Month'])[PARAMS].apply(
        lambda x: x.isnull().mean() * 100).reset_index()
    sel_param = st.selectbox("Select Parameter", PARAMS)
    if sel_param in miss_monthly.columns:
        fig = px.density_heatmap(miss_monthly, x='Year', y='Month',
                                  z=sel_param, color_continuous_scale='Reds',
                                  title=f'{sel_param} – Missing % by Year & Month',
                                  category_orders={'Month': MONTH_ORDER})
        fig.update_layout(height=420)
        st.plotly_chart(fig, use_container_width=True)

# ─── Page: Model Performance ─────────────────────────────────────────────────
elif page == "🤖 Model Performance":
    st.title("🤖 Model Performance")

    perf_data = {
        'Parameter': ['pH','DO','BOD','COD','Nitrate','Fecal_Coliform','WQI'],
        'Best Model': ['XGB','XGB','XGB','XGB','XGB','XGB','XGB'],
        'R²':   [0.391, 0.846, 0.857, 0.738, 0.275, 0.395, 0.955],
        'MAE':  [0.275, 0.376, 1.301, 5.209, 1.511, 77.785, 1.809],
        'RMSE': [0.352, 0.568, 2.266, 9.739, 2.200, 171.836, 2.755],
        'RF_R2':  [0.332, 0.813, 0.855, 0.683, 0.265, 0.347, 0.940],
        'SVR_R2': [0.335, 0.752, 0.850, 0.672, 0.185, 0.087, 0.879],
        'XGB_R2': [0.391, 0.846, 0.857, 0.738, 0.275, 0.395, 0.955],
        'ANN_R2': [0.130, 0.612, 0.812, 0.640, 0.072, 0.020, 0.893],
    }
    perf_df = pd.DataFrame(perf_data)

    st.subheader("Best R² per Parameter")
    fig = go.Figure()
    for param, r2, best in zip(perf_df['Parameter'], perf_df['R²'], perf_df['Best Model']):
        fig.add_trace(go.Bar(
            name=param, x=[param], y=[r2],
            marker_color=PARAM_COLORS[param],
            text=[f"{best}<br>R²={r2:.3f}"], textposition='outside'
        ))
    fig.add_hline(y=0.8, line_dash='dash', line_color='red',
                  annotation_text='R²=0.8 threshold')
    fig.update_layout(showlegend=False, yaxis_range=[0,1.2],
                      height=380, yaxis_title='R² Score')
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Model Comparison – R² per Parameter")
    fig = go.Figure()
    for model, color in [('RF_R2','#2196F3'),('SVR_R2','#4CAF50'),
                          ('XGB_R2','#FF9800'),('ANN_R2','#9C27B0')]:
        fig.add_trace(go.Bar(name=model.replace('_R2',''),
                              x=perf_df['Parameter'], y=perf_df[model],
                              marker_color=color))
    fig.add_hline(y=0.8, line_dash='dash', line_color='red')
    fig.update_layout(barmode='group', height=400, yaxis_title='R² Score',
                      yaxis_range=[-0.1, 1.15])
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Detailed Metrics Table")
    display_cols = ['Parameter','Best Model','R²','MAE','RMSE']
    st.dataframe(
        perf_df[display_cols].style
        .background_gradient(subset=['R²'], cmap='Greens')
        .format({'R²':'{:.3f}','MAE':'{:.3f}','RMSE':'{:.3f}'}),
        use_container_width=True
    )

# ─── Page: Reconstruction ────────────────────────────────────────────────────
elif page == "🔄 Reconstruction":
    st.title("🔄 Before vs After Reconstruction")

    sel_station  = st.selectbox("Station", STATIONS,
                                 format_func=lambda s: f"{s} – {STATION_NAMES.get(str(s),'')}")
    sel_param    = st.selectbox("Parameter", PARAMS)

    sub_raw  = df_raw[df_raw['Station'] == str(sel_station)].sort_values(['Year','Month_Num']).reset_index(drop=True)
    sub_fill = df_f[df_f['Station'] == str(sel_station)].sort_values(['Year','Month_Num']).reset_index(drop=True)

    col_raw  = 'WQI' if sel_param == 'WQI' else sel_param
    col_fill = sel_param

    known_mask = sub_raw[col_raw].notna()
    miss_mask  = sub_raw[col_raw].isna()

    t_labels = sub_fill.apply(lambda r: f"{r['Month'][:3]} {r['Year']}", axis=1)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=t_labels, y=sub_fill[col_fill],
        mode='lines', name='Reconstructed',
        line=dict(color=PARAM_COLORS[sel_param], width=2),
        opacity=0.6
    ))
    fig.add_trace(go.Scatter(
        x=t_labels[known_mask], y=sub_raw.loc[known_mask, col_raw],
        mode='markers', name='Original (known)',
        marker=dict(color='#212121', size=6)
    ))
    fig.add_trace(go.Scatter(
        x=t_labels[miss_mask], y=sub_fill.loc[miss_mask, col_fill],
        mode='markers', name='Predicted (was missing)',
        marker=dict(color='red', size=8, symbol='triangle-up')
    ))
    fig.update_layout(
        title=f"{sel_param} – Station {sel_station} | Reconstruction",
        xaxis_title='Time', yaxis_title=sel_param,
        height=450, legend=dict(orientation='h', y=-0.25)
    )
    st.plotly_chart(fig, use_container_width=True)

    c1, c2, c3 = st.columns(3)
    c1.metric("Known Values",    int(known_mask.sum()))
    c2.metric("Predicted Values",int(miss_mask.sum()))
    c3.metric("Fill Rate",       f"{miss_mask.sum()/len(sub_raw)*100:.1f}%")

# ─── Page: Trend Analysis ────────────────────────────────────────────────────
elif page == "📈 Trend Analysis":
    st.title("📈 Water Quality Trend Analysis")

    tab1, tab2, tab3 = st.tabs(["Annual Trends", "Seasonal Patterns", "Correlation"])

    with tab1:
        sel_param = st.selectbox("Parameter", PARAMS, key='trend_param')
        pivot = df_f.groupby(['Year','Station'])[sel_param].mean().reset_index()
        fig = px.line(pivot, x='Year', y=sel_param, color='Station',
                      markers=True, title=f'Annual Average {sel_param} by Station',
                      labels={sel_param: sel_param})
        fig.update_layout(height=430)
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        season_map = {1:'Winter',2:'Winter',3:'Summer',4:'Summer',5:'Summer',
                      6:'Monsoon',7:'Monsoon',8:'Monsoon',9:'Post-Monsoon',
                      10:'Post-Monsoon',11:'Post-Monsoon',12:'Winter'}
        df_s = df_f.copy()
        df_s['Season'] = df_s['Month_Num'].map(season_map)
        sel_param_s = st.selectbox("Parameter", PARAMS, key='season_param')
        fig = px.box(df_s, x='Season', y=sel_param_s,
                     color='Season',
                     category_orders={'Season':['Winter','Summer','Monsoon','Post-Monsoon']},
                     title=f'{sel_param_s} by Season',
                     color_discrete_map={
                         'Winter':'#5C6BC0','Summer':'#EF5350',
                         'Monsoon':'#26A69A','Post-Monsoon':'#FFA726'
                     })
        fig.update_layout(height=430, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        corr = df_f[PARAMS].corr()
        fig = px.imshow(corr, color_continuous_scale='RdBu_r',
                        title='Parameter Correlation Matrix',
                        text_auto='.2f', zmin=-1, zmax=1)
        fig.update_layout(height=500)
        st.plotly_chart(fig, use_container_width=True)

# ─── Page: WQI Analysis ──────────────────────────────────────────────────────
elif page == "🌊 WQI Analysis":
    st.title("🌊 Water Quality Index Analysis")

    c1, c2, c3 = st.columns(3)
    c1.metric("Mean WQI",   f"{df_f['WQI_calc'].mean():.1f}")
    c2.metric("Min WQI",    f"{df_f['WQI_calc'].min():.1f}")
    c3.metric("Max WQI",    f"{df_f['WQI_calc'].max():.1f}")

    cat_color_map = {label: color for _, _, color, label in WQI_CATEGORIES}

    cl, cr = st.columns(2)
    with cl:
        fig = px.histogram(df_f, x='WQI_calc', color='WQI_cat',
                           color_discrete_map=cat_color_map,
                           title='WQI Distribution', nbins=30,
                           labels={'WQI_calc':'WQI Score', 'WQI_cat':'Category'})
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)

    with cr:
        cat_yr = df_f.groupby(['Year','WQI_cat']).size().reset_index(name='Count')
        fig = px.bar(cat_yr, x='Year', y='Count', color='WQI_cat',
                     color_discrete_map=cat_color_map,
                     title='WQI Category Count per Year', barmode='stack')
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("WQI Timeline by Station")
    sel_s = st.selectbox("Station", STATIONS,
                          format_func=lambda s: f"{s} – {STATION_NAMES.get(str(s),'')}")
    sub = df_f[df_f['Station']==str(sel_s)].sort_values(['Year','Month_Num'])
    t_lbl = sub.apply(lambda r: f"{r['Month'][:3]} {r['Year']}", axis=1)
    fig = go.Figure()
    for lo, hi, color, label in WQI_CATEGORIES:
        mask = (sub['WQI_calc'] >= lo) & (sub['WQI_calc'] < hi)
        if mask.any():
            fig.add_trace(go.Scatter(
                x=t_lbl[mask], y=sub['WQI_calc'][mask],
                mode='markers', name=label,
                marker=dict(color=color, size=8)
            ))
    fig.add_trace(go.Scatter(x=t_lbl, y=sub['WQI_calc'], mode='lines',
                              line=dict(color='grey', width=1), showlegend=False))
    fig.update_layout(title=f"WQI Timeline – Station {sel_s}", height=400)
    st.plotly_chart(fig, use_container_width=True)

# ─── Page: Data Explorer ─────────────────────────────────────────────────────
elif page == "📋 Data Explorer":
    st.title("📋 Data Explorer")

    search_year   = st.selectbox("Year", ['All'] + sorted(df_f['Year'].unique().tolist()))
    search_month  = st.selectbox("Month", ['All'] + MONTH_ORDER)
    search_param  = st.selectbox("Sort by", PARAMS)

    disp = df_f.copy()
    if search_year != 'All':
        disp = disp[disp['Year'] == search_year]
    if search_month != 'All':
        disp = disp[disp['Month'] == search_month]
    disp = disp.sort_values(search_param, ascending=False)

    st.markdown(f"**{len(disp)} records**")
    show_cols = ['Station','Year','Month'] + PARAMS
    st.dataframe(disp[show_cols].reset_index(drop=True), use_container_width=True, height=500)

    st.download_button(
        "📥 Download Filtered Data (CSV)",
        data=disp[show_cols].to_csv(index=False),
        file_name='bhima_water_quality_filtered.csv',
        mime='text/csv'
    )
