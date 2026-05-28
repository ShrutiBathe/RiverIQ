# AI-Based River Water Quality Reconstruction
## Bhima River, Maharashtra | MPCB Dataset (2015–2025)

### Overview
This project reconstructs missing values in the MPCB Bhima River water quality dataset
using machine learning. Five monitoring stations, 7 water quality parameters, ~10 years of data.

### Project Structure
```
bhima_project/
├── main.py                        ← Run the full ML pipeline
├── app.py                         ← Streamlit interactive dashboard
├── requirements.txt               ← Python dependencies
├── src/
│   ├── data_loader.py             ← Parses 5 MPCB Excel files
│   ├── preprocessing.py           ← Feature engineering & scaling
│   ├── models.py                  ← RF, SVR, XGBoost, ANN, GP
│   ├── wqi_calculator.py          ← WQI calculation & classification
│   └── visualizations.py         ← 9 publication-quality charts
├── outputs/
│   ├── reconstructed_water_quality_data.xlsx
│   └── model_performance_report.txt
├── charts/
│   ├── 1_missing_data_heatmap.png
│   ├── 2_model_comparison.png
│   ├── 3_before_after_reconstruction.png
│   ├── 4_annual_trends_by_station.png
│   ├── 5_best_model_summary.png
│   ├── 6_correlation_heatmap.png
│   ├── 7_seasonal_boxplots.png
│   ├── 8_station_radar.png
│   └── 9_wqi_timeline.png
└── reports/
    └── Water_Quality_Project_Report.docx
```

### Setup
```bash
pip install -r requirements.txt
```

### Run Pipeline
```bash
python main.py
```

### Run Dashboard
```bash
streamlit run app.py
```

### Data
Place the 5 MPCB Excel files in their original paths (or update `FILES` dict in `src/data_loader.py`).

### Results Summary
| Parameter | Best Model | R² |
|---|---|---|
| pH | XGBoost | 0.391 |
| DO | XGBoost | 0.846 |
| BOD | XGBoost | 0.857 |
| COD | XGBoost | 0.738 |
| Nitrate | XGBoost | 0.275 |
| Fecal Coliform | XGBoost | 0.395 |
| WQI | XGBoost | **0.955** |

**Total missing values filled: 782 / 660 records across 5 stations**

### WQI Classification
- Poor (50–75): 58% of records
- Very Poor (75–100): 15.6%
- Good (25–50): 14.2%
- Unsuitable (>100): 12.1%
