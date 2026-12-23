# Retail Intelligence & Sales Forecasting System

## Project Overview

An end-to-end data science project designed to analyze retail performance, understand customer purchasing behavior, and predict daily revenue using machine learning.

## Dataset

- Source: UCI Online Retail II
- Period: December 2009 – December 2011
- Original records: 1,067,371
- Cleaned records: 1,007,913

## Project Workflow

1. Data inspection, cleaning and validation
2. Exploratory data analysis
3. Business KPI analysis
4. ABC and Pareto analysis
5. RFM customer segmentation
6. Descriptive statistics and correlation analysis
7. Hypothesis testing
8. Feature engineering
9. Machine learning and model evaluation
10. Interactive dashboard and cloud deployment

## Key Findings

- Total positive-sales revenue: £20.48 million
- Total orders: 40,077
- Identified customers: 5,878
- High-value customers: 1,295
- Approximately 21% of analyzed product codes generated 80% of merchandise revenue.
- Random Forest reduced forecasting MAE by 54.45% compared with the baseline.

## Machine Learning Performance

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Baseline | 22,056.70 | 28,182.13 | -0.3288 |
| Linear Regression | 13,317.60 | 17,068.90 | 0.5126 |
| Random Forest | 10,048.16 | 14,743.13 | 0.6364 |

## Business Recommendations

- Prioritize inventory availability for high-revenue products.
- Develop targeted customer retention and reactivation campaigns.
- Investigate international market opportunities.
- Use revenue forecasting to support operational and financial planning.

## Technologies

Python, Pandas, NumPy, SciPy, Matplotlib, Scikit-learn, Jupyter Notebook, Joblib, Streamlit and GitHub.

## Limitations

The dataset contains historical transactions rather than live sales data. Revenue excludes cancellations and returns and does not represent profit. Forecasts require further validation before production use.

## Dataset Source

https://archive.ics.uci.edu/dataset/502/online+retail+ii

## Live Application

https://retail-intelligence-sales-forecasting-hmlhk2est2r5henziiwenk.streamlit.app/
