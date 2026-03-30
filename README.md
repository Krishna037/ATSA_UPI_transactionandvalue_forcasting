# Automated Time Series Analysis (ATSA) for UPI Transactions

## 1. Project Objective
This project develops and evaluates forecasting models for daily UPI transaction activity in India. The study focuses on two targets:
- Volume (In Mn.)
- Value (In Cr.)

The objective is to compare statistical and machine-learning time series approaches and report model performance using standard forecasting metrics.

## 2. Academic Scope
The implementation supports an academic workflow with the following stages:
- Data preprocessing and validation
- Exploratory time series analysis
- Stationarity testing (ADF)
- Seasonal decomposition
- ACF and PACF diagnostics
- Model training and evaluation
- Residual diagnostics
- Model comparison and artifact export

## 3. Models Implemented
The final script evaluates three models for each target variable:
- Auto-SARIMA (with Box-Cox transformation and rolling one-step forecast)
- Manual SARIMA baseline: (1,1,1)x(1,1,1,7)
- Prophet (if installed)

## 4. Evaluation Metrics
Each model is evaluated on the test window using:
- MSE
- RMSE
- MAE
- MAPE
- R2

Lower RMSE and MAE indicate better error performance, while higher R2 indicates stronger explanatory fit.

## 5. Dataset
Primary input file:
- downloads/upi_daily_merged.csv

Expected columns:
- Day
- Volume (In Mn.)
- Value (In Cr.)

## 6. Repository Structure
- ATSA_fina.py: Final submission-ready analysis pipeline
- improved_atsa_project.py: Earlier extended version
- npci_upi_daily_downloader.py: Downloader utility for data refresh
- downloads/: Merged dataset
- raw_data/: Reconstructed monthly raw files
- outputs/: Generated plots, comparison tables, and saved models

## 7. Installation
Install dependencies:

```bash
pip install -r requirements.txt
```

## 8. Run Instructions
Run the final submission file:

```bash
python ATSA_fina.py
```

The script reads downloads/upi_daily_merged.csv and writes all outputs to outputs/.

## 9. Output Artifacts
Typical outputs include:
- Time series and decomposition plots
- ACF/PACF plots
- Forecast plots for all models
- Residual analysis plots
- Model comparison CSV files
- Serialized model files in outputs/models/

## 10. Reproducibility Notes
- Fixed random state is used where relevant.
- The same train-test split logic is applied across models.
- File paths are relative and project-local for consistent execution.
