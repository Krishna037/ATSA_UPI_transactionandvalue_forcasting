"""
ATSA Final Submission - UPI Daily Time Series Forecasting
"""

import os
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import boxcox
from scipy.special import inv_boxcox

warnings.filterwarnings("ignore")

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "models"), exist_ok=True)

sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (14, 7)


def load_and_preprocess_data(filepath):
    """Load input CSV and prepare indexed time series."""
    print("=" * 80)
    print("SECTION 1: DATA LOADING AND PREPROCESSING")
    print("=" * 80)

    df = pd.read_csv(filepath)
    df["Day"] = pd.to_datetime(df["Day"], format="%B %d, %Y")
    df = df.sort_values("Day").set_index("Day")

    if df.isnull().sum().sum() > 0:
        df = df.ffill().bfill()

    print(f"\nLoaded shape: {df.shape}")
    print(f"Date range: {df.index.min()} to {df.index.max()}")
    return df


def perform_eda(df):
    """Create base EDA plots and report correlation."""
    print("\n" + "=" * 80)
    print("SECTION 2: EXPLORATORY DATA ANALYSIS")
    print("=" * 80)

    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    axes[0].plot(df.index, df["Volume (In Mn.)"], color="steelblue", linewidth=1.5)
    axes[0].set_title("UPI Transaction Volume Over Time")
    axes[0].set_ylabel("Volume (In Mn.)")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(df.index, df["Value (In Cr.)"], color="coral", linewidth=1.5)
    axes[1].set_title("UPI Transaction Value Over Time")
    axes[1].set_xlabel("Date")
    axes[1].set_ylabel("Value (In Cr.)")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "01_timeseries_plot.png"), dpi=300, bbox_inches="tight")
    plt.close()

    corr = df[["Volume (In Mn.)", "Value (In Cr.)"]].corr()
    print("\nCorrelation Matrix:")
    print(corr)


def create_features(df):
    """Create engineered predictors for analysis support."""
    d = df.copy()
    d["day_of_week"] = d.index.dayofweek
    d["month"] = d.index.month
    d["quarter"] = d.index.quarter
    d["is_weekend"] = d["day_of_week"].isin([5, 6]).astype(int)

    for lag in [1, 7, 14, 30]:
        d[f"volume_lag_{lag}"] = d["Volume (In Mn.)"].shift(lag)
        d[f"value_lag_{lag}"] = d["Value (In Cr.)"].shift(lag)

    for window in [7, 14, 30]:
        d[f"volume_rolling_mean_{window}"] = d["Volume (In Mn.)"].rolling(window).mean()
        d[f"value_rolling_mean_{window}"] = d["Value (In Cr.)"].rolling(window).mean()

    d["volume_growth"] = d["Volume (In Mn.)"].pct_change()
    d["value_growth"] = d["Value (In Cr.)"].pct_change()
    return d


def test_stationarity(df, column):
    """Run ADF test and print stationarity decision."""
    from statsmodels.tsa.stattools import adfuller

    result = adfuller(df[column].dropna(), autolag="AIC")
    p_value = result[1]
    print(f"\nADF for {column}: statistic={result[0]:.4f}, p-value={p_value:.4f}")
    return p_value <= 0.05


def make_stationary(df):
    """Apply first differencing where needed."""
    d = df.copy()
    if not test_stationarity(d, "Volume (In Mn.)"):
        d["Volume_diff"] = d["Volume (In Mn.)"].diff()
        test_stationarity(d, "Volume_diff")

    if not test_stationarity(d, "Value (In Cr.)"):
        d["Value_diff"] = d["Value (In Cr.)"].diff()
        test_stationarity(d, "Value_diff")

    return d


def perform_decomposition(df):
    """Decompose volume series with weekly seasonality."""
    from statsmodels.tsa.seasonal import seasonal_decompose

    dec = seasonal_decompose(df["Volume (In Mn.)"], model="additive", period=7, extrapolate_trend="freq")

    fig, axes = plt.subplots(4, 1, figsize=(14, 12))
    dec.observed.plot(ax=axes[0], color="steelblue")
    axes[0].set_ylabel("Observed")
    dec.trend.plot(ax=axes[1], color="coral")
    axes[1].set_ylabel("Trend")
    dec.seasonal.plot(ax=axes[2], color="green")
    axes[2].set_ylabel("Seasonal")
    dec.resid.plot(ax=axes[3], color="red")
    axes[3].set_ylabel("Residual")
    axes[3].set_xlabel("Date")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "03_decomposition.png"), dpi=300, bbox_inches="tight")
    plt.close()


def plot_acf_pacf(df, column):
    """Plot ACF and PACF for a target series."""
    from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

    fig, axes = plt.subplots(2, 1, figsize=(14, 8))
    plot_acf(df[column].dropna(), lags=50, ax=axes[0])
    axes[0].set_title(f"ACF - {column}")
    plot_pacf(df[column].dropna(), lags=50, ax=axes[1], method="ywm")
    axes[1].set_title(f"PACF - {column}")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f"04_acf_pacf_{column}.png"), dpi=300, bbox_inches="tight")
    plt.close()


def split_data(df, target_column, train_ratio=0.8):
    """Split time series into train and test windows."""
    split_idx = int(len(df) * train_ratio)
    train = df.iloc[:split_idx]
    test = df.iloc[split_idx:]

    print(f"\nTrain size: {len(train)} | Test size: {len(test)}")
    return train, test


def evaluate_model(y_true, y_pred, model_name):
    """Return standard forecast accuracy metrics."""
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + 1e-8))) * 100
    r2 = r2_score(y_true, y_pred)

    print(f"\n{model_name} -> RMSE: {rmse:.2f}, MAE: {mae:.2f}, MAPE: {mape:.2f}%, R2: {r2:.4f}")
    return {"MSE": mse, "RMSE": rmse, "MAE": mae, "MAPE": mape, "R2": r2}


def clean_data(series):
    """Normalize invalid numeric values in a series."""
    s = pd.to_numeric(series, errors="coerce")
    s = s.replace([np.inf, -np.inf], np.nan)
    s = s.interpolate(method="linear").ffill().bfill()
    return s


def _boxcox_transform(x, lam):
    """Apply Box-Cox to a scalar safely."""
    if lam == 0:
        return np.log(x)
    return (x ** lam - 1) / lam


def train_sarima(train, test, target_column):
    """Train Auto-SARIMA with Box-Cox and rolling one-step forecast."""
    from pmdarima import auto_arima

    print("\n" + "=" * 80)
    print("MODEL 1: SARIMA")
    print("=" * 80)

    train_series = clean_data(train[target_column])
    raw = train_series.values.astype(float)

    shift = 0.0
    if np.min(raw) <= 0:
        shift = abs(np.min(raw)) + 1.0
        raw = raw + shift

    transformed, lam = boxcox(raw)

    model = auto_arima(
        transformed,
        start_p=0,
        start_q=0,
        max_p=5,
        max_q=5,
        d=None,
        start_P=0,
        start_Q=0,
        max_P=2,
        max_Q=2,
        seasonal=True,
        m=7,
        D=None,
        trace=False,
        error_action="ignore",
        suppress_warnings=True,
        stepwise=True,
        random_state=42,
        n_fits=50,
        information_criterion="aic",
    )

    predictions = []
    conf_intervals = []

    for i in range(len(test)):
        fc, ci = model.predict(n_periods=1, return_conf_int=True)

        pred_val = float(inv_boxcox(fc[0], lam) - shift)
        ci_low = float(inv_boxcox(ci[0, 0], lam) - shift)
        ci_high = float(inv_boxcox(ci[0, 1], lam) - shift)

        predictions.append(pred_val)
        conf_intervals.append([ci_low, ci_high])

        actual = float(test[target_column].iloc[i]) + shift
        if actual <= 0:
            actual = 1e-3
        model.update([_boxcox_transform(actual, lam)])

    forecast_series = pd.Series(predictions, index=test.index)
    conf_int = np.array(conf_intervals)

    metrics = evaluate_model(test[target_column], forecast_series, "SARIMA")

    plt.figure(figsize=(14, 7))
    plt.plot(train.index, train[target_column], label="Training", color="steelblue", linewidth=1.5)
    plt.plot(test.index, test[target_column], label="Actual", color="coral", linewidth=1.5)
    plt.plot(forecast_series.index, forecast_series, label="SARIMA Forecast", color="green", linewidth=2)
    plt.fill_between(test.index, conf_int[:, 0], conf_int[:, 1], alpha=0.25, color="green", label="95% CI")
    plt.title(f"SARIMA Forecast - {target_column}")
    plt.xlabel("Date")
    plt.ylabel(target_column)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f"05_sarima_{target_column}.png"), dpi=300, bbox_inches="tight")
    plt.close()

    return model, forecast_series, metrics


def train_prophet(train, test, target_column):
    """Train Prophet and return test-horizon forecast."""
    try:
        from prophet import Prophet
    except ImportError:
        print("\nProphet not installed. Skipping.")
        return None, None, None

    print("\n" + "=" * 80)
    print("MODEL 2: PROPHET")
    print("=" * 80)

    train_df = pd.DataFrame({"ds": train.index, "y": train[target_column].values})

    model = Prophet(
        changepoint_prior_scale=0.01,
        seasonality_prior_scale=1.0,
        seasonality_mode="multiplicative",
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
    )
    model.fit(train_df)

    future = model.make_future_dataframe(periods=len(test))
    forecast = model.predict(future)
    forecast_series = forecast["yhat"].tail(len(test)).reset_index(drop=True)
    forecast_series.index = test.index

    metrics = evaluate_model(test[target_column], forecast_series, "Prophet")

    plt.figure(figsize=(14, 7))
    plt.plot(train.index, train[target_column], label="Training", color="steelblue", linewidth=1.5)
    plt.plot(test.index, test[target_column], label="Actual", color="coral", linewidth=1.5)
    plt.plot(forecast_series.index, forecast_series, label="Prophet Forecast", color="purple", linewidth=2)
    plt.title(f"Prophet Forecast - {target_column}")
    plt.xlabel("Date")
    plt.ylabel(target_column)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f"06_prophet_{target_column}.png"), dpi=300, bbox_inches="tight")
    plt.close()

    return model, forecast_series, metrics


def train_manual_sarima(train, test, target_column):
    """Train fixed-parameter SARIMA baseline."""
    import statsmodels.api as sm

    print("\n" + "=" * 80)
    print("MODEL 3: MANUAL SARIMA")
    print("=" * 80)

    results = sm.tsa.statespace.SARIMAX(
        train[target_column],
        order=(1, 1, 1),
        seasonal_order=(1, 1, 1, 7),
        enforce_stationarity=False,
        enforce_invertibility=False,
    ).fit(disp=False)

    forecast_obj = results.get_forecast(steps=len(test))
    forecast_series = pd.Series(forecast_obj.predicted_mean.values, index=test.index)

    metrics = evaluate_model(test[target_column], forecast_series, "Manual_SARIMA")

    plt.figure(figsize=(14, 7))
    plt.plot(train.index, train[target_column], label="Training", color="steelblue", linewidth=1.5)
    plt.plot(test.index, test[target_column], label="Actual", color="coral", linewidth=1.5)
    plt.plot(forecast_series.index, forecast_series, label="Manual SARIMA Forecast", color="green", linewidth=2)
    plt.title(f"Manual SARIMA Forecast - {target_column}")
    plt.xlabel("Date")
    plt.ylabel(target_column)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f"05b_manual_sarima_{target_column}.png"), dpi=300, bbox_inches="tight")
    plt.close()

    return results, forecast_series, metrics


def compare_models(results_dict, target_name):
    """Compare metrics across trained models."""
    comparison = pd.DataFrame(results_dict).T
    print("\nModel Performance Comparison:")
    print(comparison.to_string())

    best_model = comparison["RMSE"].idxmin()
    print(f"\nBest model for {target_name}: {best_model}")

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    metrics = ["RMSE", "MAE", "MAPE", "R2"]
    colors = ["steelblue", "coral", "green", "purple"]

    for i, metric in enumerate(metrics):
        ax = axes[i // 2, i % 2]
        comparison[metric].plot(kind="bar", ax=ax, color=colors[i], alpha=0.75)
        ax.set_title(f"{metric} Comparison - {target_name}")
        ax.set_ylabel(metric)
        ax.tick_params(axis="x", rotation=35)
        ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    clean_target = target_name.replace(" ", "_").replace("(", "").replace(")", "").replace(".", "")
    plt.savefig(os.path.join(OUTPUT_DIR, f"10_model_comparison_{clean_target}.png"), dpi=300, bbox_inches="tight")
    plt.close()

    return comparison, best_model


def analyze_residuals(y_true, y_pred, model_name):
    """Save residual diagnostics and print summary stats."""
    residuals = y_true - y_pred

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    axes[0, 0].plot(residuals.index, residuals, color="darkblue", alpha=0.7)
    axes[0, 0].axhline(0, color="red", linestyle="--", linewidth=1.5)
    axes[0, 0].set_title("Residuals Over Time")
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].hist(residuals, bins=30, edgecolor="black", color="steelblue", alpha=0.75)
    axes[0, 1].set_title("Residual Distribution")
    axes[0, 1].grid(True, alpha=0.3, axis="y")

    stats.probplot(residuals, dist="norm", plot=axes[1, 0])
    axes[1, 0].set_title("Q-Q Plot")

    axes[1, 1].scatter(y_pred, residuals, alpha=0.45, color="purple")
    axes[1, 1].axhline(0, color="red", linestyle="--", linewidth=1.5)
    axes[1, 1].set_title("Residuals vs Fitted")
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f"11_residuals_{model_name}.png"), dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Residual summary [{model_name}] -> mean: {residuals.mean():.4f}, std: {residuals.std():.4f}")


def save_model(model, model_type, target_name):
    """Persist model artifacts to outputs/models."""
    clean_target = target_name.replace(" ", "_").replace("(", "").replace(")", "").replace(".", "")
    path = os.path.join(OUTPUT_DIR, "models", f"{model_type.lower()}_{clean_target}.pkl")
    try:
        joblib.dump(model, path)
        print(f"Saved {model_type} model: {path}")
    except Exception as exc:
        print(f"Could not save {model_type}: {exc}")


def main(filepath):
    """Run full multi-target forecasting pipeline."""
    print("\n" + "=" * 80)
    print("ATSA FINAL PIPELINE")
    print("=" * 80)

    df = load_and_preprocess_data(filepath)
    perform_eda(df)
    _ = create_features(df)
    df_stat = make_stationary(df)
    perform_decomposition(df)

    targets = ["Volume (In Mn.)", "Value (In Cr.)"]

    for target_column in targets:
        print("\n" + "#" * 80)
        print(f"ANALYZING TARGET: {target_column}")
        print("#" * 80)

        plot_acf_pacf(df_stat, target_column)
        train, test = split_data(df, target_column, train_ratio=0.8)

        results = {}

        try:
            sarima_model, sarima_pred, sarima_metrics = train_sarima(train, test, target_column)
            results["SARIMA"] = sarima_metrics
            analyze_residuals(test[target_column], sarima_pred, f"SARIMA_{target_column}")
            save_model(sarima_model, "SARIMA", target_column)
        except Exception as exc:
            print(f"SARIMA failed for {target_column}: {exc}")

        try:
            prophet_model, prophet_pred, prophet_metrics = train_prophet(train, test, target_column)
            if prophet_metrics is not None:
                results["Prophet"] = prophet_metrics
                analyze_residuals(test[target_column], prophet_pred, f"Prophet_{target_column}")
                save_model(prophet_model, "Prophet", target_column)
        except Exception as exc:
            print(f"Prophet failed for {target_column}: {exc}")

        try:
            manual_model, manual_pred, manual_metrics = train_manual_sarima(train, test, target_column)
            results["Manual_SARIMA"] = manual_metrics
            analyze_residuals(test[target_column], manual_pred, f"Manual_SARIMA_{target_column}")
            save_model(manual_model, "Manual_SARIMA", target_column)
        except Exception as exc:
            print(f"Manual SARIMA failed for {target_column}: {exc}")

        if results:
            comparison, best_model = compare_models(results, target_column)
            clean_target = target_column.replace(" ", "_").replace("(", "").replace(")", "").replace(".", "")
            comparison.to_csv(os.path.join(OUTPUT_DIR, f"model_comparison_{clean_target}.csv"), index=True)
            print(f"Comparison saved. Best model: {best_model}")

    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    filepath = "downloads/upi_daily_merged.csv"
    if os.path.exists(filepath):
        main(filepath)
    else:
        print(f"Data file not found: {filepath}")
