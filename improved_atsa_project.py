"""
IMPROVED AUTOMATED TIME SERIES ANALYSIS (ATSA) PROJECT
=======================================================

This script provides a comprehensive time series analysis with:
1. Enhanced data preprocessing and feature engineering
2. Multiple model comparison (SARIMA, Prophet)
3. Advanced evaluation metrics and residual analysison
5. Residual analysis
6. Feature importance analysis
7. Ensemble methods
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving plots
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib
from warnings import filterwarnings
filterwarnings('ignore')

# Create output directory
OUTPUT_DIR = 'outputs'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Set style for better visualizations
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (14, 7)

# ============================================================================
# SECTION 1: DATA LOADING AND PREPROCESSING
# ============================================================================

def load_and_preprocess_data(filepath):
    """Load and preprocess the UPI transaction data"""
    print("="*80)
    print("SECTION 1: DATA LOADING AND PREPROCESSING")
    print("="*80)
    
    # Load data
    df = pd.read_csv(filepath)
    print(f"\n✓ Data loaded successfully")
    print(f"  Shape: {df.shape}")
    print(f"  Columns: {df.columns.tolist()}")
    
    # Convert date column
    df['Day'] = pd.to_datetime(df['Day'], format='%B %d, %Y')
    df.set_index('Day', inplace=True)
    df.sort_index(inplace=True)
    
    # Check for missing values
    print(f"\n✓ Missing values:")
    print(df.isnull().sum())
    
    # Handle missing values if any
    if df.isnull().sum().sum() > 0:
        df = df.fillna(method='ffill')
        print("  → Filled using forward fill method")
    
    # Basic statistics
    print(f"\n✓ Basic Statistics:")
    print(df.describe())
    
    # Date range
    print(f"\n✓ Date Range: {df.index.min()} to {df.index.max()}")
    print(f"  Total Days: {len(df)}")
    
    # Final check for missing values
    if df.isnull().sum().sum() > 0:
        print("  → Performing final NaN cleanup (ffill + bfill)")
        df = df.fillna(method='ffill').fillna(method='bfill')
    
    return df


# ============================================================================
# SECTION 2: EXPLORATORY DATA ANALYSIS
# ============================================================================

def perform_eda(df):
    """Perform comprehensive exploratory data analysis"""
    print("\n" + "="*80)
    print("SECTION 2: EXPLORATORY DATA ANALYSIS")
    print("="*80)
    
    # 1. Time Series Plots
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    
    # Volume plot
    axes[0].plot(df.index, df['Volume (In Mn.)'], color='steelblue', linewidth=1.5)
    axes[0].set_title('UPI Transaction Volume Over Time', fontsize=14, fontweight='bold')
    axes[0].set_ylabel('Volume (In Millions)', fontsize=12)
    axes[0].grid(True, alpha=0.3)
    
    # Value plot
    axes[1].plot(df.index, df['Value (In Cr.)'], color='coral', linewidth=1.5)
    axes[1].set_title('UPI Transaction Value Over Time', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Date', fontsize=12)
    axes[1].set_ylabel('Value (In Crores)', fontsize=12)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, '01_timeseries_plot.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Distribution Analysis
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Histograms
    axes[0, 0].hist(df['Volume (In Mn.)'], bins=50, edgecolor='black', color='steelblue', alpha=0.7)
    axes[0, 0].set_title('Distribution of Volume', fontsize=12, fontweight='bold')
    axes[0, 0].set_xlabel('Volume (In Millions)')
    axes[0, 0].set_ylabel('Frequency')
    
    axes[0, 1].hist(df['Value (In Cr.)'], bins=50, edgecolor='black', color='coral', alpha=0.7)
    axes[0, 1].set_title('Distribution of Value', fontsize=12, fontweight='bold')
    axes[0, 1].set_xlabel('Value (In Crores)')
    axes[0, 1].set_ylabel('Frequency')
    
    # Box plots
    axes[1, 0].boxplot(df['Volume (In Mn.)'], vert=True)
    axes[1, 0].set_title('Box Plot of Volume', fontsize=12, fontweight='bold')
    axes[1, 0].set_ylabel('Volume (In Millions)')
    
    axes[1, 1].boxplot(df['Value (In Cr.)'], vert=True)
    axes[1, 1].set_title('Box Plot of Value', fontsize=12, fontweight='bold')
    axes[1, 1].set_ylabel('Value (In Crores)')
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, '02_distributions.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. Correlation Analysis
    correlation = df[['Volume (In Mn.)', 'Value (In Cr.)']].corr()
    print(f"\n✓ Correlation Matrix:")
    print(correlation)
    
    # 4. Outlier Detection
    Q1_vol = df['Volume (In Mn.)'].quantile(0.25)
    Q3_vol = df['Volume (In Mn.)'].quantile(0.75)
    IQR_vol = Q3_vol - Q1_vol
    outliers_vol = df[(df['Volume (In Mn.)'] < Q1_vol - 1.5 * IQR_vol) | 
                      (df['Volume (In Mn.)'] > Q3_vol + 1.5 * IQR_vol)]
    
    print(f"\n✓ Outliers in Volume: {len(outliers_vol)} ({len(outliers_vol)/len(df)*100:.2f}%)")
    
    return df


# ============================================================================
# SECTION 3: FEATURE ENGINEERING
# ============================================================================

def create_features(df):
    """Create additional features for modeling"""
    print("\n" + "="*80)
    print("SECTION 3: FEATURE ENGINEERING")
    print("="*80)
    
    df_features = df.copy()
    
    # Time-based features
    df_features['day_of_week'] = df_features.index.dayofweek
    df_features['day_of_month'] = df_features.index.day
    df_features['month'] = df_features.index.month
    df_features['quarter'] = df_features.index.quarter
    df_features['year'] = df_features.index.year
    df_features['is_weekend'] = df_features['day_of_week'].isin([5, 6]).astype(int)
    df_features['is_month_start'] = df_features.index.is_month_start.astype(int)
    df_features['is_month_end'] = df_features.index.is_month_end.astype(int)
    
    # Lag features
    for lag in [1, 7, 14, 30]:
        df_features[f'volume_lag_{lag}'] = df_features['Volume (In Mn.)'].shift(lag)
        df_features[f'value_lag_{lag}'] = df_features['Value (In Cr.)'].shift(lag)
    
    # Rolling statistics
    for window in [7, 14, 30]:
        df_features[f'volume_rolling_mean_{window}'] = df_features['Volume (In Mn.)'].rolling(window=window).mean()
        df_features[f'volume_rolling_std_{window}'] = df_features['Volume (In Mn.)'].rolling(window=window).std()
        df_features[f'value_rolling_mean_{window}'] = df_features['Value (In Cr.)'].rolling(window=window).mean()
        df_features[f'value_rolling_std_{window}'] = df_features['Value (In Cr.)'].rolling(window=window).std()
    
    # Growth rates
    df_features['volume_growth'] = df_features['Volume (In Mn.)'].pct_change()
    df_features['value_growth'] = df_features['Value (In Cr.)'].pct_change()
    
    # Exponential moving averages
    df_features['volume_ema_7'] = df_features['Volume (In Mn.)'].ewm(span=7, adjust=False).mean()
    df_features['volume_ema_30'] = df_features['Volume (In Mn.)'].ewm(span=30, adjust=False).mean()
    
    print(f"\n✓ Created {len(df_features.columns) - len(df.columns)} new features")
    print(f"  Total features: {len(df_features.columns)}")
    
    return df_features


# ============================================================================
# SECTION 4: STATIONARITY TESTING
# ============================================================================

def test_stationarity(df, column):
    """Test for stationarity using ADF test"""
    from statsmodels.tsa.stattools import adfuller
    
    result = adfuller(df[column].dropna(), autolag='AIC')
    
    print(f"\n✓ Augmented Dickey-Fuller Test for {column}:")
    print(f"  ADF Statistic: {result[0]:.4f}")
    print(f"  p-value: {result[1]:.4f}")
    print(f"  Critical Values:")
    for key, value in result[4].items():
        print(f"    {key}: {value:.4f}")
    
    if result[1] <= 0.05:
        print(f"  → Series is STATIONARY (p-value < 0.05)")
        return True
    else:
        print(f"  → Series is NON-STATIONARY (p-value >= 0.05)")
        return False


def make_stationary(df):
    """Make time series stationary if needed"""
    print("\n" + "="*80)
    print("SECTION 4: STATIONARITY ANALYSIS")
    print("="*80)
    
    df_stat = df.copy()
    
    # Test original series
    is_stationary_vol = test_stationarity(df_stat, 'Volume (In Mn.)')
    is_stationary_val = test_stationarity(df_stat, 'Value (In Cr.)')
    
    # Apply differencing if needed
    if not is_stationary_vol or not is_stationary_val:
        print("\n✓ Applying first-order differencing...")
        df_stat['Volume_diff'] = df_stat['Volume (In Mn.)'].diff()
        df_stat['Value_diff'] = df_stat['Value (In Cr.)'].diff()
        
        # Test differenced series
        test_stationarity(df_stat, 'Volume_diff')
        test_stationarity(df_stat, 'Value_diff')
    
    return df_stat


# ============================================================================
# SECTION 5: SEASONAL DECOMPOSITION
# ============================================================================

def perform_decomposition(df):
    """Perform seasonal decomposition"""
    from statsmodels.tsa.seasonal import seasonal_decompose
    
    print("\n" + "="*80)
    print("SECTION 5: SEASONAL DECOMPOSITION")
    print("="*80)
    
    # Decompose Volume
    decomposition_vol = seasonal_decompose(df['Volume (In Mn.)'], 
                                           model='additive', 
                                           period=7,
                                           extrapolate_trend='freq')
    
    fig, axes = plt.subplots(4, 1, figsize=(14, 12))
    
    decomposition_vol.observed.plot(ax=axes[0], color='steelblue')
    axes[0].set_ylabel('Observed')
    axes[0].set_title('Seasonal Decomposition of Volume', fontsize=14, fontweight='bold')
    
    decomposition_vol.trend.plot(ax=axes[1], color='coral')
    axes[1].set_ylabel('Trend')
    
    decomposition_vol.seasonal.plot(ax=axes[2], color='green')
    axes[2].set_ylabel('Seasonal')
    
    decomposition_vol.resid.plot(ax=axes[3], color='red')
    axes[3].set_ylabel('Residual')
    axes[3].set_xlabel('Date')
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, '03_decomposition.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    print("\n✓ Seasonal decomposition completed")
    print(f"  Seasonal period: 7 days (weekly pattern)")


# ============================================================================
# SECTION 6: ACF/PACF ANALYSIS
# ============================================================================

def plot_acf_pacf(df, column):
    """Plot ACF and PACF"""
    from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
    
    fig, axes = plt.subplots(2, 1, figsize=(14, 8))
    
    plot_acf(df[column].dropna(), lags=50, ax=axes[0])
    axes[0].set_title(f'Autocorrelation Function (ACF) - {column}', fontsize=12, fontweight='bold')
    
    plot_pacf(df[column].dropna(), lags=50, ax=axes[1], method='ywm')
    axes[1].set_title(f'Partial Autocorrelation Function (PACF) - {column}', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f'04_acf_pacf_{column}.png'), dpi=300, bbox_inches='tight')
    plt.close()


# ============================================================================
# SECTION 7: MODEL TRAINING AND EVALUATION
# ============================================================================

def split_data(df, target_column, train_ratio=0.8):
    """Split data into train and test sets"""
    split_index = int(len(df) * train_ratio)
    train = df.iloc[:split_index]
    test = df.iloc[split_index:]
    
    print(f"\n✓ Data Split:")
    print(f"  Training set: {len(train)} samples ({train.index.min()} to {train.index.max()})")
    print(f"  Test set: {len(test)} samples ({test.index.min()} to {test.index.max()})")
    
    return train, test


def evaluate_model(y_true, y_pred, model_name):
    """Calculate comprehensive evaluation metrics"""
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    r2 = r2_score(y_true, y_pred)
    
    print(f"\n  {model_name} Performance:")
    print(f"    MSE:  {mse:,.2f}")
    print(f"    RMSE: {rmse:,.2f}")
    print(f"    MAE:  {mae:,.2f}")
    print(f"    MAPE: {mape:.2f}%")
    print(f"    R²:   {r2:.4f}")
    
    return {'MSE': mse, 'RMSE': rmse, 'MAE': mae, 'MAPE': mape, 'R2': r2}


def clean_data(series):
    """Clean time series data by handling NaNs and Infs"""
    # Ensure numeric
    series = pd.to_numeric(series, errors='coerce')
    
    # Replace infinite values with NaN
    series = series.replace([np.inf, -np.inf], np.nan)
    
    # Interpolate missing values
    if series.isnull().any():
        series = series.interpolate(method='linear')
    
    # Fill remaining NaNs
    if series.isnull().any():
        series = series.fillna(method='ffill').fillna(method='bfill')
        
    return series


# Model 1: SARIMA
def train_sarima(train, test, target_column):
    """Train SARIMA model with Box-Cox transformation and rolling forecast"""
    from pmdarima import auto_arima
    from scipy.stats import boxcox as boxcox_find
    from scipy.special import boxcox as bc_transform, inv_boxcox
    
    print("\n" + "="*80)
    print("MODEL 1: SARIMA (Seasonal ARIMA)")
    print("="*80)
    
    print(f"\n✓ Preparing data for {target_column}...")
    
    # Ensure clean data
    clean_train = clean_data(train[target_column])
    
    if clean_train.isnull().any():
        print(f"  ⚠ Dropping remaining NaNs...")
        clean_train = clean_train.dropna()
    
    print(f"  ✓ Data clean. Shape: {clean_train.shape}")
    
    # --- Box-Cox Transformation ---
    raw_values = clean_train.values.astype(float)
    shift = 0
    if np.min(raw_values) <= 0:
        shift = abs(np.min(raw_values)) + 1
        raw_values = raw_values + shift
    
    transformed_values, lmbda = boxcox_find(raw_values)
    print(f"  ✓ Box-Cox transformation applied (λ = {lmbda:.4f})")
    
    # --- Find optimal SARIMA order ---
    print(f"\n✓ Finding optimal SARIMA parameters...")
    model = auto_arima(
        transformed_values,
        start_p=0, start_q=0,
        max_p=5, max_q=5,
        d=None,
        start_P=0, start_Q=0,
        max_P=2, max_Q=2,
        seasonal=True,
        m=7,
        D=None,
        trace=False,
        error_action='ignore',
        suppress_warnings=True,
        stepwise=True,
        random_state=42,
        n_fits=50,
        information_criterion='bic'
    )
    
    print(f"\n✓ Best model: {model.order} x {model.seasonal_order}")
    print(model.summary())
    
    # --- Rolling One-Step-Ahead Forecast ---
    print("\n✓ Performing rolling one-step-ahead forecast...")
    predictions = []
    conf_intervals = []
    
    for i in range(len(test)):
        # Predict 1 step ahead in transformed space
        fc, ci = model.predict(n_periods=1, return_conf_int=True)
        
        # Inverse Box-Cox to original scale
        try:
            pred_val = inv_boxcox(fc[0], lmbda) - shift
        except Exception:
            pred_val = predictions[-1] if predictions else train[target_column].iloc[-1]
        
        try:
            ci_low = inv_boxcox(ci[0, 0], lmbda) - shift
            ci_high = inv_boxcox(ci[0, 1], lmbda) - shift
        except Exception:
            ci_low = pred_val * 0.9
            ci_high = pred_val * 1.1
        
        predictions.append(pred_val)
        conf_intervals.append([ci_low, ci_high])
        
        # Update model with actual observation (transformed)
        actual = test[target_column].iloc[i]
        actual_shifted = actual + shift
        if actual_shifted <= 0:
            actual_shifted = 0.001
        actual_transformed = bc_transform(actual_shifted, lmbda)
        model.update([actual_transformed])
        
        if (i + 1) % 100 == 0:
            print(f"    Step {i+1}/{len(test)} completed...")
    
    print(f"    All {len(test)} steps completed.")
    
    forecast = np.array(predictions)
    conf_int = np.array(conf_intervals)
    forecast_series = pd.Series(forecast, index=test.index)
    
    # Evaluate on original scale
    metrics = evaluate_model(test[target_column], forecast_series, "SARIMA")
    
    # Plot
    plt.figure(figsize=(14, 7))
    plt.plot(train.index, train[target_column], label='Training Data', color='steelblue', linewidth=1.5)
    plt.plot(test.index, test[target_column], label='Actual Test Data', color='coral', linewidth=1.5)
    plt.plot(forecast_series.index, forecast_series, label='SARIMA Rolling Forecast', color='green', linewidth=2)
    plt.fill_between(test.index, conf_int[:, 0], conf_int[:, 1], alpha=0.3, color='green', label='95% CI')
    plt.title(f'SARIMA Rolling Forecast - {target_column}', fontsize=14, fontweight='bold')
    plt.xlabel('Date')
    plt.ylabel(target_column)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f'05_sarima_{target_column}.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    return model, forecast_series, metrics


# Model 2: Prophet
def train_prophet(train, test, target_column):
    """Train Facebook Prophet model"""
    try:
        from prophet import Prophet
    except ImportError:
        print("\n⚠ Prophet not installed. Skipping...")
        return None, None, None
    
    print("\n" + "="*80)
    print("MODEL 2: PROPHET")
    print("="*80)
    
    # Prepare data for Prophet
    prophet_train = pd.DataFrame({
        'ds': train.index,
        'y': train[target_column].values
    })
    
    # Train model
    model = Prophet(
        changepoint_prior_scale=0.01,
        seasonality_prior_scale=1.0,
        seasonality_mode='multiplicative',
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False
    )
    
    print("\n✓ Training Prophet model...")
    model.fit(prophet_train)
    
    # Forecast
    future = model.make_future_dataframe(periods=len(test))
    forecast = model.predict(future)
    forecast_series = forecast.loc[forecast['ds'].isin(test.index), 'yhat']
    forecast_series.index = test.index
    
    # Evaluate
    metrics = evaluate_model(test[target_column], forecast_series, "Prophet")
    
    # Plot
    plt.figure(figsize=(14, 7))
    plt.plot(train.index, train[target_column], label='Training Data', color='steelblue', linewidth=1.5)
    plt.plot(test.index, test[target_column], label='Actual Test Data', color='coral', linewidth=1.5)
    plt.plot(forecast_series.index, forecast_series, label='Prophet Forecast', color='purple', linewidth=2)
    plt.title(f'Prophet Model - {target_column}', fontsize=14, fontweight='bold')
    plt.xlabel('Date')
    plt.ylabel(target_column)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f'06_prophet_{target_column}.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    return model, forecast_series, metrics





# ============================================================================
# EXTENDED SARIMA (MANUAL PARAMETERS)
# ============================================================================

def train_manual_sarima(train, test, target_column):
    """Train manually defined SARIMA model based on ACF/PACF analysis"""
    import statsmodels.api as sm
    
    print("\n" + "="*80)
    print("MODEL 3: MANUAL SARIMA (Based on Analysis)")
    print("="*80)
    
    # We choose p=1, d=1, q=1 and P=1, D=1, Q=1, s=7 based on theoretical analysis
    order = (1, 1, 1)
    seasonal_order = (1, 1, 1, 7)
    
    print(f"\n✓ Training manual SARIMA with order {order} and seasonal_order {seasonal_order}...")
    
    model = sm.tsa.statespace.SARIMAX(
        train[target_column],
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False
    )
    
    results = model.fit(disp=False)
    print(results.summary().tables[1])
    
    # Forecast
    print("\n✓ Forecasting...")
    forecast_series = results.predict(start=len(train), end=len(train)+len(test)-1, dynamic=False)
    forecast_series.index = test.index
    
    # Evaluate
    metrics = evaluate_model(test[target_column], forecast_series, "Manual_SARIMA")
    
    # Plot forecast
    import matplotlib.pyplot as plt
    import os
    plt.figure(figsize=(14, 7))
    plt.plot(train.index, train[target_column], label='Training Data', color='steelblue', linewidth=1.5)
    plt.plot(test.index, test[target_column], label='Actual Test Data', color='coral', linewidth=1.5)
    plt.plot(forecast_series.index, forecast_series, label='Manual SARIMA Forecast', color='green', linewidth=2)
    plt.title(f'Manual SARIMA Forecast - {target_column}', fontsize=14, fontweight='bold')
    plt.xlabel('Date')
    plt.ylabel(target_column)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f'05b_manual_sarima_{target_column}.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    return results, forecast_series, metrics


# ============================================================================
# SECTION 8: MODEL COMPARISON
# ============================================================================

def compare_models(results_dict, target_name=""):
    """Compare all models and visualize results"""
    print("\n" + "="*80)
    print("SECTION 8: MODEL COMPARISON")
    print("="*80)
    
    # Create comparison DataFrame
    comparison = pd.DataFrame(results_dict).T
    print("\n✓ Model Performance Comparison:")
    print(comparison.to_string())
    
    # Find best model
    best_model = comparison['RMSE'].idxmin()
    print(f"\n✓ Best Model (lowest RMSE): {best_model}")
    print(f"  RMSE: {comparison.loc[best_model, 'RMSE']:.2f}")
    print(f"  MAPE: {comparison.loc[best_model, 'MAPE']:.2f}%")
    print(f"  R²: {comparison.loc[best_model, 'R2']:.4f}")
    
    # Visualization
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    metrics = ['RMSE', 'MAE', 'MAPE', 'R2']
    colors = ['steelblue', 'coral', 'green', 'purple']
    
    for idx, metric in enumerate(metrics):
        ax = axes[idx // 2, idx % 2]
        comparison[metric].plot(kind='bar', ax=ax, color=colors[idx], alpha=0.7)
        ax.set_title(f'{metric} Comparison - {target_name}', fontsize=12, fontweight='bold')
        ax.set_ylabel(metric)
        ax.set_xlabel('Model')
        ax.grid(True, alpha=0.3, axis='y')
        ax.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    clean_target = target_name.replace(' ', '_').replace('(', '').replace(')', '').replace('.', '')
    plt.savefig(os.path.join(OUTPUT_DIR, f'10_model_comparison_{clean_target}.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    return comparison, best_model


# ============================================================================
# SECTION 9: RESIDUAL ANALYSIS
# ============================================================================

def analyze_residuals(y_true, y_pred, model_name):
    """Perform residual analysis"""
    from scipy import stats
    
    residuals = y_true - y_pred
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Residuals over time
    axes[0, 0].plot(residuals.index, residuals, color='darkblue', alpha=0.7)
    axes[0, 0].axhline(y=0, color='red', linestyle='--', linewidth=2)
    axes[0, 0].set_title(f'{model_name} - Residuals Over Time', fontsize=12, fontweight='bold')
    axes[0, 0].set_xlabel('Date')
    axes[0, 0].set_ylabel('Residuals')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Histogram of residuals
    axes[0, 1].hist(residuals, bins=30, edgecolor='black', color='steelblue', alpha=0.7)
    axes[0, 1].set_title('Distribution of Residuals', fontsize=12, fontweight='bold')
    axes[0, 1].set_xlabel('Residuals')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].grid(True, alpha=0.3, axis='y')
    
    # Q-Q plot
    stats.probplot(residuals, dist="norm", plot=axes[1, 0])
    axes[1, 0].set_title('Q-Q Plot', fontsize=12, fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Residuals vs Fitted
    axes[1, 1].scatter(y_pred, residuals, alpha=0.5, color='purple')
    axes[1, 1].axhline(y=0, color='red', linestyle='--', linewidth=2)
    axes[1, 1].set_title('Residuals vs Fitted Values', fontsize=12, fontweight='bold')
    axes[1, 1].set_xlabel('Fitted Values')
    axes[1, 1].set_ylabel('Residuals')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f'11_residuals_{model_name}.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Statistical tests
    print(f"\n✓ Residual Analysis for {model_name}:")
    print(f"  Mean of residuals: {residuals.mean():.4f}")
    print(f"  Std of residuals: {residuals.std():.4f}")
    
    # Normality test (Shapiro-Wilk)
    if len(residuals) < 5000:
        statistic, p_value = stats.shapiro(residuals)
        print(f"  Shapiro-Wilk test p-value: {p_value:.4f}")
        if p_value > 0.05:
            print(f"  → Residuals appear normally distributed")
        else:
            print(f"  → Residuals may not be normally distributed")


def save_model(model, model_type, target_name):
    """Save trained model to disk"""
    models_dir = os.path.join(OUTPUT_DIR, 'models')
    os.makedirs(models_dir, exist_ok=True)
    
    # Clean target name for filename
    clean_target = target_name.replace(' ', '_').replace('(', '').replace(')', '').replace('.', '')
    filename = f"{model_type.lower()}_{clean_target}"
    
    try:
        if model_type == 'LSTM':
            # Keras model
            path = os.path.join(models_dir, f"{filename}.h5")
            model.save(path)
        else:
            # Scikit-learn / Other (Pickle)
            path = os.path.join(models_dir, f"{filename}.pkl")
            joblib.dump(model, path)
            
        print(f"  ✓ {model_type} model saved to {path}")
        return path
    except Exception as e:
        print(f"  ⚠ Failed to save {model_type} model: {e}")
        return None


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main(filepath):
    """Main execution function"""
    
    print("\n" + "="*80)
    print("IMPROVED AUTOMATED TIME SERIES ANALYSIS (MULTI-TARGET)")
    print("="*80)
    print("\nThis analysis includes:")
    print("  • Comprehensive EDA and visualization")
    print("  • Advanced feature engineering")
    print("  • Comparison of auto_arima SARIMA, Manual SARIMA, and Prophet")
    print("  • Forecasting for both Volume and Value")
    print("  • Model serialization")
    
    # Load and preprocess
    df = load_and_preprocess_data(filepath)
    
    # EDA
    df = perform_eda(df)
    
    # Feature engineering
    df_features = create_features(df)
    
    # Stationarity
    df_stat = make_stationary(df)
    
    # Decomposition
    perform_decomposition(df)
    
    # Define targets
    targets = ['Volume (In Mn.)', 'Value (In Cr.)']
    
    for target_column in targets:
        print("\n" + "#"*80)
        print(f"ANALYZING TARGET: {target_column}")
        print("#"*80)
    
        # ACF/PACF
        plot_acf_pacf(df_stat, target_column)
        
        # Split data
        train, test = split_data(df, target_column, train_ratio=0.8)
        
        # Dictionary to store results for this target
        results = {}
        
        # Train SARIMA
        try:
            sarima_model, sarima_pred, sarima_metrics = train_sarima(train, test, target_column)
            results['SARIMA'] = sarima_metrics
            analyze_residuals(test[target_column], sarima_pred, f'SARIMA_{target_column}')
            save_model(sarima_model, 'SARIMA', target_column)
        except Exception as e:
            print(f"\n⚠ SARIMA failed for {target_column}: {e}")
        
        # Train Prophet
        try:
            prophet_model, prophet_pred, prophet_metrics = train_prophet(train, test, target_column)
            if prophet_metrics:
                results['Prophet'] = prophet_metrics
                analyze_residuals(test[target_column], prophet_pred, f'Prophet_{target_column}')
                save_model(prophet_model, 'Prophet', target_column)
        except Exception as e:
            print(f"\n⚠ Prophet failed for {target_column}: {e}")
        
        # Train Manual SARIMA
        try:
            manual_sarima_model, manual_sarima_pred, manual_sarima_metrics = train_manual_sarima(train, test, target_column)
            if manual_sarima_metrics:
                results['Manual_SARIMA'] = manual_sarima_metrics
                analyze_residuals(test[target_column], manual_sarima_pred, f'Manual_SARIMA_{target_column}')
                save_model(manual_sarima_model, 'Manual_SARIMA', target_column)
                
                # Check if manual matches auto_arima
                if 'SARIMA' in results:
                    print("\n" + "*"*80)
                    print("SARIMA COMPARISON: MANUAL vs AUTO")
                    print("*"*80)
                    print(f"Auto ARIMA parameters: {sarima_model.order} x {sarima_model.seasonal_order}")
                    print(f"Manual SARIMA parameters: (1, 1, 1) x (1, 1, 1, 7)")
                    if sarima_model.order == (1, 1, 1) and sarima_model.seasonal_order == (1, 1, 1, 7):
                        print("CONCLUSION: Auto ARIMA perfectly matched our manual theoretical analysis!")
                    else:
                        print("CONCLUSION: Auto ARIMA found different optimal parameters than our baseline theoretical analysis.")
                        
        except Exception as e:
            print(f"\n⚠ Manual SARIMA failed for {target_column}: {e}")
        
        # Compare models for this target
        if results:
            comparison, best_model = compare_models(results, target_column)
            
            # Save comparison
            clean_target = target_column.replace(' ', '_').replace('(', '').replace(')', '').replace('.', '')
            comparison.to_csv(os.path.join(OUTPUT_DIR, f'model_comparison_{clean_target}.csv'))
            print(f"\n✓ Model comparison for {target_column} saved")
            print(f"✓ Best model for {target_column}: {best_model}")
            
    print("\n" + "="*80)
    print("ANALYSIS COMPLETE!")
    print("="*80)
    print("\n✓ All visualizations saved")
    print("✓ Models trained and evaluated")
    print("✓ Models saved to outputs/models/")


if __name__ == "__main__":
    # NOTE: Update this path to your actual data file location
    filepath = 'downloads/upi_daily_merged.csv'
    
    # Check if file exists
    import os
    if os.path.exists(filepath):
        main(filepath)
    else:
        print(f"\n❌ Error: Data file not found at {filepath}")
        print("Please update the filepath variable with the correct path to your CSV file.")
